# -----------------------------------------------------------------------------
# Swin2SR with Guided EC-MoE (global guidance + per-RSTB micro-tune)
# -----------------------------------------------------------------------------
# Source code base: https://github.com/mv-lab/swin2sr
# Swin2SR: SwinV2 Transformer for Compressed Image Super-Resolution and Restoration
# https://arxiv.org/abs/2209.11345
# Written by Conde and Choi et al.
# -----------------------------------------------------------------------------

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath, to_2tuple, trunc_normal_

from utils import is_main_process
from .ps_moe import MoE
from .guided_ec_moe import GuidedExpertChoiceMoE
from .utils import Mlp, window_partition, window_reverse

from .guidance import GlobalGuidanceExtractor, MicroTuneCell


# ===========================
# Attention: WindowAttention
# ===========================
class WindowAttention(nn.Module):
    r"""
    Window-based Multi-Head Self-Attention (W-MSA) with relative position bias.

    Supports both standard and shifted windows, optional LEPE (local positional
    encoding), Continuous Position Bias (CPB), and Relative Position Encoding (RPE).
    Uses PyTorch SDPA for efficient attention.
    """

    def __init__(
        self,
        dim,
        window_size,
        num_heads,
        qkv_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
        pretrained_window_size=[0, 0],
        use_lepe=False,
        use_cpb_bias=True,
        use_rpe_bias=False,
    ):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # (Wh, Ww)
        self.pretrained_window_size = pretrained_window_size
        self.num_heads = num_heads

        # Per-head learnable logit scale (stabilizes cosine attention).
        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))), requires_grad=True)

        # ----- Continuous Position Bias (CPB) -----
        self.use_cpb_bias = use_cpb_bias
        if self.use_cpb_bias:
            self.cpb_mlp = nn.Sequential(
                nn.Linear(2, 512, bias=True),
                nn.ReLU(inplace=True),
                nn.Linear(512, num_heads, bias=False),
            )
            relative_coords_h = torch.arange(-(self.window_size[0] - 1), self.window_size[0], dtype=torch.float32)
            relative_coords_w = torch.arange(-(self.window_size[1] - 1), self.window_size[1], dtype=torch.float32)
            relative_coords_table = (
                torch.stack(torch.meshgrid([relative_coords_h, relative_coords_w], indexing="ij"))
                .permute(1, 2, 0)
                .contiguous()
                .unsqueeze(0)
            )
            if pretrained_window_size[0] > 0:
                relative_coords_table[:, :, :, 0] /= pretrained_window_size[0] - 1
                relative_coords_table[:, :, :, 1] /= pretrained_window_size[1] - 1
            else:
                relative_coords_table[:, :, :, 0] /= self.window_size[0] - 1
                relative_coords_table[:, :, :, 1] /= self.window_size[1] - 1
            relative_coords_table *= 8
            relative_coords_table = (
                torch.sign(relative_coords_table)
                * torch.log2(torch.abs(relative_coords_table) + 1.0)
                / np.log2(8)
            )
            self.register_buffer("relative_coords_table", relative_coords_table)

            coords_h = torch.arange(self.window_size[0])
            coords_w = torch.arange(self.window_size[1])
            coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))
            coords_flatten = torch.flatten(coords, 1)
            relative_coords = (coords_flatten[:, :, None] - coords_flatten[:, None, :])
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()
            relative_coords[:, :, 0] += self.window_size[0] - 1
            relative_coords[:, :, 1] += self.window_size[1] - 1
            relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
            relative_position_index = relative_coords.sum(-1)
            self.register_buffer("relative_position_index", relative_position_index)

        # ----- Relative Position Encoding (RPE) -----
        self.use_rpe_bias = use_rpe_bias
        if self.use_rpe_bias:
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
            )
            coords_h = torch.arange(self.window_size[0])
            coords_w = torch.arange(self.window_size[1])
            coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
            coords_flatten = torch.flatten(coords, 1)
            relative_coords = (coords_flatten[:, :, None] - coords_flatten[:, None, :])
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()
            relative_coords[:, :, 0] += self.window_size[0] - 1
            relative_coords[:, :, 1] += self.window_size[1] - 1
            relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
            rpe_relative_position_index = relative_coords.sum(-1)
            self.register_buffer("rpe_relative_position_index", rpe_relative_position_index)
            trunc_normal_(self.relative_position_bias_table, std=0.02)

        # QKV projection; bias only for Q and V when qkv_bias=True (as in Swin).
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = None
            self.v_bias = None

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

        # Optional LEPE on V branch via depthwise 3x3 conv.
        self.use_lepe = use_lepe
        if self.use_lepe:
            self.get_v = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)

    def lepe_pos(self, v):
        """Compute LEPE term from V via depthwise 3x3 conv and reshape back."""
        B, NH, HW, NW = v.shape
        C = NH * NW
        H = W = int(math.sqrt(HW))
        v = v.transpose(-2, -1).contiguous().view(B, C, H, W)
        lepe = self.get_v(v)
        lepe = lepe.reshape(-1, self.num_heads, NW, HW)
        lepe = lepe.permute(0, 1, 3, 2).contiguous()
        return lepe

    def calculate_bias(self, N, q):
        attn_bias = None
        if self.use_cpb_bias:
            rel_table = self.cpb_mlp(self.relative_coords_table).view(-1, self.num_heads)  # [N*N, H]
            cpb = rel_table[self.relative_position_index.view(-1)].view(
                self.window_size[0] * self.window_size[1],
                self.window_size[0] * self.window_size[1],
                self.num_heads,
            )  # [N, N, H]
            cpb = (16 * torch.sigmoid(cpb)).permute(2, 0, 1).contiguous()  # [H, N, N]
            attn_bias = cpb.unsqueeze(0).to(dtype=q.dtype, device=q.device)  # [1, H, N, N]
        if self.use_rpe_bias:
            rpe = self.relative_position_bias_table[self.rpe_relative_position_index.view(-1)].view(
                self.window_size[0] * self.window_size[1],
                self.window_size[0] * self.window_size[1],
                self.num_heads,
            ).permute(2, 0, 1).contiguous()  # [H, N, N]
            rpe = rpe.unsqueeze(0).to(dtype=q.dtype, device=q.device)  # [1, H, N, N]
            attn_bias = rpe if attn_bias is None else (attn_bias + rpe)
        return attn_bias

    def forward(self, x, mask=None):
        """
        Args:
            x (Tensor): [B_win, N, C] where B_win = num_windows * B, N = Wh*Ww, C = dim.
            mask (Optional[Tensor]): Additive attention mask of shape [num_windows, N, N] or None.
        Returns:
            Tensor: Output features of shape [B_win, N, C].
        """
        B_, N, C = x.shape

        # Build implicit QKV bias (bias for K is zero).
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias))

        # [B_, N, 3C] -> [3, B_, H, N, D]
        qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B_, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B_, H, N, D]

        # Optional LEPE term computed from V.
        if self.use_lepe:
            lepe = self.lepe_pos(v)  # [B_, H, N, D]

        # Cosine attention: normalize Q and K then scale with learnable logit scale.
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        ls = torch.clamp(
            self.logit_scale,
            max=torch.log(torch.tensor(1.0 / 0.01, device=self.logit_scale.device)),
        ).exp()  # [H, 1, 1]
        scale_factor = ls * math.sqrt(q.shape[-1])  # [H, 1, 1]
        q = q * scale_factor

        # Build bias = CPB (+ RPE) (+ mask).
        attn_bias = self.calculate_bias(N, q)

        if mask is not None:
            nW = mask.shape[0]
            repeat_times = B_ // nW
            mask_bias = mask.unsqueeze(1).repeat_interleave(repeat_times, dim=0)  # [B_, 1, N, N]
            mask_bias = mask_bias.to(dtype=q.dtype, device=q.device)
            attn_bias = mask_bias if attn_bias is None else (attn_bias + mask_bias)  # [B_, H?, N, N]

        p_drop = self.attn_drop.p if self.training else 0.0

        # Efficient attention via SDPA kernel selector.
        with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=True):
            x_attn = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_bias,
                dropout_p=p_drop,
                is_causal=False,
            )  # [B_, H, N, D]

        if self.use_lepe:
            x_attn = x_attn + lepe

        x = x_attn.transpose(1, 2).reshape(B_, N, C)  # [B_, N, C]
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# ===========================
# Swin Transformer Block
# ===========================
class SwinTransformerBlock(nn.Module):
    r"""
    A single Swin Transformer block: (Norm → (W)MSA → DropPath) + (Norm → MLP/MoE → DropPath)
    """

    def __init__(
        self,
        dim,
        input_resolution,
        num_heads,
        window_size=7,
        shift_size=0,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        pretrained_window_size=0,
        use_lepe=False,
        use_cpb_bias=True,
        MoE_config=None,
        use_rpe_bias=False,
        model_version=None,
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        # Guard shift/window sizes at small resolutions.
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must be in [0, window_size)."

        # Norm → Attention
        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim,
            window_size=to_2tuple(self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            pretrained_window_size=to_2tuple(pretrained_window_size),
            use_lepe=use_lepe,
            use_cpb_bias=use_cpb_bias,
            use_rpe_bias=use_rpe_bias,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        # Norm → FFN/MoE
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.is_moe = MoE_config is not None

        if MoE_config:
            version = model_version
            if version == "GEC-MoE":
                self.mlp = GuidedExpertChoiceMoE(
                    input_size=dim,
                    output_size=dim,
                    hidden_size=mlp_hidden_dim,
                    num_experts=MoE_config.get("num_experts", 8),
                    num_bands=MoE_config.get("num_bands"),
                    lora_rank=MoE_config.get("lora_rank"),
                    lora_alpha=MoE_config.get("lora_alpha"),
                    capacity_factor=MoE_config.get("capacity_factor", 1.25),
                    max_fanout_per_token=MoE_config.get("max_fanout_per_token", 1),
                    gating_temperature=MoE_config.get("gating_temperature", 1.0),
                    add_inner_residual=MoE_config.get("add_inner_residual", False),
                    inner_residual_alpha=MoE_config.get("inner_residual_alpha", 1.0),
                    # NEW: FiLM + differentiable balance + warm-up knobs
                    d_guidance=MoE_config.get("d_guidance", 32),
                    use_film=MoE_config.get("use_film", True),
                    switch_balance_coef=MoE_config.get("switch_balance_coef", 1e-2),
                    entropy_reg_coef=MoE_config.get("entropy_reg_coef", 0.0),
                    use_gumbel_warmup=MoE_config.get("use_gumbel_warmup", False),
                    gumbel_tau=MoE_config.get("gumbel_tau", 1.0),
                    use_sparse_topm=MoE_config.get("use_sparse_topm", False),
                )
            else:
                self.mlp = MoE(
                    input_size=dim,
                    output_size=dim,
                    hidden_size=mlp_hidden_dim,
                    num_experts=MoE_config.get("num_experts", 8),
                    k=MoE_config.get("k", 2),
                    num_bands=MoE_config.get("num_bands"),
                    lora_rank=MoE_config.get("lora_rank"),
                    lora_alpha=MoE_config.get("lora_alpha"),
                )
        else:
            self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        # Pre-compute attention mask for shifted windows if resolution is fixed.
        if self.shift_size > 0:
            attn_mask = self.calculate_mask(self.input_resolution)
        else:
            attn_mask = None
        self.register_buffer("attn_mask", attn_mask)

    def calculate_mask(self, x_size):
        """Create additive attention mask for SW-MSA given (H, W)."""
        H, W = x_size
        img_mask = torch.zeros((1, H, W, 1))
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mask_windows = window_partition(img_mask, self.window_size)                  # [nW, Wh, Ww, 1]
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)    # [nW, N]
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)            # [nW, N, N]
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask

    def forward(self, x, x_size, guidance=None):
        """
        Args:
            x (Tensor): [B, L, C]
            x_size (Tuple[int, int]): (H, W)
            guidance (dict or None): when using MoE:
                - guidance["P_expert_logits"] : [B*L, E]
                - guidance["B_band_weights"]  : [B*L, B]
        """
        H, W = x_size
        B, L, C = x.shape

        # Attention branch
        shortcut = x
        x_norm = self.norm1(x).view(B, H, W, C)

        if self.shift_size > 0:
            shifted_x = torch.roll(x_norm, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x_norm

        x_windows = window_partition(shifted_x, self.window_size)                    # [nW*B, Wh, Ww, C]
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)      # [B_win, N, C]

        attn_mask_eff = self.attn_mask if (self.input_resolution == x_size) else self.calculate_mask(x_size).to(x.device)
        attn_windows = self.attn(x_windows, mask=attn_mask_eff)

        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        if self.shift_size > 0:
            attn_x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            attn_x = shifted_x

        attn_x = attn_x.view(B, H * W, C)
        x = shortcut + self.drop_path(attn_x)

        shortcut2 = x
        x_ffn = self.norm2(x)

        loss_moe = None
        if self.is_moe:
            x_ffn_flat = x_ffn.reshape(-1, C)  # [B*L, C]
            if isinstance(self.mlp, GuidedExpertChoiceMoE):
                # --- Guided EC-MoE  ---
                assert guidance is not None, "Guided MoE needs guidance dict"
                P_logits = guidance["P_expert_logits"]
                B_w      = guidance["B_band_weights"]
                # 
                assert P_logits.shape[0] == x_ffn_flat.shape[0] and B_w.shape[0] == x_ffn_flat.shape[0], \
                    f"guidance N error: P={P_logits.shape}, B={B_w.shape}, tokens={(B*L, C)}"

                res_flat, loss_moe = self.mlp(
                    x_ffn_flat,
                    P_logits=P_logits,
                    band_weights=B_w,
                    G_tokens=guidance.get("G_tokens", None),   # NEW
                )
                res = res_flat.view(B, L, C)

            else:
                # --- PS-MoE band_indices ---
                assert guidance is not None, "PS-MoE need guidance"
                if "band_indices" in guidance:
                    band_indices = guidance["band_indices"]
                elif "B_band_weights" in guidance:
                    band_indices = torch.argmax(guidance["B_band_weights"], dim=1)
                else:
                    raise RuntimeError("PS-MoE needs guidance['band_indices'] or guidance['B_band_weights'].")

                band_indices = band_indices.to(x_ffn_flat.device)
                res_flat, loss_moe = self.mlp(x_ffn_flat, band_indices=band_indices)
                res = res_flat.view(B, L, C)
        else:
            res = self.mlp(x_ffn)

        x = shortcut2 + self.drop_path(res)
        return x, loss_moe

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, input_resolution={self.input_resolution}, num_heads={self.num_heads}, "
            f"window_size={self.window_size}, shift_size={self.shift_size}, mlp_ratio={self.mlp_ratio}"
        )

    def flops(self):
        flops = 0
        H, W = self.input_resolution
        flops += self.dim * H * W
        nW = H * W / self.window_size / self.window_size
        flops += nW * self.attn.window_size[0] * self.attn.window_size[1] * self.dim * 3  # 粗略
        flops += 2 * H * W * self.dim * self.dim * self.mlp_ratio
        flops += self.dim * H * W
        return flops


# ===========================
# BasicLayer (stack of blocks)
# ===========================
class BasicLayer(nn.Module):
    r"""
    One stage of Swin Transformer consisting of multiple SwinTransformerBlocks.
    """

    def __init__(
        self,
        dim,
        input_resolution,
        depth,
        num_heads,
        window_size,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_checkpoint=False,
        pretrained_window_size=0,
        use_lepe=False,
        use_cpb_bias=True,
        MoE_config=None,
        use_rpe_bias=False,
        model_version=None,
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList(
            [
                SwinTransformerBlock(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                    norm_layer=norm_layer,
                    pretrained_window_size=pretrained_window_size,
                    use_lepe=use_lepe,
                    use_cpb_bias=use_cpb_bias,
                    MoE_config=MoE_config,
                    use_rpe_bias=use_rpe_bias,
                    model_version=model_version,
                )
                for i in range(depth)
            ]
        )

        self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer) if downsample is not None else None

    def forward(self, x, x_size, guidance=None):
        loss_moe_all = 0.0
        for blk in self.blocks:
            x, loss_moe = blk(x, x_size, guidance=guidance)
            if loss_moe is not None:
                loss_moe_all += loss_moe

        if self.downsample is not None:
            x = self.downsample(x)

        return x, loss_moe_all

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, depth={self.depth}"

    def flops(self):
        flops = 0
        for blk in self.blocks:
            flops += blk.flops()
        if self.downsample is not None:
            flops += self.downsample.flops()
        return flops


# ===========================
# Patch (Un)Embedding
# ===========================
class PatchEmbed(nn.Module):
    r"""Image to Patch Embedding."""

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]

        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)  # [B, L, C]
        if self.norm is not None:
            x = self.norm(x)
        return x

    def flops(self):
        Ho, Wo = self.patches_resolution
        flops = (Ho * Wo * self.embed_dim * self.in_chans * (self.patch_size[0] * self.patch_size[1]))
        if self.norm is not None:
            flops += Ho * Wo * self.embed_dim
        return flops


class PatchUnembed(nn.Module):
    r"""Patch Unembedding (tokens → feature map)."""

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]

        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        B, HW, C = x.shape
        x = x.transpose(1, 2).view(B, self.embed_dim, x_size[0], x_size[1])
        return x

    def flops(self):
        return 0


# ===========================
# RSTB
# ===========================
class RSTB(nn.Module):
    r"""
    Residual Swin Transformer Block (RSTB).
    Wraps a BasicLayer; at group input we apply a local conv and residual.
    """

    def __init__(
        self,
        dim,
        input_resolution,
        depth,
        num_heads,
        window_size,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_checkpoint=False,
        img_size=224,
        patch_size=4,
        resi_connection="1conv",
        use_lepe=False,
        use_cpb_bias=True,
        MoE_config=None,
        use_rpe_bias=False,
        model_version=None,
        micro_tune: nn.Module = None,
    ):
        super(RSTB, self).__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.micro_tune = micro_tune

        self.residual_group = BasicLayer(
            dim=dim,
            input_resolution=input_resolution,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop=drop,
            attn_drop=attn_drop,
            drop_path=drop_path,
            norm_layer=norm_layer,
            downsample=downsample,
            use_checkpoint=use_checkpoint,
            use_lepe=use_lepe,
            use_cpb_bias=use_cpb_bias,
            MoE_config=MoE_config,
            use_rpe_bias=use_rpe_bias,
            model_version=model_version,
        )

        if resi_connection == "1conv":
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == "3conv":
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, 1, 1),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim // 4, 1, 1, 0),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim, 3, 1, 1),
            )

        self.patch_embed   = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=dim, embed_dim=dim, norm_layer=None)
        self.patch_unembed = PatchUnembed(img_size=img_size, patch_size=patch_size, in_chans=dim, embed_dim=dim, norm_layer=None)

    def forward(self, x, x_size, guidance):
        """
        x: [B, L, C]; x_size: (H, W)
        guidance: dict {"G_tokens":[N,Dg], "P_expert_logits":[N,E], "B_band_weights":[N,B]} or None
        """
        extra_loss = None                           # NEW
        if self.micro_tune is not None and guidance is not None:
            fmap_in = self.patch_unembed(x, x_size)               # [B, C, H, W]
            guidance = self.micro_tune(fmap_in, guidance, x_size) # same keys
            extra_loss = guidance.pop("_reg_B", None)             # NEW: take and remove

        shortcut = x
        res, loss_moe = self.residual_group(x, x_size, guidance)
        if extra_loss is not None:                                 # NEW: merge into loss
            loss_moe = extra_loss if (loss_moe is None) else (loss_moe + extra_loss)
        res = self.conv(self.patch_unembed(res, x_size))
        res = self.patch_embed(res)
        res = res + shortcut
        return res, loss_moe

    def flops(self):
        flops = 0
        flops += self.residual_group.flops()
        H, W = self.input_resolution
        flops += H * W * self.dim * self.dim * 9
        flops += self.patch_embed.flops()
        flops += self.patch_unembed.flops()
        return flops


# ===========================
# Upsample modules
# ===========================
class Upsample(nn.Sequential):
    """Multi-step upsampling module using PixelShuffle."""

    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # power of 2
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f"scale {scale} is not supported. Supported scales: 2^n and 3.")
        super(Upsample, self).__init__(*m)


class UpsampleOneStep(nn.Sequential):
    """One-step upsampling (single conv + pixelshuffle)."""

    def __init__(self, scale, num_feat, num_out_ch, input_resolution=None):
        self.num_feat = num_feat
        self.input_resolution = input_resolution
        m = []
        m.append(nn.Conv2d(num_feat, (scale**2) * num_out_ch, 3, 1, 1))
        m.append(nn.PixelShuffle(scale))
        super(UpsampleOneStep, self).__init__(*m)

    def flops(self):
        H, W = self.input_resolution
        flops = H * W * self.num_feat * 3 * 9
        return flops


# ===========================
# Swin2SR (backbone + MoE)
# ===========================
class Swin2SR(nn.Module):
    r"""
    Swin2SR with optional Guided EC-MoE (global guidance + per-RSTB micro-tune).

    Args mirror the original Swin2SR; only MoE/guidance 增强的部分在 __init__/forward 里。
    """

    def __init__(
        self,
        img_size=64,
        patch_size=1,
        in_chans=3,
        embed_dim=96,
        depths=[6, 6, 6, 6],
        num_heads=[6, 6, 6, 6],
        window_size=7,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        norm_layer=nn.LayerNorm,
        ape=False,
        patch_norm=True,
        use_checkpoint=False,
        upscale=2,
        img_range=1.0,
        upsampler="",
        resi_connection="1conv",
        use_lepe=False,
        use_cpb_bias=True,
        MoE_config=None,
        use_rpe_bias=False,
        model_version="GEC-MoE",  # 默认使用 Guided EC-MoE；若不用 MoE，这个参数不影响
    ):
        super().__init__()

        num_in_ch = in_chans
        num_out_ch = in_chans
        num_feat = 64
        self.img_range = img_range

        # Image mean for residual learning.
        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)

        self.upscale = upscale
        self.upsampler = upsampler
        self.window_size = window_size
        self.is_moe = MoE_config is not None

        # ---------- Shallow feature extraction ----------
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)

        # ---------- Token embedding ----------
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = embed_dim
        self.mlp_ratio = mlp_ratio

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None,
        )
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        self.patch_unembed = PatchUnembed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None,
        )

        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(p=drop_rate)

        # ---------- 全局一次引导提取 + 每组微调 ----------
        if self.is_moe:
            if is_main_process():
                print(f"-->>> Using MoE version: {model_version or 'PS-MoE'}")
            num_experts = MoE_config.get("num_experts", 8)
            num_bands   = MoE_config.get("num_bands", in_chans)
            d_guidance  = MoE_config.get("d_guidance", 32)

            self.global_guidance = GlobalGuidanceExtractor(
                in_ch=embed_dim, d_guidance=d_guidance, num_experts=num_experts, num_bands=num_bands, ic=in_chans
            )
            self.micro_tune_cells = nn.ModuleList([
                MicroTuneCell(in_ch=embed_dim, num_experts=num_experts, num_bands=num_bands, d_guidance=d_guidance)
                for _ in range(self.num_layers)
            ])
        else:
            self.global_guidance = None
            self.micro_tune_cells = None

        # ---------- Residual Swin groups ----------
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = RSTB(
                dim=embed_dim,
                input_resolution=(patches_resolution[0], patches_resolution[1]),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]): sum(depths[: i_layer + 1])],
                norm_layer=norm_layer,
                downsample=None,
                use_checkpoint=use_checkpoint,
                img_size=img_size,
                patch_size=patch_size,
                resi_connection=resi_connection,
                use_lepe=use_lepe,
                use_cpb_bias=use_cpb_bias,
                MoE_config=MoE_config,
                use_rpe_bias=use_rpe_bias,
                model_version=model_version,
                micro_tune=(self.micro_tune_cells[i_layer] if self.is_moe else None),
            )
            self.layers.append(layer)

        self.norm = norm_layer(self.num_features)

        # Body conv before reconstruction
        if resi_connection == "1conv":
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == "3conv":
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1),
            )

        # ---------- Reconstruction head ----------
        if self.upsampler == "pixelshuffle":
            self.conv_before_upsample = nn.Sequential(nn.Conv2d(embed_dim, num_feat, 3, 1, 1), nn.LeakyReLU(inplace=True))
            self.upsample = Upsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        elif self.upsampler == "pixelshuffledirect":
            self.upsample = UpsampleOneStep(upscale, embed_dim, num_out_ch, (patches_resolution[0], patches_resolution[1]))
        elif self.upsampler == "nearest+conv":
            assert self.upscale == 4, "only support x4 now."
            self.conv_before_upsample = nn.Sequential(nn.Conv2d(embed_dim, num_feat, 3, 1, 1), nn.LeakyReLU(inplace=True))
            self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        else:
            # Direct conv without upsampling (for x1 tasks)
            self.conv_last = nn.Conv2d(embed_dim, num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)

    # ---------- helpers ----------
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"absolute_pos_embed"}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {"relative_position_bias_table"}

    def check_image_size(self, x):
        """Pad input to be divisible by window size (reflect padding)."""
        _, _, h, w = x.size()
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), "reflect")
        return x

    # ---------- guidance pooling to patch grid ----------
    @staticmethod
    def _pool_guidance_to_patches(guidance, B, H, W, ps_h, ps_w):
        """
        将全局引导（基于像素网格 HxW）对齐到 patch 网格 (H/ps_h) x (W/ps_w)。
        guidance: dict with tensors shaped over N=B*H*W.
        """
        if ps_h == 1 and ps_w == 1:
            return guidance  # 已对齐

        out = {}
        for key, val in guidance.items():
            # val: [N, D]  -> [B, H, W, D] -> [B, D, H, W] -> avg_pool2d -> [B, D, H', W'] -> [B*H'*W', D]
            D = val.shape[1]
            t = val.view(B, H, W, D).permute(0, 3, 1, 2).contiguous()
            t = F.avg_pool2d(t, kernel_size=(ps_h, ps_w), stride=(ps_h, ps_w))
            t = t.permute(0, 2, 3, 1).contiguous().view(-1, D)
            # 对 band 概率项做一次 re-norm（数值稳定）
            if "B_band_weights" in key:
                t = t / (t.sum(dim=1, keepdim=True) + 1e-12)
            out[key] = t
        return out

    # ---------- forward path ----------
    def forward_features(self, x_tokens, guidance):
        """
        x_tokens: [B, L, C]; guidance: dict or None (已与 patch 网格对齐)
        """
        B, L, C = x_tokens.shape
        H = W = int(math.sqrt(L))
        x_size = (H, W)

        if self.ape:
            x_tokens = x_tokens + self.absolute_pos_embed
        x_tokens = self.pos_drop(x_tokens)

        loss_moe_all = 0.0
        for layer in self.layers:
            x_tokens, loss_moe = layer(x_tokens, x_size, guidance)
            if loss_moe is not None:
                loss_moe_all += loss_moe

        x_tokens = self.norm(x_tokens)
        x_feat = self.patch_unembed(x_tokens, x_size)
        return x_feat, loss_moe_all

    def forward(self, x):
        """
        Main forward:
            - shallow features
            - global guidance once (pixel grid)
            - pool guidance to patch grid (if patch_size>1)
            - per-RSTB micro-tune (inside RSTB.forward)
            - Swin backbone with guided MoE
            - reconstruction
        """
        H, W = x.shape[2:]
        x = self.check_image_size(x)

        # Normalize to training range
        self.mean = self.mean.type_as(x)
        x_pre = (x - self.mean) * self.img_range

        # Shallow feature extraction and tokenization
        x_feat   = self.conv_first(x_pre)        # [B, C_embed, H, W]
        x_tokens = self.patch_embed(x_feat)      # [B, L, C]
        B, L, C  = x_tokens.shape

        # Global guidance once on pixel grid
        guidance0 = None
        if self.is_moe:
            guidance0 = self.global_guidance(x_feat)  # dict on HxW (N=B*H*W)

            # alignment to patch grid when patch_size>1
            ps_h, ps_w = self.patch_embed.patch_size
            _, _, Hf, Wf = x_feat.shape
            guidance0 = self._pool_guidance_to_patches(guidance0, B, Hf, Wf, ps_h, ps_w)

        # Backbone (with per-RSTB micro-tune inside)
        res, loss_moe = self.forward_features(x_tokens, guidance0)

        # Reconstruction
        if self.upsampler == "pixelshuffledirect":
            x_out = self.conv_after_body(res) + x_feat
            x_out = self.upsample(x_out)
        elif self.upsampler == "pixelshuffle":
            x_body = self.conv_after_body(res)
            x_feat = x_feat + x_body
            x_out = self.conv_before_upsample(x_feat)
            x_out = self.conv_last(self.upsample(x_out))
        else:
            x_body = self.conv_after_body(res)
            x_feat = x_feat + x_body
            x_out = self.conv_last(x_feat)

        # Denormalize back to image range and crop to original upscale size
        x_out = x_out / self.img_range + self.mean
        final_output = x_out[:, :, : H * self.upscale, : W * self.upscale]

        if self.is_moe and self.training:
            return final_output, loss_moe
        else:
            return final_output

    def flops(self):
        flops = 0
        H, W = self.patches_resolution
        flops += H * W * 3 * self.embed_dim * 9
        flops += self.patch_embed.flops()
        for i, layer in enumerate(self.layers):
            flops += layer.flops()
        flops += H * W * 3 * self.embed_dim * self.embed_dim
        if self.upsampler == "pixelshuffledirect":
            flops += self.upsample.flops()
        return flops
