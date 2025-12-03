from __future__ import annotations
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["GlobalGuidanceExtractor", "MicroTuneCell"]


class GlobalGuidanceExtractor(nn.Module):
    """
    GlobalGuidanceExtractor
    -----------------------
    One-shot, lightweight, hand-crafted feature extractor that produces three
    token-level guidance signals on the full pixel grid (H x W):
     * G_tokens        : [N, Dg]  (continuous, fed to MoE via FiLM)
     * P_expert_logits : [N, E]   (router logits for Expert-Choice)
     * B_band_weights  : [N, B]   (soft per-band weights, rows sum to 1)

    Where N = B*H*W (number of tokens at pixel granularity).

    Design:
      - First, project input features to 'ic' intensity channels with a learnable
        1x1 conv (weights are normalized via softmax at *forward* for stability).
      - Then, compute edges (Sobel X/Y) and Laplacian via a depthwise conv whose
        kernels are *frozen* (classic filters).
      - Build a compact 8-dim per-pixel descriptor from gradients / Laplacian and
        local deviations from 3x3 and 7x7 means; apply log1p for stabilization.
      - Project the descriptor to three heads: guidance embedding G, router logits P,
        and band weights B. B additionally receives a shallow CNN head and a
        per-channel energy projection, then normalized with softmax over bands.

    Notes:
      - Although intensity weights are normalized at forward, gradients still flow
        through the softmax into the 1x1 conv parameters.
      - The edge/Laplacian kernels are frozen to save compute and encourage stable,
        interpretable edges early in training.
    """

    def __init__(self, in_ch: int, d_guidance: int, num_experts: int, num_bands: int, ic: int = 4):
        super().__init__()
        self.ic = ic

        # Learnable intensity projection (1x1); normalized at forward.
        self.intensity = nn.Conv2d(in_ch, ic, 1, bias=False)
        nn.init.xavier_uniform_(self.intensity.weight)

        # Depthwise conv with fixed Sobel/Laplacian kernels (frozen).
        self.edge_conv = nn.Conv2d(ic, 3 * ic, 3, 1, 1, groups=ic, bias=False)
        with torch.no_grad():
            W = torch.zeros(3 * ic, 1, 3, 3)
            sobel_x = torch.tensor([[-1, 0, 1],
                                    [-2, 0, 2],
                                    [-1, 0, 1]], dtype=torch.float32)
            sobel_y = torch.tensor([[-1, -2, -1],
                                    [ 0,  0,  0],
                                    [ 1,  2,  1]], dtype=torch.float32)
            lap     = torch.tensor([[ 0,  1,  0],
                                    [ 1, -4,  1],
                                    [ 0,  1,  0]], dtype=torch.float32)
            for c in range(ic):
                base = 3 * c
                W[base + 0, 0] = sobel_x
                W[base + 1, 0] = sobel_y
                W[base + 2, 0] = lap
            self.edge_conv.weight.copy_(W)
        for p in self.edge_conv.parameters():
            p.requires_grad_(False)

        # Compact descriptor -> guidance / router logits (linear heads on 8-dim descriptor).
        self.g_proj = nn.Linear(8, d_guidance)
        self.p_proj = nn.Linear(8, num_experts)
        self.p_temp = nn.Parameter(torch.tensor(1.0))  # learnable temperature for router logits

        # Band weights: shallow head + energy projection.
        self.band_head = nn.Sequential(
            nn.Conv2d(ic, 16, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(16, num_bands, 1, 1, 0)
        )
        nn.init.zeros_(self.band_head[-1].weight)
        nn.init.zeros_(self.band_head[-1].bias)

        self.energy_proj = nn.Conv2d(ic, num_bands, 1, bias=False)
        if ic == num_bands:
            with torch.no_grad():
                self.energy_proj.weight.zero_()
                for c in range(num_bands):
                    self.energy_proj.weight[c, c, 0, 0] = 1.0
        else:
            nn.init.xavier_uniform_(self.energy_proj.weight)

    @staticmethod
    def _log1p(x: torch.Tensor) -> torch.Tensor:
        # Be robust to small negative noise in mixed precision
        return torch.log1p(torch.clamp_min(x, 0.0))

    @staticmethod
    def _window_stats(I: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return local mean and std over kxk windows using reflect padding."""
        p = k // 2
        I_pad = F.pad(I, (p, p, p, p), mode='reflect')
        m = F.avg_pool2d(I_pad, kernel_size=k, stride=1, padding=0, count_include_pad=False)  # [B, ic, H, W]
        v = F.avg_pool2d(I_pad * I_pad, kernel_size=k, stride=1, padding=0, count_include_pad=False) - m * m
        v = torch.clamp_min(v, 0.0)
        return m, torch.sqrt(v + 1e-6)

    def forward(self, fmap: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            fmap: [B, C, H, W] input feature map (e.g., shallow backbone features).
        Returns:
            dict with keys: {"G_tokens", "P_expert_logits", "B_band_weights"}
        """
        B, C, H, W = fmap.shape
        N = B * H * W

        # Normalize intensity weights at forward time for numerical stability.
        Wp = self.intensity.weight  # [ic, C, 1, 1]
        W_norm = torch.softmax(Wp.reshape(self.ic, -1), dim=1).reshape_as(Wp).to(dtype=fmap.dtype)
        I = F.conv2d(fmap, W_norm, bias=None, stride=1, padding=0)  # [B, ic, H, W]

        # Fixed edge features.
        E = self.edge_conv(I)          # [B, 3*ic, H, W]
        gx, gy, lap = torch.chunk(E, 3, dim=1)
        grad_en = gx * gx + gy * gy
        lap = lap.abs()

        # Local statistics at two scales.
        m3, _ = self._window_stats(I, 3)
        m7, _ = self._window_stats(I, 7)

        # Build an 8-dim descriptor per pixel: mean/std of several responses.
        def agg(T: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            var, mu = torch.var_mean(T, dim=1, unbiased=False)  # [B, H, W]
            sd = torch.sqrt(var + 1e-6)
            return mu, sd

        feats = []
        for T in (grad_en, lap, (I - m3).abs(), (I - m7).abs()):
            mu, sd = agg(T)
            feats += [mu, sd]  # total 8 maps of shape [B, H, W]

        Z = torch.stack(feats, dim=-1)     # [B, H, W, 8]
        Z = self._log1p(Z).reshape(N, 8)   # [N, 8]

        # Project descriptor to guidance and router logits (keep logits in fp32 downstream).
        G = self.g_proj(Z)                                   # [N, Dg]
        P = self.p_proj(Z) / self.p_temp.clamp_min(0.1)     # [N, E]

        # Band weights: energy + shallow head, then softmax over bands.
        energy_logits = self.energy_proj(I.abs())       # [B, Bnd, H, W]
        logits_b = energy_logits + self.band_head(I)    # [B, Bnd, H, W]
        B_map = torch.softmax(logits_b, dim=1)          # [B, Bnd, H, W]
        B_tok = B_map.flatten(2).transpose(1, 2).reshape(N, -1)  # [N, Bnd]

        return {"G_tokens": G, "P_expert_logits": P, "B_band_weights": B_tok}


class MicroTuneCell(nn.Module):
    """
    MicroTuneCell
    -------------
    Lightweight per-RSTB adaptor that *refines* the initial global guidance
    (G, P_logits, B) using the local feature map at the group entrance.

    It predicts small deltas (dP, dB, dG) from a depthwise-then-1x1 head and
    applies stable corrections with learnable scalars gamma_*.

    Notably, band-weight correction uses a *stable, non-negative* factor derived
    from softplus(dB) and a bounded scale from tanh(gamma_b), plus a tiny epsilon.
    This avoids the exponential blow-up that can occur with exp(gamma_b * dB).

    Additionally, a tiny SmoothL1 regularization toward the base B0 is returned
    (under key "_reg_B") to discourage abrupt drift in early training.
    """

    def __init__(self, in_ch: int, num_experts: int, num_bands: int, d_guidance: int, b_reg_coef: float = 1e-4):
        super().__init__()
        self.gamma_p = nn.Parameter(torch.tensor(0.0))  # scales dP
        self.gamma_b = nn.Parameter(torch.tensor(0.0))  # bounded via tanh in forward
        self.gamma_g = nn.Parameter(torch.tensor(0.0))  # scales dG
        self.b_reg_coef = float(b_reg_coef)

        # Cheap local encoder at the RSTB entrance.
        self.dw = nn.Conv2d(in_ch, in_ch, 3, 1, 1, groups=in_ch, bias=False)
        nn.init.dirac_(self.dw.weight)  # start as identity (no harm at init)

        out_ch = num_experts + num_bands + d_guidance
        self.proj_all = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        nn.init.xavier_uniform_(self.proj_all.weight, gain=1e-2)

        self.num_experts = num_experts
        self.num_bands = num_bands
        self.d_guidance = d_guidance

    def forward(self, fmap: torch.Tensor, guidance0: Dict[str, torch.Tensor], x_size: Tuple[int, int]) -> Dict[str, torch.Tensor]:
        """
        Args:
            fmap      : [B, C, H, W] local feature map at RSTB entrance.
            guidance0 : dict of tensors over pixel tokens N=B*H*W.
            x_size    : (H, W) token grid (unused here, but kept for interface symmetry).
        Returns:
            Updated guidance dict (same keys) + tiny regularization under key "_reg_B".
        """
        B, C, H, W = fmap.shape
        N = B * H * W

        # Predict small deltas per pixel from local features.
        R   = self.dw(fmap)
        ALL = self.proj_all(R)  # [B, E+B+Dg, H, W]
        P_, B_, G_ = torch.split(ALL, [self.num_experts, self.num_bands, self.d_guidance], dim=1)

        dP = P_.permute(0, 2, 3, 1).reshape(N, -1)
        dB = B_.permute(0, 2, 3, 1).reshape(N, -1)
        dG = G_.permute(0, 2, 3, 1).reshape(N, -1)

        P0 = guidance0["P_expert_logits"]
        B0 = guidance0["B_band_weights"]
        G0 = guidance0["G_tokens"]

        # Linear deltas with learnable magnitudes.
        P = P0 + self.gamma_p * dP
        G = G0 + self.gamma_g * dG

        # Stable, non-negative correction for band weights.
        # B_corr >= eps; tanh(gamma_b) keeps scale bounded within (-1, 1).
        scale   = F.softplus(dB)              # non-negative
        scale_b = torch.tanh(self.gamma_b).abs()  # in [0, 1)
        eps = 1e-6
        B_corr = scale * scale_b + eps
        B = B0 * B_corr
        B = B / (B.sum(dim=1, keepdim=True) + 1e-12)  # re-normalize

        # Gentle regularization against abrupt drift from the base guidance.
        reg_B = F.smooth_l1_loss(B, B0.detach(), reduction="mean") * self.b_reg_coef

        return {"G_tokens": G, "P_expert_logits": P, "B_band_weights": B, "_reg_B": reg_B}
