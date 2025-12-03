from typing import Optional

import torch
import torch.nn as nn

from .distortionFeatureExtractor import DistortionAwareFeatureExtractor
from .ps_moe import WeightedSharedExpertMLP


class DisAwareExpertChoiceMoE(nn.Module):
    """
    Distortion-Aware Expert-Choice Mixture-of-Experts (MoE).

    Key ideas
    ----------
    * Uses EMA-smoothed features from a distortion-aware extractor (DAFE) with
      intermittent recomputation (K-step schedule). When recomputing, the fresh
      features may carry gradients; otherwise EMA features are used without grad.
    * Implements Expert-Choice routing:
        - Each expert selects its top-k tokens (capacity per expert).
        - For each token, we then keep up to m selected experts (fanout) and
          apply a sparse softmax over those candidates only.
    * Avoids allocating a dense [N, E] probability matrix when possible.

    Notes
    -----
    * Inputs are token features x of shape [N, C], with optional residual-hint
      statistics derived from (x - x_prev_tokens).
    * Each expert shares parameters (WeightedSharedExpertMLP) and is modulated
      by per-band weights.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_size: int,
        num_experts: int,
        num_bands: int,
        lora_rank: int,
        lora_alpha: float,
        capacity_factor: float = 1.25,
        dct_freq_features: int = 64,
        dct_extractor: str = "DistortionAware",  # "DistortionAware" or "linear"
        dct_K: int = 16,
        proj_hidden: int = 0,
        use_residual_hint: bool = True,
        add_inner_residual: bool = False,        # If True, y = x + alpha * MoE(x)
        inner_residual_alpha: float = 1.0,
        router_every_k: int = 2,                 # Recompute routing features every K steps
        half_life_recomp: int = 2,               # EMA half-life in steps
        max_fanout_per_token: int = 1,           # Max experts per token (m in top-m)
        gating_temperature: float = 1.0,
        use_gating_layernorm: bool = True,
        extractor_train_every_k: int = 8,        # Only allow extractor grads every K steps
    ):
        super().__init__()

        # Core sizes / knobs
        self.num_experts = num_experts
        self.output_size = output_size
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.capacity_factor = capacity_factor
        self.dct_freq_features = dct_freq_features
        self.use_residual_hint = use_residual_hint
        self.add_inner_residual = add_inner_residual
        self.inner_residual_alpha = inner_residual_alpha
        self.max_fanout_per_token = max_fanout_per_token
        self.gating_temperature = float(gating_temperature)
        self.use_gating_layernorm = use_gating_layernorm

        # ---- EMA & routing cadence ----
        self.router_every_k = max(1, int(router_every_k))
        self.half_life_recomp = max(1, int(half_life_recomp))
        self.extractor_train_every_k = max(1, int(extractor_train_every_k))

        # Buffers / internal state for EMA features
        self.register_buffer("_Z_ema", torch.empty(0), persistent=False)
        self._last_shape = None
        self._tick = 0

        # ---- Experts (parameter-shared MLP + per-band LoRA-like adapters) ----
        self.experts = nn.ModuleList([
            WeightedSharedExpertMLP(
                input_size, hidden_size, output_size, num_bands, lora_rank, lora_alpha
            )
            for _ in range(num_experts)
        ])

        # ---- Distortion-aware feature extractor (DAFE) ----
        if dct_extractor == "DCT":
            raise NotImplementedError("DCT extractor is not implemented.")
        elif dct_extractor == "DistortionAware":
            self.dct_extractor = DistortionAwareFeatureExtractor(
                input_size=input_size,
                out_dim=dct_freq_features,
                proj_hidden=proj_hidden,
                I_channels=4,
                use_log_compression=True,
                detach_tokens=True,   # Do not backprop through raw tokens
                fast_mode=False,
                use_grad_energy=True,
            )
        else:
            # Simple linear projection as a fallback extractor
            self.dct_extractor = nn.Linear(input_size, dct_freq_features, bias=False)

        # ---- Router / gating network ----
        gate_in_dim = input_size + dct_freq_features + (2 if use_residual_hint else 0)
        self.gate_ln = nn.LayerNorm(gate_in_dim) if self.use_gating_layernorm else nn.Identity()
        self.gating_network = nn.Linear(gate_in_dim, num_experts, bias=True)

        # Static helper buffer for expert indices
        self.register_buffer("_expert_arange", torch.arange(num_experts), persistent=False)

    def _decay(self) -> float:
        """Return the per-step EMA decay given the half-life schedule."""
        return float(0.5 ** (1.0 / float(self.half_life_recomp)))

    def _extract_feats(self, tokens: torch.Tensor, x_size=None) -> torch.Tensor:
        """
        Run the configured extractor on tokens.

        Tries to pass x_size if supported by the extractor; falls back to a
        simple call otherwise.
        """
        if hasattr(self.dct_extractor, "forward"):
            try:
                return self.dct_extractor(tokens, x_size=x_size)
            except TypeError:
                return self.dct_extractor(tokens)
        return self.dct_extractor(tokens)

    @staticmethod
    def cv_squared(x: torch.Tensor) -> torch.Tensor:
        """
        Coefficient of variation squared: Var(x) / (Mean(x)^2 + eps).
        Used for load-balancing / importance balancing losses.
        """
        if x.numel() == 0:
            return x.new_tensor(0.0)
        m = x.float().mean()
        v = x.float().var(correction=0)
        return v / (m * m + 1e-10)

    def forward(
        self,
        x: torch.Tensor,                       # [N, C]
        band_weights: torch.Tensor,            # [N, num_bands]
        loss_coef: float = 1e-2,
        x_size: Optional[tuple] = None,
        x_prev_tokens: Optional[torch.Tensor] = None,
        need_recompute: Optional[bool] = None,
    ):
        """
        Internal forward that mirrors `forward` with explicit gating/reduction steps.

        This path keeps more intermediate tensors in fp32 for numerical stability during
        sparse softmax selection and top-k/-m operations.
        """
        if self.add_inner_residual and self.output_size != self.input_size:
            raise ValueError("add_inner_residual=True requires output_size == input_size")

        device = x.device
        dtype = x.dtype
        N, C = x.shape

        # ===== EMA + intermittent learning schedule =====
        shape_changed = (self._last_shape != (N, self.dct_freq_features)) or (self._Z_ema.numel() == 0)
        if need_recompute is None:
            need_recompute = shape_changed or (self._tick % self.router_every_k == 0)

        # Only allow gradients through the extractor periodically
        compute_grad = self.training and need_recompute and (self._tick % self.extractor_train_every_k == 0)

        if need_recompute:
            with torch.set_grad_enabled(compute_grad):
                Z_new = self._extract_feats(x, x_size=x_size)  # [N, D]
                Z_det = Z_new.detach()

            # Update EMA in-place (no grad)
            d = self._decay()
            with torch.no_grad():
                if shape_changed:
                    self._Z_ema = Z_det.clone()
                else:
                    self._Z_ema.mul_(d).add_(Z_det, alpha=1.0 - d)
                self._last_shape = (N, self.dct_freq_features)

            # Use the freshly-computed features only if they carry grad
            Z_used = Z_new if (need_recompute and compute_grad) else self._Z_ema
            self._tick += 1
        else:
            Z_used = self._Z_ema

        # ===== Build gating inputs: [x, Z_used, (μ, σ) of |x - x_prev|] =====
        parts = [x, Z_used]
        if self.use_residual_hint and (x_prev_tokens is not None):
            delta = (x - x_prev_tokens).detach()
            mu = delta.abs().mean(dim=1, keepdim=True)  # [N, 1]
            sd = delta.abs().std(dim=1, keepdim=True)   # [N, 1]
            parts.append(torch.cat([torch.log1p(mu), torch.log1p(sd)], dim=1))
        enhanced_tokens = torch.cat(parts, dim=1)  # [N, C + D (+2)]

        if self.use_gating_layernorm:
            enhanced_tokens = self.gate_ln(enhanced_tokens)

        # Compute logits in fp32 for stability; no AMP here
        with torch.amp.autocast(device_type="cuda", enabled=False):
            logits_fp32 = self.gating_network(enhanced_tokens.float())  # [N, E]
        if self.gating_temperature != 1.0:
            logits_fp32 = logits_fp32 / self.gating_temperature

        # ===== Expert-Choice: per-expert top-k =====
        num_tokens = N
        expert_capacity = max(1, int((num_tokens / float(self.num_experts)) * self.capacity_factor))
        k = min(expert_capacity, num_tokens)

        expert_scores_T = logits_fp32.transpose(0, 1)                  # [E, N]
        topk_scores, topk_idx = torch.topk(expert_scores_T, k=k, dim=1)  # [E, k]

        # dispatch_mask[t, e] = True if token t is selected by expert e
        dispatch_mask = torch.zeros((num_tokens, self.num_experts), device=device, dtype=torch.bool)
        rows = topk_idx
        cols = self._expert_arange.unsqueeze(1).expand_as(rows)
        dispatch_mask[rows, cols] = True

        # Ensure every token is covered by at least one expert
        uncovered = ~dispatch_mask.any(dim=1)  # [N]
        if uncovered.any():
            best_expert = logits_fp32[uncovered].argmax(dim=1)
            dispatch_mask[uncovered, best_expert] = True

        # ===== Per-token top-m over the selected experts =====
        if (self.max_fanout_per_token is not None) and (0 < self.max_fanout_per_token < self.num_experts):
            m = self.max_fanout_per_token
            masked_scores = logits_fp32.masked_fill(~dispatch_mask, float("-inf"))  # [N, E]
            token_topm_idx = torch.topk(masked_scores, k=m, dim=1).indices          # [N, m]
        else:
            masked_scores = logits_fp32.masked_fill(~dispatch_mask, float("-inf"))
            cand_counts = dispatch_mask.sum(dim=1)  # [N]
            m = int(cand_counts.max().item())
            token_topm_idx = torch.topk(masked_scores, k=m, dim=1).indices

        # Sparse softmax over the chosen m experts per token
        sel_logits = torch.gather(logits_fp32, 1, token_topm_idx)     # [N, m]
        sel_weights = torch.softmax(sel_logits, dim=1).to(dtype)      # [N, m]

        gating_weights = torch.zeros((num_tokens, self.num_experts), device=device, dtype=dtype)
        # Scatter-back the per-token softmax weights into the [N, E] map (sparse write-back)
        gating_weights.scatter_(1, token_topm_idx, sel_weights)

        # ===== Experts forward pass & weighted blend =====
        final_output = torch.zeros((num_tokens, self.output_size), device=device, dtype=dtype)
        for e in range(self.num_experts):
            idx = torch.nonzero(gating_weights[:, e] > 0, as_tuple=False).squeeze(1)
            if idx.numel() == 0:
                continue
            expert_tokens = x[idx]                    # [n_e, C]
            expert_bw = band_weights[idx]             # [n_e, num_bands]
            expert_gate = gating_weights[idx, e].unsqueeze(1)  # [n_e, 1]
            expert_out = self.experts[e](expert_tokens, expert_bw)  # [n_e, out]
            final_output.index_add_(0, idx, expert_out * expert_gate)

        # ===== Auxiliary load/importance balancing loss =====
        importance = gating_weights.sum(0)                     # [E]
        load = (gating_weights > 0).sum(0)                     # [E]
        loss = (self.cv_squared(importance) + self.cv_squared(load)) * loss_coef

        # Debug values for lightweight monitoring
        self.debug_outputs = {
            "importance": importance.detach(),
            "load": load.detach(),
            "avg_fanout": (gating_weights > 0).sum(dim=1).float().mean().detach(),
        }

        # Optional inner residual: y = x + alpha * blended_experts(x)
        if self.add_inner_residual:
            final_output = x + self.inner_residual_alpha * final_output

        return final_output, loss

    def _forward(
        self,
        x: torch.Tensor,                       # [N, C]
        band_weights: torch.Tensor,            # [N, num_bands]
        loss_coef: float = 1e-2,
        x_size: Optional[tuple] = None,
        x_prev_tokens: Optional[torch.Tensor] = None,
        need_recompute: Optional[bool] = None,
    ):
        """
        Forward pass of Distortion-Aware Expert-Choice MoE.

        Pipeline
        --------
        1) DAFE features:
           * EMA-smoothed features with periodic recomputation.
           * Fresh features carry gradients only every `extractor_train_every_k` steps.
        2) Expert-Choice routing:
           * Each expert picks top-k tokens by its logits (capacity from `capacity_factor`).
           * For each token, select up to m experts (`max_fanout_per_token`) and do a
             sparse softmax over them to get mixture weights.
        3) Expert execution and blending:
           * Dispatch tokens to their selected experts.
           * Weight and sum expert outputs to form the final token representation.
        4) Optional inner residual:
           * If enabled, output = x + alpha * MoE(x).

        Returns
        -------
        final_output : torch.Tensor
            Blended expert outputs with shape [N, output_size].
        aux_loss : torch.Tensor
            Load/importance balancing auxiliary loss (scalar).
        """
        if self.add_inner_residual and self.output_size != self.input_size:
            raise ValueError("add_inner_residual=True requires output_size == input_size")

        device = x.device
        dtype = x.dtype
        N, C = x.shape

        # ===== EMA + intermittent learning schedule =====
        shape_changed = (self._last_shape != (N, self.dct_freq_features)) or (self._Z_ema.numel() == 0)
        if need_recompute is None:
            need_recompute = shape_changed or (self._tick % self.router_every_k == 0)

        compute_grad = self.training and need_recompute and (self._tick % self.extractor_train_every_k == 0)

        if need_recompute:
            with torch.set_grad_enabled(compute_grad):
                Z_new = self._extract_feats(x, x_size=x_size)  # [N, D]
                Z_det = Z_new.detach()

            d = self._decay()
            with torch.no_grad():
                if shape_changed:
                    self._Z_ema = Z_det.to(x.dtype).clone()
                else:
                    self._Z_ema.mul_(d).add_(Z_det.to(self._Z_ema.dtype), alpha=1.0 - d)
                self._last_shape = (N, self.dct_freq_features)

            if self.training:
                self._tick += 1

            Z_used = Z_new if (need_recompute and compute_grad) else self._Z_ema
        else:
            Z_used = self._Z_ema

        # ===== Build gating inputs =====
        parts = [x, Z_used]
        if self.use_residual_hint and (x_prev_tokens is not None):
            abs_delta = (x - x_prev_tokens).detach().abs()
            var, mean = torch.var_mean(abs_delta, dim=1, unbiased=False, keepdim=True)
            sd = torch.sqrt(var + 1e-12)
            parts.append(torch.cat([torch.log1p(mean), torch.log1p(sd)], dim=1))
        enhanced_tokens = torch.cat(parts, dim=1)  # [N, C + D (+2)]

        if self.use_gating_layernorm:
            enhanced_tokens = self.gate_ln(enhanced_tokens)

        # ===== Gating: bf16 matmul + (optionally) scaled logits =====
        gate_dtype = torch.bfloat16 if x.is_cuda else torch.float32
        with torch.amp.autocast(device_type="cuda", enabled=x.is_cuda, dtype=gate_dtype):
            logits = self.gating_network(enhanced_tokens.to(gate_dtype))  # [N, E]
        if self.gating_temperature != 1.0:
            logits = logits / self.gating_temperature

        # ===== Expert-Choice top-k per expert =====
        num_tokens = N
        expert_capacity = max(1, int((num_tokens / float(self.num_experts)) * self.capacity_factor))
        k = min(expert_capacity, num_tokens)

        scoresT = logits.transpose(0, 1)                      # [E, N]
        topk_scores, topk_idx = torch.topk(scoresT, k=k, dim=1)  # [E, k]

        # Build a masked score table with -inf where token is not selected by the expert
        masked_scores = logits.new_full((N, self.num_experts), float("-inf"))
        rows = topk_idx.reshape(-1)  # [E*k]
        cols = self._expert_arange.view(-1, 1).expand_as(topk_idx).reshape(-1)  # [E*k]
        masked_scores[rows, cols] = topk_scores.reshape(-1)

        # Ensure every token has at least one valid expert
        uncovered = ~torch.isfinite(masked_scores).any(dim=1)
        if uncovered.any():
            best_expert = logits[uncovered].argmax(dim=1)
            masked_scores[uncovered, best_expert] = logits[uncovered, best_expert]

        # ===== Per-token top-m over finite entries, then softmax =====
        m = self.max_fanout_per_token or self.num_experts
        m = min(m, self.num_experts)
        token_topm_scores, token_topm_idx = torch.topk(masked_scores, k=m, dim=1)  # [N, m]
        finite_mask = torch.isfinite(token_topm_scores)                             # [N, m]

        sel_weights = torch.softmax(token_topm_scores.to(torch.float32), dim=1).to(dtype)  # [N, m]
        sel_weights = sel_weights * finite_mask.to(sel_weights.dtype)

        # ===== Weighted expert execution =====
        final_output = x.new_zeros((num_tokens, self.output_size))

        # Flatten selection for grouping by expert id
        flat_idx = token_topm_idx.view(-1)    # [N*m]
        flat_ok = finite_mask.view(-1)        # [N*m]
        flat_tok = torch.arange(N, device=device).unsqueeze(1).expand(N, m).reshape(-1)
        flat_w = sel_weights.view(-1)

        valid_pos = torch.nonzero(flat_ok, as_tuple=False).squeeze(1)
        if valid_pos.numel() > 0:
            exp_ids = flat_idx[valid_pos]                # [S]
            tok_ids = flat_tok[valid_pos]                # [S]
            w_vals = flat_w[valid_pos].unsqueeze(1)      # [S, 1]

            # Group tokens by expert and run the corresponding MLP
            for e in exp_ids.unique(sorted=False):
                mask_e = (exp_ids == e)
                idx_e = tok_ids[mask_e]
                if idx_e.numel() == 0:
                    continue
                w_e = w_vals[mask_e]
                out_e = self.experts[int(e)](x[idx_e], band_weights[idx_e])
                final_output.index_add_(0, idx_e, out_e * w_e)

        # ===== Auxiliary balancing loss =====
        flat_exp = token_topm_idx[finite_mask].reshape(-1)          # [S]
        flat_w = sel_weights[finite_mask].reshape(-1)               # [S]
        importance = torch.zeros(self.num_experts, device=device, dtype=sel_weights.dtype) \
            .index_add_(0, flat_exp, flat_w)                        # [E]
        load = torch.bincount(flat_exp, minlength=self.num_experts).to(sel_weights.dtype)  # [E]
        loss = (self.cv_squared(importance) + self.cv_squared(load)) * loss_coef

        # Debug values for quick inspection (safe to read from hooks)
        self.debug_outputs = {
            "importance": importance.detach(),
            "load": load.detach(),
            "avg_fanout": finite_mask.sum(dim=1).float().mean().detach(),
        }

        if self.add_inner_residual:
            final_output = x + self.inner_residual_alpha * final_output

        return final_output, loss
