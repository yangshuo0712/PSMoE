from __future__ import annotations
from typing import Dict, Tuple, Optional

import math
import torch
import torch.nn as nn

__all__ = ["WeightedSharedExpertMLP", "GuidedExpertChoiceMoE"]


class WeightedSharedExpertMLP(nn.Module):
    """
    WeightedSharedExpertMLP
    -----------------------
    Parameter-shared MLP (FC1 -> GELU -> FC2) augmented with per-band LoRA adapters.
    Each forward receives soft band weights per token and mixes LoRA deltas accordingly.

    Shapes
    ------
    x            : [N, C_in]
    band_weights : [N, B]  (rows sum to 1; one-hot also works)

    Output
    ------
    y            : [N, C_out]
    """

    def __init__(self, in_features: int, hidden_features: int, out_features: int,
                 num_bands: int, rank: int, alpha: float):
        super().__init__()
        self.num_bands = num_bands
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)

        # Per-band LoRA parameters
        self.lora_fc1_A = nn.Parameter(torch.zeros(num_bands, in_features,  rank))
        self.lora_fc1_B = nn.Parameter(torch.zeros(num_bands, rank,         hidden_features))
        self.lora_fc2_A = nn.Parameter(torch.zeros(num_bands, hidden_features, rank))
        self.lora_fc2_B = nn.Parameter(torch.zeros(num_bands, rank,         out_features))

        self.scaling = float(alpha) / float(rank)
        self.reset_adapter_parameters()

    def reset_adapter_parameters(self):
        for i in range(self.num_bands):
            nn.init.kaiming_uniform_(self.lora_fc1_A[i], a=math.sqrt(5))
            nn.init.zeros_(self.lora_fc1_B[i])
            nn.init.kaiming_uniform_(self.lora_fc2_A[i], a=math.sqrt(5))
            nn.init.zeros_(self.lora_fc2_B[i])

    def forward(self, x: torch.Tensor, band_weights: torch.Tensor) -> torch.Tensor:
        # FC1 (shared)
        h_shared = self.fc1(x)  # [N, hidden]

        # LoRA delta for FC1:
        # x @ A -> [N, B, rank] ; then @ B -> [N, B, hidden]
        t1 = torch.einsum('ni, bir -> nbr', x, self.lora_fc1_A)
        l1 = torch.einsum('nbr, brh -> nbh', t1, self.lora_fc1_B)
        delta1 = (band_weights.unsqueeze(-1) * l1).sum(dim=1) * self.scaling

        h = self.act(h_shared + delta1)

        # FC2 (shared)
        out_shared = self.fc2(h)  # [N, out]

        # LoRA delta for FC2:
        # h @ A -> [N, B, rank] ; then @ B -> [N, B, out]
        t2 = torch.einsum('nh, bhr -> nbr', h, self.lora_fc2_A)
        l2 = torch.einsum('nbr, bro -> nbo', t2, self.lora_fc2_B)
        delta2 = (band_weights.unsqueeze(-1) * l2).sum(dim=1) * self.scaling

        return out_shared + delta2


class GuidedExpertChoiceMoE(nn.Module):
    """
    GuidedExpertChoiceMoE
    ---------------------
    Expert-Choice (EC) MoE with:
      - Switch-style differentiable balance on router logits: pi = softmax(logits / T),
        with load-balance CV² regularization (grad flows to logits while execution
        remains discrete EC-style).
      - Optional Gumbel warm-up to encourage early exploration.
      - Capacity-aware fallback for uncovered tokens (respects per-expert top-k).
      - Optional FiLM modulation by global guidance G_tokens: x' = gamma ⊙ LN(x) + beta.
      - Efficient m==1 path (vectorized); general m>=2 path using masked scores.

    Forward Inputs
    --------------
    x            : [N, C_in]
    P_logits     : [N, E]  router logits (fp16/bf16 accepted; cast to fp32 internally where needed)
    band_weights : [N, B]  soft band weights (rows sum to 1)
    G_tokens     : [N, Dg] (optional) guidance vectors for FiLM

    Returns
    -------
    y        : [N, C_out]
    aux_loss : scalar tensor (balance + optional entropy reg)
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
        max_fanout_per_token: int = 1,
        gating_temperature: float = 1.0,
        add_inner_residual: bool = False,
        inner_residual_alpha: float = 1.0,
        # New knobs
        d_guidance: int = 0,
        use_film: bool = True,
        switch_balance_coef: float = 1e-2,
        entropy_reg_coef: float = 0.0,
        use_gumbel_warmup: bool = False,
        gumbel_tau: float = 1.0,
        use_sparse_topm: bool = False,
    ):
        super().__init__()
        self.num_experts = int(num_experts)
        self.output_size = int(output_size)
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.capacity_factor = float(capacity_factor)
        self.max_fanout_per_token = int(max_fanout_per_token)
        self.add_inner_residual = bool(add_inner_residual)
        self.inner_residual_alpha = float(inner_residual_alpha)

        # Router controls
        self.router_temperature = float(gating_temperature)
        self.switch_balance_coef = float(switch_balance_coef)
        self.entropy_reg_coef = float(entropy_reg_coef)
        self.use_gumbel_warmup = bool(use_gumbel_warmup)
        self.gumbel_tau = float(gumbel_tau)
        self.use_sparse_topm = bool(use_sparse_topm)  # reserved for m>=2 sparse path

        # Experts
        self.experts = nn.ModuleList([
            WeightedSharedExpertMLP(
                input_size, hidden_size, output_size, num_bands, lora_rank, lora_alpha
            ) for _ in range(self.num_experts)
        ])

        # FiLM block
        self.use_film = bool(use_film) and (int(d_guidance) > 0)
        self.d_guidance = int(d_guidance)
        if self.use_film:
            self.film_ln = nn.LayerNorm(input_size)
            self.film_proj = nn.Linear(self.d_guidance, 2 * input_size, bias=True)

        # Utilities
        self.register_buffer("_expert_arange", torch.arange(self.num_experts), persistent=False)
        self.debug_outputs: Dict[str, torch.Tensor] = {}

    # -------------------- utilities --------------------
    @torch.no_grad()
    def set_router_temperature(self, T: float):
        """Adjust router temperature (e.g., for annealing)."""
        self.router_temperature = float(T)

    @torch.no_grad()
    def set_gumbel(self, enabled: bool, tau: float = 1.0):
        """Enable/disable Gumbel warm-up with temperature `tau`."""
        self.use_gumbel_warmup = bool(enabled)
        self.gumbel_tau = float(tau)

    @staticmethod
    def _sample_gumbel(shape, device, dtype=torch.float32, eps=1e-20, tau=1.0):
        U = torch.rand(shape, device=device, dtype=dtype)
        return -torch.log(-torch.log(U + eps) + eps) / max(tau, 1e-6)

    def _apply_film(self, x: torch.Tensor, G_tokens: Optional[torch.Tensor]) -> torch.Tensor:
        """Apply FiLM modulation if enabled; otherwise return x unchanged."""
        if (not self.use_film) or (G_tokens is None):
            return x
        h = self.film_ln(x)
        gamma_beta = self.film_proj(G_tokens.to(h.dtype))  # [N, 2C]
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        return gamma * h + beta

    @staticmethod
    def cv_squared(x: torch.Tensor) -> torch.Tensor:
        """Coefficient of variation squared: Var(x) / (Mean(x)^2)."""
        if x.numel() == 0:
            return x.new_tensor(0.0)
        m = x.float().mean()
        v = x.float().var(correction=0)
        return v / (m * m + 1e-10)

    # -------------------- forward --------------------
    def forward(
        self,
        x: torch.Tensor,             # [N, C_in]
        *,
        P_logits: torch.Tensor,      # [N, E]
        band_weights: torch.Tensor,  # [N, B]
        G_tokens: Optional[torch.Tensor] = None,
        loss_coef: float = 1e-2,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = x.device
        N, C = x.shape
        E = self.num_experts

        if P_logits.shape != (N, E):
            raise ValueError(f"P_logits shape {tuple(P_logits.shape)} != {(N, E)}")

        # Differentiable Switch-style balance (on fp32)
        with torch.amp.autocast(device_type="cuda", enabled=False):
            logits_fp32 = P_logits.float()
        T = max(self.router_temperature, 1e-6)
        pi = torch.softmax(logits_fp32 / T, dim=1)      # [N, E]
        importance_soft = pi.sum(dim=0)                 # [E]
        loss_switch = self.cv_squared(importance_soft) * self.switch_balance_coef
        if self.entropy_reg_coef > 0.0:
            ent = -(pi * (pi.clamp_min(1e-12).log())).sum(dim=1).mean()
            loss_switch = loss_switch + (-self.entropy_reg_coef) * ent

        # Discrete EC selection logits (optional Gumbel during warm-up)
        select_logits = logits_fp32
        if self.use_gumbel_warmup and self.training:
            g = self._sample_gumbel(select_logits.shape, device=select_logits.device,
                                    dtype=select_logits.dtype, tau=self.gumbel_tau)
            select_logits = select_logits + g

        # Per-expert top-k capacity
        expert_capacity = max(1, int((N / float(E)) * self.capacity_factor))
        k = min(expert_capacity, N)  # tokens per expert

        # Per-expert top-k candidates
        scores_T = select_logits.transpose(0, 1)                       # [E, N]
        topk_scores, topk_idx = torch.topk(scores_T, k=k, dim=1)       # [E, k]

        # Safety: normalize band weights once (used by experts)
        band_weights = band_weights / (band_weights.sum(dim=1, keepdim=True) + 1e-12)

        # ========================
        # Fast path: m == 1 (vectorized; scatter/gather with safe fallback)
        # ========================
        if self.max_fanout_per_token == 1:
            # Ensure consistency: per-expert top-k above matches the configured capacity
            assert topk_idx.shape[1] == k, "top-k mismatch inside m==1 path"
            k_cap = k  # alias for clarity

            # ---- A) Preferred path: scatter_reduce_ (PyTorch >= 2.0). No dense N×E tensors.
            if hasattr(torch.Tensor, "scatter_reduce_"):
                # Build candidate edges (token_id, expert_id, score), all flat of shape [E * k_cap]
                tok_ids = topk_idx.reshape(-1)                                              # [E*k]
                exp_ids = self._expert_arange.view(E, 1).expand_as(topk_idx).reshape(-1)    # [E*k]
                edge_scores = topk_scores.reshape(-1)                                       # [E*k]

                # For each token, compute maximum candidate score across its incident edges.
                neg_inf = select_logits.new_full((), float("-inf"))
                max_scores = torch.full((N,), neg_inf, device=device)
                max_scores.scatter_reduce_(0, tok_ids, edge_scores, reduce="amax", include_self=True)
                covered = torch.isfinite(max_scores)  # tokens covered by at least one expert's top-k

                # Tie-breaking: among equal max scores, pick the smallest expert id.
                is_best = edge_scores >= (max_scores[tok_ids] - 1e-8)
                big_id = torch.full((), E, device=device, dtype=torch.long)  # sentinel > any expert id
                exp_for_reduce = torch.where(is_best, exp_ids, big_id)

                best_expert = torch.full((N,), E, device=device, dtype=torch.long)
                best_expert.scatter_reduce_(0, tok_ids, exp_for_reduce, reduce="amin", include_self=True)
                best_expert = torch.where(covered, best_expert, torch.full_like(best_expert, -1))

            # ---- B) Fallback: dense masked argmax (older PyTorch without scatter_reduce_)
            else:
                # owner[e, n] = True iff token n is in expert e's top-k
                owner = torch.zeros((E, N), dtype=torch.bool, device=device)
                e_idx = self._expert_arange.view(E, 1).expand_as(topk_idx)                  # [E, k]
                lin = (e_idx * N + topk_idx).reshape(-1)
                owner.view(-1).scatter_(0, lin, True)

                neg_inf = select_logits.new_full((), float("-inf"))
                masked = torch.where(owner.T, select_logits, neg_inf)                       # [N, E]
                # argmax returns the smallest index on ties → consistent tie-breaking
                best_expert = masked.argmax(dim=1)                                          # [N]
                covered = owner.any(dim=0)                                                  # [N]
                best_expert = torch.where(covered, best_expert, torch.full_like(best_expert, -1))

            # Capacity-aware fallback for uncovered tokens (respects remaining capacity)
            load_counts = torch.bincount(best_expert.clamp_min(0), minlength=E)
            uncovered = (best_expert < 0)
            if uncovered.any():
                remain_mask = (load_counts < k_cap)                                         # [E]
                logits_uncov = select_logits[uncovered]                                     # [N_uncov, E]
                if remain_mask.any():
                    masked_uncov = logits_uncov.masked_fill(~remain_mask, float("-inf"))
                    fallback = masked_uncov.argmax(dim=1)
                else:
                    fallback = logits_uncov.argmax(dim=1)
                best_expert[uncovered] = fallback

            # FiLM modulation (fully differentiable w.r.t. G_tokens)
            x_mod = self._apply_film(x, G_tokens)

            # Dispatch tokens to experts and aggregate outputs
            # Group tokens by expert to reduce repeated boolean masks.
            y = x.new_zeros((N, self.output_size))
            order = torch.argsort(best_expert)                  # [N]
            be_sorted = best_expert[order]                      # [N]
            uniq, counts = torch.unique_consecutive(be_sorted, return_counts=True)
            starts = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])

            for e_id, s, c in zip(uniq.tolist(), starts.tolist(), counts.tolist()):
                if e_id < 0:
                    continue
                idx_block = order[s: s + c]
                out_e = self.experts[e_id](x_mod[idx_block], band_weights[idx_block])
                y.index_add_(0, idx_block, out_e)

            # Aux losses (load/importance CV²) + switch loss
            importance_hard = torch.bincount(best_expert.clamp_min(0), minlength=E).to(y.dtype)
            load_hard = importance_hard.clone()
            aux_loss = (self.cv_squared(importance_hard) + self.cv_squared(load_hard)) * loss_coef
            aux_loss = aux_loss + loss_switch

            self.debug_outputs = {
                "importance_soft": importance_soft.detach(),
                "importance_hard": importance_hard.detach(),
                "load": load_hard.detach(),
                "avg_fanout": torch.tensor(1.0, device=device),
            }

            if self.add_inner_residual:
                y = x + self.inner_residual_alpha * y
            return y, aux_loss

        # ========================
        # General path: m >= 2
        # ========================
        m = min(self.max_fanout_per_token or E, E)

        # Keep masked scores in x.dtype to save memory/bandwidth; softmax uses fp32 later.
        masked_scores = x.new_full((N, E), float("-inf"))
        rows = topk_idx.reshape(-1)
        cols = self._expert_arange.view(-1, 1).expand_as(topk_idx).reshape(-1)
        masked_scores[rows, cols] = topk_scores.reshape(-1).to(masked_scores.dtype)

        # Capacity-aware candidate completion for uncovered tokens
        covered_mask = torch.isfinite(masked_scores).any(dim=1)
        if (~covered_mask).any():
            used = torch.isfinite(masked_scores).sum(dim=0)  # rough usage
            remain = (used < k)
            ridx = torch.nonzero(~covered_mask, as_tuple=False).flatten()
            if remain.any():
                logits_uncov = select_logits[ridx]
                masked = logits_uncov.masked_fill(~remain, float("-inf"))
                best_e = masked.argmax(dim=1)
                masked_scores[ridx, best_e] = logits_uncov[torch.arange(best_e.numel(), device=device), best_e].to(masked_scores.dtype)
            else:
                logits_uncov = select_logits[ridx]
                best_e = logits_uncov.argmax(dim=1)
                masked_scores[ridx, best_e] = logits_uncov[torch.arange(best_e.numel(), device=device), best_e].to(masked_scores.dtype)

        # Token-level top-m among candidates
        token_topm_scores, token_topm_idx = torch.topk(masked_scores, k=m, dim=1)
        finite_mask = torch.isfinite(token_topm_scores)
        sel = torch.softmax(token_topm_scores.to(torch.float32), dim=1).to(x.dtype) * finite_mask.to(x.dtype)

        flat_idx = token_topm_idx.reshape(-1)
        flat_ok  = finite_mask.reshape(-1)
        flat_tok = torch.arange(N, device=device).unsqueeze(1).expand(N, m).reshape(-1)
        flat_w   = sel.reshape(-1)
        valid    = torch.nonzero(flat_ok, as_tuple=False).squeeze(1)

        x_mod = self._apply_film(x, G_tokens)

        y = x.new_zeros((N, self.output_size))
        if valid.numel() > 0:
            exp_ids = flat_idx[valid]
            tok_ids = flat_tok[valid]
            w_vals  = flat_w[valid].unsqueeze(1)

            for e_id in exp_ids.unique(sorted=False).tolist():
                mask_e = (exp_ids == e_id)
                idx_e  = tok_ids[mask_e]
                if idx_e.numel() == 0:
                    continue
                out_e = self.experts[int(e_id)](x_mod[idx_e], band_weights[idx_e])
                y.index_add_(0, idx_e, out_e * w_vals[mask_e])

            importance_hard = torch.bincount(exp_ids, weights=w_vals.squeeze(1), minlength=E).to(y.dtype)
            load_hard = torch.bincount(exp_ids, minlength=E).to(y.dtype)
            avg_fanout = finite_mask.sum(dim=1).float().mean()
        else:
            importance_hard = torch.zeros(E, device=device, dtype=y.dtype)
            load_hard = torch.zeros(E, device=device, dtype=y.dtype)
            avg_fanout = torch.tensor(0.0, device=device)

        aux_loss = (self.cv_squared(importance_hard) + self.cv_squared(load_hard)) * loss_coef
        aux_loss = aux_loss + loss_switch

        self.debug_outputs = {
            "importance_soft": importance_soft.detach(),
            "importance_hard": importance_hard.detach(),
            "load": load_hard.detach(),
            "avg_fanout": avg_fanout.detach(),
        }

        if self.add_inner_residual:
            y = x + self.inner_residual_alpha * y
        return y, aux_loss
