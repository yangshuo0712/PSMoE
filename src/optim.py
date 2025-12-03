from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingLR, SequentialLR, LinearLR

def _unwrap(m):
    return m.module if hasattr(m, "module") else m

def build_optimizer(model, cfg):
    o = cfg
    m = _unwrap(model)

    base_lr = float(o.optim.learning_rate)
    betas   = tuple(o.optim.model_betas)
    eps     = float(o.optim.model_eps)
    wd      = float(o.optim.model_weight_decay)

    params = [p for p in m.parameters() if p.requires_grad]
    optimizer = optim.AdamW(
        [{"params": params, "lr": base_lr, "weight_decay": wd, "name": "base"}],
        lr=base_lr, betas=betas, eps=eps, weight_decay=wd, fused=True
    )

    scheduler = None
    if "scheduler" in o.optim:
        sch = o.optim.scheduler
        warm = int(getattr(sch, "warmup_epochs", 0))
        if warm > 0:
            warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warm)
            cosine = CosineAnnealingLR(optimizer, T_max=sch.T_max - warm, eta_min=sch.eta_min)
            scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[warm])
        else:
            scheduler = CosineAnnealingLR(optimizer, T_max=sch.T_max, eta_min=sch.eta_min)

    return optimizer, scheduler
