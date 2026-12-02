import math
from typing import Any, Dict, Tuple
import torch


def build_optimizer_and_scheduler(
    model: torch.nn.Module,
    tcfg: Dict[str, Any],
) -> Tuple[torch.optim.Optimizer, Any, str]:
    """
    Trả về (optimizer, scheduler, step_mode) với step_mode thuộc {'step', 'epoch', 'none'}.
    - Transformer: AdamW + Warmup Inverse Sqrt (cập nhật theo từng step).
    - LSTM: Adam + ReduceLROnPlateau (cập nhật cuối mỗi epoch theo val_loss).
    - Ablation (tf_no_warmup): Constant LR (không warmup).
    """
    opt_name = tcfg.get("optimizer", "adam").lower()
    lr = float(tcfg["lr"])
    wd = float(tcfg.get("weight_decay", 0.0))
    betas = tuple(tcfg.get("betas", [0.9, 0.999]))

    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=betas, weight_decay=wd)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=betas, weight_decay=wd)

    sched_name = tcfg.get("scheduler", "constant").lower()
    if sched_name == "inverse_sqrt":
        warmup = max(1, int(tcfg.get("warmup_steps", 4000)))

        def lr_lambda(step: int) -> float:
            s = max(1, step)
            if s <= warmup:
                return s / warmup
            return math.sqrt(warmup / s)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return optimizer, scheduler, "step"

    if sched_name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(tcfg.get("lr_factor", 0.5)),
            patience=int(tcfg.get("lr_patience", 2)),
        )
        return optimizer, scheduler, "epoch"

    return optimizer, None, "none"
