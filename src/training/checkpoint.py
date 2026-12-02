from pathlib import Path
from typing import Any, Dict
import torch


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_bleu: float,
    cfg: Dict[str, Any],
    tokenizer_path: str,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_bleu": best_bleu,
            "config": cfg,
            "tokenizer_path": str(tokenizer_path),
        },
        path,
    )


def load_checkpoint(path: str | Path, device: torch.device) -> Dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=False)
