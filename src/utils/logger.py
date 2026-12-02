import csv
from pathlib import Path
from typing import Any, Dict, List


class MetricsLogger:
    """Ghi lịch sử huấn luyện ra file CSV để vẽ Learning Curve và phân tích Overfitting."""

    FIELDNAMES: List[str] = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_bleu",
        "val_chrf",
        "lr",
        "epoch_time_sec",
        "tokens_per_sec",
    ]

    def __init__(self, log_path: str | Path, overwrite: bool = True):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if overwrite or not self.log_path.exists():
            with open(self.log_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
                writer.writeheader()

    def log(self, row: Dict[str, Any]) -> None:
        filtered = {k: row.get(k, "") for k in self.FIELDNAMES}
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            writer.writerow(filtered)