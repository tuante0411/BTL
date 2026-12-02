import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross-Entropy kèm Label Smoothing (bỏ qua vị trí PAD)."""

    def __init__(self, pad_id: int = 0, smoothing: float = 0.1):
        super().__init__()
        self.pad_id = pad_id
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: [B, T, V], targets: [B, T]
        V = logits.size(-1)
        logits_flat = logits.reshape(-1, V)
        targets_flat = targets.reshape(-1)

        if self.smoothing <= 0.0:
            return F.cross_entropy(logits_flat, targets_flat, ignore_index=self.pad_id)

        log_probs = F.log_softmax(logits_flat, dim=-1)
        non_pad = targets_flat != self.pad_id
        if non_pad.sum() == 0:
            return logits_flat.sum() * 0.0

        log_probs = log_probs[non_pad]
        targets_valid = targets_flat[non_pad]

        nll_loss = -log_probs.gather(dim=-1, index=targets_valid.unsqueeze(1)).squeeze(1)
        smooth_loss = -log_probs.mean(dim=-1)
        loss = (1.0 - self.smoothing) * nll_loss + self.smoothing * smooth_loss
        return loss.mean()
