import math
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """Token Embedding khởi tạo hoàn toàn ngẫu nhiên (from scratch, không dùng Pre-train)."""

    def __init__(self, vocab_size: int, embed_dim: int, pad_id: int = 0, scale: bool = False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.embed_dim = embed_dim
        self.scale = scale
        nn.init.normal_(self.embedding.weight, mean=0.0, std=embed_dim ** -0.5)
        with torch.no_grad():
            self.embedding.weight[pad_id].fill_(0.0)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        out = self.embedding(tokens)
        if self.scale:
            out = out * math.sqrt(self.embed_dim)
        return out
