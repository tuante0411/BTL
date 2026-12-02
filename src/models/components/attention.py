from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class LuongAttention(nn.Module):
    """Luong Multiplicative (General) Attention: score(h_t, h_s) = h_t^T W_a h_s."""

    def __init__(self, dec_dim: int, enc_dim: int):
        super().__init__()
        self.proj = nn.Linear(enc_dim, dec_dim, bias=False)

    def forward(
        self,
        query: torch.Tensor,         # [B, dec_dim]
        keys: torch.Tensor,          # [B, S, enc_dim]
        src_pad_mask: torch.Tensor,  # [B, S], True tại vị trí PAD
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        proj_keys = self.proj(keys)                                  # [B, S, dec_dim]
        scores = torch.bmm(proj_keys, query.unsqueeze(2)).squeeze(2) # [B, S]
        scores = scores.masked_fill(src_pad_mask, torch.finfo(scores.dtype).min)
        attn_weights = F.softmax(scores, dim=-1)                     # [B, S]
        context = torch.bmm(attn_weights.unsqueeze(1), keys).squeeze(1)  # [B, enc_dim]
        return context, attn_weights


class BahdanauAttention(nn.Module):
    """Bahdanau Additive Attention: score(h_t, h_s) = v^T tanh(W_q h_t + W_k h_s)."""

    def __init__(self, dec_dim: int, enc_dim: int, attn_dim: int = 256):
        super().__init__()
        self.W_q = nn.Linear(dec_dim, attn_dim, bias=False)
        self.W_k = nn.Linear(enc_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self,
        query: torch.Tensor,         # [B, dec_dim]
        keys: torch.Tensor,          # [B, S, enc_dim]
        src_pad_mask: torch.Tensor,  # [B, S], True tại vị trí PAD
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        energy = torch.tanh(self.W_q(query).unsqueeze(1) + self.W_k(keys))  # [B, S, attn_dim]
        scores = self.v(energy).squeeze(-1)                                 # [B, S]
        scores = scores.masked_fill(src_pad_mask, torch.finfo(scores.dtype).min)
        attn_weights = F.softmax(scores, dim=-1)                            # [B, S]
        context = torch.bmm(attn_weights.unsqueeze(1), keys).squeeze(1)     # [B, enc_dim]
        return context, attn_weights
