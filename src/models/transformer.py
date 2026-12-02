import math
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base_model import BaseNMTModel
from src.models.components.embeddings import TokenEmbedding
from src.models.components.positional_encoding import SinusoidalPositionalEncoding


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention tự cài đặt hoàn toàn từ đầu, hỗ trợ trích xuất attention weights."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % nhead == 0, f"d_model ({d_model}) phải chia hết cho nhead ({nhead})"
        self.d_model = d_model
        self.nhead = nhead
        self.d_k = d_model // nhead

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,                       # [B, Lq, D]
        key: torch.Tensor,                         # [B, Lk, D]
        value: torch.Tensor,                       # [B, Lk, D]
        key_padding_mask: Optional[torch.Tensor] = None,  # [B, Lk], True = mask
        attn_mask: Optional[torch.Tensor] = None,         # [Lq, Lk], True = mask
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, Lq, _ = query.size()
        Lk = key.size(1)

        Q = self.W_q(query).view(B, Lq, self.nhead, self.d_k).transpose(1, 2)  # [B, H, Lq, dk]
        K = self.W_k(key).view(B, Lk, self.nhead, self.d_k).transpose(1, 2)    # [B, H, Lk, dk]
        V = self.W_v(value).view(B, Lk, self.nhead, self.d_k).transpose(1, 2)  # [B, H, Lk, dk]

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)    # [B, H, Lq, Lk]

        neg_inf = torch.finfo(scores.dtype).min
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), neg_inf)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask.unsqueeze(0).unsqueeze(0), neg_inf)

        attn_probs = F.softmax(scores, dim=-1)
        attn_probs = torch.nan_to_num(attn_probs, nan=0.0)
        attn_dropped = self.dropout(attn_probs)

        context = torch.matmul(attn_dropped, V)                                # [B, H, Lq, dk]
        context = context.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        out = self.W_o(context)
        # Trả về trọng số trung bình qua các head [B, Lq, Lk] để vẽ Heatmap
        return out, attn_probs.mean(dim=1)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float, norm_first: bool = False):
        super().__init__()
        self.norm_first = norm_first
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ffn = PositionwiseFeedForward(d_model, dim_feedforward, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_key_padding_mask: torch.Tensor) -> torch.Tensor:
        if self.norm_first:
            sa_out, _ = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), key_padding_mask=src_key_padding_mask)
            x = x + self.drop1(sa_out)
            x = x + self.drop2(self.ffn(self.norm2(x)))
        else:
            sa_out, _ = self.self_attn(x, x, x, key_padding_mask=src_key_padding_mask)
            x = self.norm1(x + self.drop1(sa_out))
            x = self.norm2(x + self.drop2(self.ffn(x)))
        return x


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float, norm_first: bool = False):
        super().__init__()
        self.norm_first = norm_first
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.cross_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ffn = PositionwiseFeedForward(d_model, dim_feedforward, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.drop3 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_causal_mask: torch.Tensor,
        tgt_key_padding_mask: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.norm_first:
            nx = self.norm1(x)
            sa_out, _ = self.self_attn(nx, nx, nx, key_padding_mask=tgt_key_padding_mask, attn_mask=tgt_causal_mask)
            x = x + self.drop1(sa_out)
            ca_out, cross_w = self.cross_attn(self.norm2(x), memory, memory, key_padding_mask=src_key_padding_mask)
            x = x + self.drop2(ca_out)
            x = x + self.drop3(self.ffn(self.norm3(x)))
        else:
            sa_out, _ = self.self_attn(x, x, x, key_padding_mask=tgt_key_padding_mask, attn_mask=tgt_causal_mask)
            x = self.norm1(x + self.drop1(sa_out))
            ca_out, cross_w = self.cross_attn(x, memory, memory, key_padding_mask=src_key_padding_mask)
            x = self.norm2(x + self.drop2(ca_out))
            x = self.norm3(x + self.drop3(self.ffn(x)))
        return x, cross_w


class TransformerNMT(BaseNMTModel):
    """Transformer Encoder-Decoder huấn luyện hoàn toàn từ đầu (Vaswani et al., 2017)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 4,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout: float = 0.3,
        use_positional_encoding: bool = True,
        norm_first: bool = False,
        tie_embeddings: bool = True,
        pad_id: int = 0,
    ):
        super().__init__(vocab_size=vocab_size, pad_id=pad_id)
        self.d_model = d_model
        self.norm_first = norm_first

        self.embedding = TokenEmbedding(vocab_size, d_model, pad_id=pad_id, scale=True)
        self.pos_encoder = SinusoidalPositionalEncoding(d_model, dropout=dropout, enabled=use_positional_encoding)

        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, norm_first=norm_first)
            for _ in range(num_encoder_layers)
        ])
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, norm_first=norm_first)
            for _ in range(num_decoder_layers)
        ])
        self.enc_final_norm = nn.LayerNorm(d_model) if norm_first else nn.Identity()
        self.dec_final_norm = nn.LayerNorm(d_model) if norm_first else nn.Identity()

        self.out_proj = nn.Linear(d_model, vocab_size, bias=not tie_embeddings)
        self._init_parameters()
        if tie_embeddings:
            self.out_proj.weight = self.embedding.embedding.weight

    def _init_parameters(self) -> None:
        for name, p in self.named_parameters():
            if "embedding" in name:
                continue
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    @staticmethod
    def _generate_causal_mask(sz: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones((sz, sz), dtype=torch.bool, device=device), diagonal=1)

    def encode(self, src: torch.Tensor, src_lens: torch.Tensor) -> Dict[str, Any]:
        src_pad_mask = src == self.pad_id
        x = self.pos_encoder(self.embedding(src))
        for layer in self.encoder_layers:
            x = layer(x, src_pad_mask)
        memory = self.enc_final_norm(x)
        return {"memory": memory, "src_pad_mask": src_pad_mask}

    def init_decoder_state(self, encoder_state: Dict[str, Any]) -> Any:
        return None

    def _decode(
        self,
        tgt_in: torch.Tensor,
        memory: torch.Tensor,
        src_pad_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        T = tgt_in.size(1)
        tgt_pad_mask = tgt_in == self.pad_id
        causal_mask = self._generate_causal_mask(T, tgt_in.device)

        y = self.pos_encoder(self.embedding(tgt_in))
        last_cross_w = None
        for layer in self.decoder_layers:
            y, last_cross_w = layer(y, memory, causal_mask, tgt_pad_mask, src_pad_mask)
        y = self.dec_final_norm(y)
        logits = self.out_proj(y)
        return logits, last_cross_w

    def forward(
        self,
        src: torch.Tensor,
        src_lens: torch.Tensor,
        tgt_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        enc_state = self.encode(src, src_lens)
        return self._decode(tgt_in, enc_state["memory"], enc_state["src_pad_mask"])

    def decode_step(
        self,
        tgt_prefix: torch.Tensor,
        encoder_state: Dict[str, Any],
        dec_state: Any,
    ) -> Tuple[torch.Tensor, Any, Optional[torch.Tensor]]:
        logits, cross_w = self._decode(tgt_prefix, encoder_state["memory"], encoder_state["src_pad_mask"])
        return logits[:, -1, :], None, cross_w[:, -1, :]
