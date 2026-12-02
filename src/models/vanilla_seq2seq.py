from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from src.models.base_model import BaseNMTModel
from src.models.components.embeddings import TokenEmbedding


class VanillaSeq2Seq(BaseNMTModel):
    """
    Baseline 1: Encoder-Decoder LSTM KHÔNG có Attention.
    Toàn bộ câu nguồn bị nén vào vector trạng thái ẩn cuối cùng (information bottleneck).
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.3,
        tie_embeddings: bool = True,
        pad_id: int = 0,
    ):
        super().__init__(vocab_size=vocab_size, pad_id=pad_id)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_dirs = 2 if bidirectional else 1

        # Shared BPE embedding cho cả Encoder và Decoder
        self.embedding = TokenEmbedding(vocab_size, embed_dim, pad_id=pad_id, scale=False)
        self.dropout = nn.Dropout(dropout)

        self.encoder = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Chiếu trạng thái cuối của Encoder (nếu 2 chiều) sang kích thước Decoder
        if bidirectional:
            self.bridge_h = nn.Linear(hidden_dim * 2, hidden_dim)
            self.bridge_c = nn.Linear(hidden_dim * 2, hidden_dim)
        else:
            self.bridge_h = None
            self.bridge_c = None

        self.decoder = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        if tie_embeddings:
            self.pre_out = nn.Linear(hidden_dim, embed_dim)
            self.out_proj = nn.Linear(embed_dim, vocab_size, bias=False)
            self.out_proj.weight = self.embedding.embedding.weight
        else:
            self.pre_out = None
            self.out_proj = nn.Linear(hidden_dim, vocab_size)

    def _bridge(self, h: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.bidirectional:
            return h.contiguous(), c.contiguous()
        # [num_layers * 2, B, H] -> [num_layers, B, 2H] -> [num_layers, B, H]
        B = h.size(1)
        h = h.view(self.num_layers, 2, B, self.hidden_dim)
        c = c.view(self.num_layers, 2, B, self.hidden_dim)
        h_cat = torch.cat([h[:, 0], h[:, 1]], dim=-1)
        c_cat = torch.cat([c[:, 0], c[:, 1]], dim=-1)
        return torch.tanh(self.bridge_h(h_cat)).contiguous(), torch.tanh(self.bridge_c(c_cat)).contiguous()

    def encode(self, src: torch.Tensor, src_lens: torch.Tensor) -> Dict[str, Any]:
        emb = self.dropout(self.embedding(src))
        packed = pack_padded_sequence(emb, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, c) = self.encoder(packed)
        h0, c0 = self._bridge(h, c)
        return {"init_hidden": (h0, c0)}

    def init_decoder_state(self, encoder_state: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        return encoder_state["init_hidden"]

    def _project_logits(self, dec_out: torch.Tensor) -> torch.Tensor:
        dec_out = self.dropout(dec_out)
        if self.pre_out is not None:
            dec_out = torch.tanh(self.pre_out(dec_out))
        return self.out_proj(dec_out)

    def forward(
        self,
        src: torch.Tensor,
        src_lens: torch.Tensor,
        tgt_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        enc_state = self.encode(src, src_lens)
        tgt_emb = self.dropout(self.embedding(tgt_in))
        dec_out, _ = self.decoder(tgt_emb, enc_state["init_hidden"])
        logits = self._project_logits(dec_out)
        return logits, None

    def decode_step(
        self,
        tgt_prefix: torch.Tensor,
        encoder_state: Dict[str, Any],
        dec_state: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Optional[torch.Tensor]]:
        last_tok = tgt_prefix[:, -1:]                     # [B, 1]
        emb = self.embedding(last_tok)                    # [B, 1, E]
        dec_out, new_state = self.decoder(emb, dec_state) # [B, 1, H]
        logits = self._project_logits(dec_out[:, 0, :])   # [B, V]
        return logits, new_state, None
