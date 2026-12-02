from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.models.base_model import BaseNMTModel
from src.models.components.attention import BahdanauAttention, LuongAttention
from src.models.components.embeddings import TokenEmbedding


class Seq2SeqAttention(BaseNMTModel):
    """
    Baseline 2: Encoder-Decoder LSTM có cơ chế Attention (Luong hoặc Bahdanau).
    Trả về ma trận trọng số Attention [B, T, S] để trực quan hóa Heatmap cho Q1.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 2,
        bidirectional: bool = True,
        attention_type: str = "luong",
        dropout: float = 0.3,
        tie_embeddings: bool = True,
        pad_id: int = 0,
    ):
        super().__init__(vocab_size=vocab_size, pad_id=pad_id)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.enc_out_dim = hidden_dim * (2 if bidirectional else 1)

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

        if attention_type == "luong":
            self.attention = LuongAttention(dec_dim=hidden_dim, enc_dim=self.enc_out_dim)
        elif attention_type == "bahdanau":
            self.attention = BahdanauAttention(dec_dim=hidden_dim, enc_dim=self.enc_out_dim, attn_dim=hidden_dim // 2)
        else:
            raise ValueError(f"attention_type phải là 'luong' hoặc 'bahdanau', nhận được: {attention_type}")

        # Hợp nhất [h_t ; context_t] -> vector biểu diễn đầu ra
        comb_out_dim = embed_dim if tie_embeddings else hidden_dim
        self.concat_proj = nn.Linear(hidden_dim + self.enc_out_dim, comb_out_dim)
        self.out_proj = nn.Linear(comb_out_dim, vocab_size, bias=not tie_embeddings)
        if tie_embeddings:
            self.out_proj.weight = self.embedding.embedding.weight

    def _bridge(self, h: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.bidirectional:
            return h.contiguous(), c.contiguous()
        B = h.size(1)
        h = h.view(self.num_layers, 2, B, self.hidden_dim)
        c = c.view(self.num_layers, 2, B, self.hidden_dim)
        h_cat = torch.cat([h[:, 0], h[:, 1]], dim=-1)
        c_cat = torch.cat([c[:, 0], c[:, 1]], dim=-1)
        return torch.tanh(self.bridge_h(h_cat)).contiguous(), torch.tanh(self.bridge_c(c_cat)).contiguous()

    def encode(self, src: torch.Tensor, src_lens: torch.Tensor) -> Dict[str, Any]:
        S = src.size(1)
        src_pad_mask = src == self.pad_id
        emb = self.dropout(self.embedding(src))
        packed = pack_padded_sequence(emb, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        enc_packed, (h, c) = self.encoder(packed)
        enc_out, _ = pad_packed_sequence(enc_packed, batch_first=True, total_length=S)
        h0, c0 = self._bridge(h, c)
        return {
            "enc_out": enc_out,            # [B, S, enc_out_dim]
            "src_pad_mask": src_pad_mask,  # [B, S]
            "init_hidden": (h0, c0),
        }

    def init_decoder_state(self, encoder_state: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        return encoder_state["init_hidden"]

    def _attend_and_project(
        self,
        dec_step_out: torch.Tensor,  # [B, H]
        enc_out: torch.Tensor,       # [B, S, enc_out_dim]
        src_pad_mask: torch.Tensor,  # [B, S]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        context, attn_w = self.attention(dec_step_out, enc_out, src_pad_mask)
        combined = torch.tanh(self.concat_proj(torch.cat([dec_step_out, context], dim=-1)))
        logits = self.out_proj(self.dropout(combined))
        return logits, attn_w

    def forward(
        self,
        src: torch.Tensor,
        src_lens: torch.Tensor,
        tgt_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        enc_state = self.encode(src, src_lens)
        enc_out = enc_state["enc_out"]
        src_pad_mask = enc_state["src_pad_mask"]

        tgt_emb = self.dropout(self.embedding(tgt_in))
        dec_out, _ = self.decoder(tgt_emb, enc_state["init_hidden"])

        if isinstance(self.attention, LuongAttention):
            proj_keys = self.attention.proj(enc_out)
            scores = torch.bmm(dec_out, proj_keys.transpose(1, 2))
            scores = scores.masked_fill(
                src_pad_mask.unsqueeze(1), torch.finfo(scores.dtype).min
            )
            attn_weights = torch.softmax(scores, dim=-1)
            contexts = torch.bmm(attn_weights, enc_out)
            combined = torch.tanh(self.concat_proj(torch.cat([dec_out, contexts], dim=-1)))
            logits = self.out_proj(self.dropout(combined))
            return logits, attn_weights

        wk_enc = self.attention.W_k(enc_out)
        wq_dec = self.attention.W_q(dec_out)
        neg_inf = torch.finfo(wk_enc.dtype).min

        T = dec_out.size(1)
        attn_list = []
        ctx_list = []
        for t in range(T):
            energy = torch.tanh(wq_dec[:, t : t + 1, :] + wk_enc)
            scores = self.attention.v(energy).squeeze(-1)
            scores = scores.masked_fill(src_pad_mask, neg_inf)
            step_attn = torch.softmax(scores, dim=-1)
            step_ctx = torch.bmm(step_attn.unsqueeze(1), enc_out).squeeze(1)
            attn_list.append(step_attn.unsqueeze(1))
            ctx_list.append(step_ctx.unsqueeze(1))

        attn_weights = torch.cat(attn_list, dim=1)
        contexts = torch.cat(ctx_list, dim=1)
        combined = torch.tanh(self.concat_proj(torch.cat([dec_out, contexts], dim=-1)))
        logits = self.out_proj(self.dropout(combined))
        return logits, attn_weights
    def decode_step(
        self,
        tgt_prefix: torch.Tensor,
        encoder_state: Dict[str, Any],
        dec_state: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Optional[torch.Tensor]]:
        last_tok = tgt_prefix[:, -1:]
        emb = self.embedding(last_tok)
        dec_out, new_state = self.decoder(emb, dec_state)
        logits, step_attn = self._attend_and_project(
            dec_out[:, 0, :],
            encoder_state["enc_out"],
            encoder_state["src_pad_mask"],
        )
        return logits, new_state, step_attn
