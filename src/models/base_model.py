from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn


class BaseNMTModel(nn.Module, ABC):
    """Giao diện thống nhất cho cả 3 kiến trúc: VanillaSeq2Seq, Seq2SeqAttention, Transformer."""

    def __init__(self, vocab_size: int, pad_id: int = 0):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_id = pad_id

    @abstractmethod
    def forward(
        self,
        src: torch.Tensor,       # [B, S]
        src_lens: torch.Tensor,  # [B]
        tgt_in: torch.Tensor,    # [B, T]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Trả về (logits [B, T, V], attn_weights [B, T, S] hoặc None)."""

    @abstractmethod
    def encode(self, src: torch.Tensor, src_lens: torch.Tensor) -> Dict[str, Any]:
        """Mã hóa câu nguồn một lần duy nhất trước khi giải mã tự hồi quy."""

    @abstractmethod
    def init_decoder_state(self, encoder_state: Dict[str, Any]) -> Any:
        """Khởi tạo trạng thái ban đầu cho Decoder từ đầu ra Encoder."""

    @abstractmethod
    def decode_step(
        self,
        tgt_prefix: torch.Tensor,       # [B, t] chuỗi token đã sinh (từ BOS đến bước hiện tại)
        encoder_state: Dict[str, Any],
        dec_state: Any,
    ) -> Tuple[torch.Tensor, Any, Optional[torch.Tensor]]:
        """Trả về (step_logits [B, V], new_dec_state, step_attn [B, S] hoặc None)."""

    def reorder_encoder_state(self, encoder_state: Dict[str, Any], indices: torch.Tensor) -> Dict[str, Any]:
        reordered = {}
        for k, v in encoder_state.items():
            if isinstance(v, torch.Tensor):
                reordered[k] = v.index_select(0, indices)
            elif isinstance(v, tuple):
                reordered[k] = tuple(t.index_select(1, indices) for t in v)
            else:
                reordered[k] = v
        return reordered

    def reorder_decoder_state(self, dec_state: Any, indices: torch.Tensor) -> Any:
        if dec_state is None:
            return None
        if isinstance(dec_state, tuple):
            # (h, c) có shape [num_layers, B, H]
            return tuple(t.index_select(1, indices) for t in dec_state)
        return dec_state

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(cfg: Dict[str, Any], vocab_size: int, pad_id: int = 0) -> BaseNMTModel:
    from src.models.vanilla_seq2seq import VanillaSeq2Seq
    from src.models.seq2seq_attention import Seq2SeqAttention
    from src.models.transformer import TransformerNMT

    mcfg = cfg["model"]
    mtype = mcfg["type"]
    if mtype == "vanilla_seq2seq":
        return VanillaSeq2Seq(
            vocab_size=vocab_size,
            embed_dim=mcfg["embed_dim"],
            hidden_dim=mcfg["hidden_dim"],
            num_layers=mcfg["num_layers"],
            bidirectional=mcfg.get("bidirectional", True),
            dropout=mcfg["dropout"],
            tie_embeddings=mcfg.get("tie_embeddings", True),
            pad_id=pad_id,
        )
    if mtype == "seq2seq_attn":
        return Seq2SeqAttention(
            vocab_size=vocab_size,
            embed_dim=mcfg["embed_dim"],
            hidden_dim=mcfg["hidden_dim"],
            num_layers=mcfg["num_layers"],
            bidirectional=mcfg.get("bidirectional", True),
            attention_type=mcfg.get("attention_type", "luong"),
            dropout=mcfg["dropout"],
            tie_embeddings=mcfg.get("tie_embeddings", True),
            pad_id=pad_id,
        )
    if mtype == "transformer":
        return TransformerNMT(
            vocab_size=vocab_size,
            d_model=mcfg["d_model"],
            nhead=mcfg["nhead"],
            num_encoder_layers=mcfg["num_encoder_layers"],
            num_decoder_layers=mcfg["num_decoder_layers"],
            dim_feedforward=mcfg["dim_feedforward"],
            dropout=mcfg["dropout"],
            use_positional_encoding=mcfg.get("use_positional_encoding", True),
            norm_first=mcfg.get("norm_first", False),
            tie_embeddings=mcfg.get("tie_embeddings", True),
            pad_id=pad_id,
        )
    raise ValueError(f"Không hỗ trợ loại mô hình: {mtype}")
