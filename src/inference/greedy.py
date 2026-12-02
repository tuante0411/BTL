from __future__ import annotations
from typing import TYPE_CHECKING, List, Optional, Tuple
import torch

if TYPE_CHECKING:
    from src.data.tokenizer import FromScratchBPETokenizer
from src.models.base_model import BaseNMTModel


@torch.no_grad()
def greedy_decode_batch(
    model: BaseNMTModel,
    src: torch.Tensor,
    src_lens: torch.Tensor,
    tokenizer: FromScratchBPETokenizer,
    max_len: int = 160,
    return_attention: bool = False,
) -> Tuple[List[List[int]], List[str], Optional[List[torch.Tensor]]]:
    """Giải mã tham lam (k=1) theo batch cho Validation nhanh và thí nghiệm Ablation Greedy."""
    model.eval()
    device = src.device
    B = src.size(0)
    max_len = min(max_len, int(src_lens.max().item() * 1.5) + 10)

    enc_state = model.encode(src, src_lens)
    dec_state = model.init_decoder_state(enc_state)

    ys = torch.full((B, 1), tokenizer.BOS_ID, dtype=torch.long, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    attn_steps: List[torch.Tensor] = []

    for _ in range(max_len):
        logits, dec_state, step_attn = model.decode_step(ys, enc_state, dec_state)
        next_tok = logits.argmax(dim=-1)  # [B]
        next_tok = torch.where(finished, torch.full_like(next_tok, tokenizer.PAD_ID), next_tok)
        ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)

        if return_attention and step_attn is not None:
            attn_steps.append(step_attn.detach().cpu())

        finished = finished | (next_tok == tokenizer.EOS_ID)
        if finished.all():
            break

    seq_ids: List[List[int]] = []
    texts: List[str] = []
    attn_maps: Optional[List[torch.Tensor]] = [] if (return_attention and attn_steps) else None

    stacked_attn = torch.stack(attn_steps, dim=1) if attn_steps else None  # [B, T_gen, S]

    for b in range(B):
        raw_ids = ys[b, 1:].tolist()  # Bỏ BOS ở đầu
        trimmed = []
        for idx in raw_ids:
            if idx == tokenizer.EOS_ID:
                break
            if idx != tokenizer.PAD_ID:
                trimmed.append(idx)
        seq_ids.append(trimmed)
        texts.append(tokenizer.decode(trimmed))
        if attn_maps is not None and stacked_attn is not None:
            t_len = max(1, len(trimmed))
            s_len = int(src_lens[b].item())
            attn_maps.append(stacked_attn[b, :t_len, :s_len])

    return seq_ids, texts, attn_maps
