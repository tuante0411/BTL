from __future__ import annotations
from typing import TYPE_CHECKING, List, Optional, Tuple
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from src.data.tokenizer import FromScratchBPETokenizer
from src.models.base_model import BaseNMTModel


def _length_penalty(length: int, alpha: float) -> float:
    return ((5.0 + length) / 6.0) ** alpha


@torch.no_grad()
def beam_search_single(
    model: BaseNMTModel,
    src_1: torch.Tensor,          # [1, S]
    src_len_1: torch.Tensor,      # [1]
    tokenizer: FromScratchBPETokenizer,
    beam_size: int = 5,
    max_len: int = 160,
    length_penalty: float = 0.6,
    return_attention: bool = False,
) -> Tuple[List[int], str, Optional[torch.Tensor]]:
    """Beam Search kèm Length Penalty chuẩn Google NMT và lưu vết Attention Map cho câu chiến thắng."""
    model.eval()
    device = src_1.device
    V = model.vocab_size
    max_len = min(max_len, int(src_len_1.item() * 1.5) + 10)

    enc_state = model.encode(src_1, src_len_1)
    dec_state = model.init_decoder_state(enc_state)

    # Bước 0: Mở rộng từ BOS -> beam_size nhánh đầu tiên
    ys = torch.full((1, 1), tokenizer.BOS_ID, dtype=torch.long, device=device)
    logits, dec_state, step_attn = model.decode_step(ys, enc_state, dec_state)
    log_probs = F.log_softmax(logits, dim=-1).squeeze(0)  # [V]
    top_scores, top_ids = torch.topk(log_probs, beam_size)

    # Nhân bản encoder_state & decoder_state cho K nhánh
    beam_idx0 = torch.zeros(beam_size, dtype=torch.long, device=device)
    enc_state = model.reorder_encoder_state(enc_state, beam_idx0)
    dec_state = model.reorder_decoder_state(dec_state, beam_idx0)

    seqs = torch.cat([
        torch.full((beam_size, 1), tokenizer.BOS_ID, dtype=torch.long, device=device),
        top_ids.unsqueeze(1),
    ], dim=1)  # [K, 2]
    scores = top_scores  # [K]

    has_attn = return_attention and (step_attn is not None)
    if has_attn:
        # [K, 1, S]
        attn_hist = step_attn.detach().cpu().unsqueeze(1).repeat(beam_size, 1, 1)
    else:
        attn_hist = None

    completed = []  # (norm_score, seq_ids, attn_tensor)
    alive_mask = top_ids != tokenizer.EOS_ID
    for k in range(beam_size):
        if top_ids[k].item() == tokenizer.EOS_ID:
            a = attn_hist[k] if attn_hist is not None else None
            completed.append((scores[k].item() / _length_penalty(1, length_penalty), [], a))
            scores[k] = -1e9

    for step in range(1, max_len):
        if len(completed) >= beam_size and not alive_mask.any():
            break

        logits, dec_state, step_attn = model.decode_step(seqs, enc_state, dec_state)
        log_probs = F.log_softmax(logits, dim=-1)  # [K, V]

        # Cộng điểm tích lũy: [K, V] -> [K * V]
        cand_scores = scores.unsqueeze(1) + log_probs
        cand_scores = cand_scores.view(-1)

        top_cand_scores, top_cand_idx = torch.topk(cand_scores, beam_size * 2)
        parent_beams = top_cand_idx // V
        next_tokens = top_cand_idx % V

        new_seqs = []
        new_scores = []
        new_parents = []
        new_attns = []

        for sc, p_idx, tok in zip(top_cand_scores.tolist(), parent_beams.tolist(), next_tokens.tolist()):
            if len(new_seqs) >= beam_size:
                break
            cur_seq = torch.cat([seqs[p_idx], torch.tensor([tok], device=device)])
            cur_attn = None
            if has_attn and step_attn is not None:
                cur_attn = torch.cat([attn_hist[p_idx], step_attn[p_idx].detach().cpu().unsqueeze(0)], dim=0)

            if tok == tokenizer.EOS_ID:
                gen_ids = cur_seq[1:-1].tolist()
                norm_sc = sc / _length_penalty(max(1, len(gen_ids)), length_penalty)
                completed.append((norm_sc, gen_ids, cur_attn))
            else:
                new_seqs.append(cur_seq)
                new_scores.append(sc)
                new_parents.append(p_idx)
                if cur_attn is not None:
                    new_attns.append(cur_attn)

        if not new_seqs:
            break

        # Đảm bảo luôn đủ beam_size phần tử nếu ít nhánh sống
        while len(new_seqs) < beam_size:
            new_seqs.append(new_seqs[-1])
            new_scores.append(-1e9)
            new_parents.append(new_parents[-1])
            if has_attn:
                new_attns.append(new_attns[-1])

        parent_tensor = torch.tensor(new_parents, dtype=torch.long, device=device)
        dec_state = model.reorder_decoder_state(dec_state, parent_tensor)
        seqs = torch.stack(new_seqs, dim=0)
        scores = torch.tensor(new_scores, dtype=torch.float, device=device)
        if has_attn:
            attn_hist = torch.stack(new_attns, dim=0)

        # Dừng sớm nếu điểm chuẩn hóa tốt nhất của nhánh sống không thể vượt ứng viên hoàn chỉnh
        if len(completed) >= beam_size:
            best_done = max(c[0] for c in completed)
            best_alive = scores.max().item() / _length_penalty(step + 1, length_penalty)
            if best_alive < best_done:
                break

    if completed:
        completed.sort(key=lambda x: x[0], reverse=True)
        _, best_ids, best_attn = completed[0]
    else:
        best_idx = int(scores.argmax().item())
        best_ids = seqs[best_idx, 1:].tolist()
        best_attn = attn_hist[best_idx] if attn_hist is not None else None

    if best_attn is not None:
        s_len = int(src_len_1.item())
        t_len = max(1, len(best_ids))
        best_attn = best_attn[:t_len, :s_len]

    return best_ids, tokenizer.decode(best_ids), best_attn


@torch.no_grad()
def beam_search_batch(
    model: BaseNMTModel,
    src: torch.Tensor,
    src_lens: torch.Tensor,
    tokenizer: FromScratchBPETokenizer,
    beam_size: int = 5,
    max_len: int = 160,
    length_penalty: float = 0.6,
    return_attention: bool = False,
) -> Tuple[List[List[int]], List[str], Optional[List[torch.Tensor]]]:
    seq_ids: List[List[int]] = []
    texts: List[str] = []
    attns: List[torch.Tensor] = []

    for b in range(src.size(0)):
        s_len = int(src_lens[b].item())
        ids, txt, attn = beam_search_single(
            model=model,
            src_1=src[b : b + 1, :s_len],
            src_len_1=src_lens[b : b + 1],
            tokenizer=tokenizer,
            beam_size=beam_size,
            max_len=max_len,
            length_penalty=length_penalty,
            return_attention=return_attention,
        )
        seq_ids.append(ids)
        texts.append(txt)
        if attn is not None:
            attns.append(attn)

    return seq_ids, texts, (attns if (return_attention and attns) else None)
