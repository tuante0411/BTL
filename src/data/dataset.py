import random
from pathlib import Path
from typing import Dict, Iterator, List, Tuple
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler

from src.data.tokenizer import FromScratchBPETokenizer


class TranslationDataset(Dataset):
    """Dataset cặp câu đã mã hóa BPE, hỗ trợ Dynamic Batching."""

    def __init__(
        self,
        src_path: str | Path,
        tgt_path: str | Path,
        tokenizer: FromScratchBPETokenizer,
        max_tokens_seq: int = 200,
    ):
        self.tokenizer = tokenizer
        self.src_raw: List[str] = []
        self.tgt_raw: List[str] = []
        self.src_ids: List[List[int]] = []
        self.tgt_ids: List[List[int]] = []

        with open(src_path, "r", encoding="utf-8") as fs, open(tgt_path, "r", encoding="utf-8") as ft:
            for s_line, t_line in zip(fs, ft):
                s_text = s_line.strip()
                t_text = t_line.strip()
                s_tok = tokenizer.encode(s_text, add_bos=True, add_eos=True)
                t_tok = tokenizer.encode(t_text, add_bos=True, add_eos=True)
                if len(s_tok) > max_tokens_seq:
                    s_tok = s_tok[: max_tokens_seq - 1] + [tokenizer.EOS_ID]
                if len(t_tok) > max_tokens_seq:
                    t_tok = t_tok[: max_tokens_seq - 1] + [tokenizer.EOS_ID]
                self.src_raw.append(s_text)
                self.tgt_raw.append(t_text)
                self.src_ids.append(s_tok)
                self.tgt_ids.append(t_tok)

        self.lengths = [max(len(s), len(t)) for s, t in zip(self.src_ids, self.tgt_ids)]

    def __len__(self) -> int:
        return len(self.src_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, str, int]:
        return (
            torch.tensor(self.src_ids[idx], dtype=torch.long),
            torch.tensor(self.tgt_ids[idx], dtype=torch.long),
            self.src_raw[idx],
            self.tgt_raw[idx],
            idx,
        )


class TokenBucketBatchSampler(Sampler[List[int]]):
    """Gom câu có độ dài gần nhau vào batch giới hạn theo max_tokens."""

    def __init__(
        self,
        lengths: List[int],
        max_tokens: int = 4096,
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.lengths = lengths
        self.max_tokens = max_tokens
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _build_batches(self) -> List[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            indices.sort(key=lambda i: self.lengths[i] + rng.uniform(-3.0, 3.0))
        else:
            indices.sort(key=lambda i: self.lengths[i])

        batches: List[List[int]] = []
        current: List[int] = []
        max_len = 0
        for idx in indices:
            seq_len = self.lengths[idx]
            new_max = max(max_len, seq_len)
            if current and (len(current) + 1) * new_max > self.max_tokens:
                batches.append(current)
                current = [idx]
                max_len = seq_len
            else:
                current.append(idx)
                max_len = new_max
        if current:
            batches.append(current)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self) -> Iterator[List[int]]:
        yield from self._build_batches()

    def __len__(self) -> int:
        return len(self._build_batches())


def make_collate_fn(pad_id: int = FromScratchBPETokenizer.PAD_ID):
    def collate_fn(batch) -> Dict[str, object]:
        src_seqs, tgt_seqs, src_raws, tgt_raws, indices = zip(*batch)
        src_lens = torch.tensor([len(s) for s in src_seqs], dtype=torch.long)
        tgt_lens = torch.tensor([len(t) for t in tgt_seqs], dtype=torch.long)
        src_padded = pad_sequence(src_seqs, batch_first=True, padding_value=pad_id)
        tgt_padded = pad_sequence(tgt_seqs, batch_first=True, padding_value=pad_id)
        return {
            "src": src_padded,
            "tgt": tgt_padded,
            "src_lens": src_lens,
            "tgt_lens": tgt_lens,
            "src_raw": list(src_raws),
            "tgt_raw": list(tgt_raws),
            "indices": list(indices),
        }

    return collate_fn
