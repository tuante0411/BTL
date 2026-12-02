from pathlib import Path
from typing import List
import sentencepiece as spm


class FromScratchBPETokenizer:
    """
    Bộ tách từ Subword BPE huấn luyện 100% từ đầu bằng SentencePiece trên tập Train.
    Quy ước cố định: PAD=0, UNK=1, BOS=2, EOS=3.
    """

    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3

    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(self.model_path))

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = self.sp.encode(text, out_type=int)
        if add_bos:
            ids = [self.BOS_ID] + ids
        if add_eos:
            ids = ids + [self.EOS_ID]
        return ids

    def decode(self, ids: List[int]) -> str:
        clean_ids = []
        for i in ids:
            idx = int(i)
            if idx == self.EOS_ID:
                break
            if idx in (self.PAD_ID, self.BOS_ID):
                continue
            clean_ids.append(idx)
        return self.sp.decode(clean_ids)

    def ids_to_pieces(self, ids: List[int]) -> List[str]:
        return [self.sp.id_to_piece(int(i)) for i in ids]

    @classmethod
    def train(
        cls,
        input_files: List[str | Path],
        model_prefix: str | Path,
        vocab_size: int = 16000,
        character_coverage: float = 1.0,
    ) -> "FromScratchBPETokenizer":
        """Huấn luyện SentencePiece BPE chỉ từ các file tập Train (không rò rỉ Valid/Test)."""
        model_prefix = Path(model_prefix)
        model_prefix.parent.mkdir(parents=True, exist_ok=True)
        files_arg = ",".join(str(Path(p)) for p in input_files)

        spm.SentencePieceTrainer.train(
            input=files_arg,
            model_prefix=str(model_prefix),
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=character_coverage,
            pad_id=cls.PAD_ID,
            unk_id=cls.UNK_ID,
            bos_id=cls.BOS_ID,
            eos_id=cls.EOS_ID,
            pad_piece="<pad>",
            unk_piece="<unk>",
            bos_piece="<bos>",
            eos_piece="<eos>",
            byte_fallback=True,
            shuffle_input_sentence=True,
        )
        return cls(str(model_prefix) + ".model")
