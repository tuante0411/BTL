import random
import re
from pathlib import Path
from typing import List, Tuple

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def read_parallel(src_path: Path, tgt_path: Path) -> List[Tuple[str, str]]:
    with open(src_path, "r", encoding="utf-8") as fs, open(tgt_path, "r", encoding="utf-8") as ft:
        src_lines = [normalize_text(line) for line in fs]
        tgt_lines = [normalize_text(line) for line in ft]
    assert len(src_lines) == len(tgt_lines), "Số dòng file nguồn và file đích không khớp!"
    return list(zip(src_lines, tgt_lines))


def write_parallel(
    pairs: List[Tuple[str, str]],
    out_dir: Path,
    prefix: str,
    src_lang: str,
    tgt_lang: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (
        open(out_dir / f"{prefix}.{src_lang}", "w", encoding="utf-8") as fs,
        open(out_dir / f"{prefix}.{tgt_lang}", "w", encoding="utf-8") as ft,
    ):
        for s, t in pairs:
            fs.write(s + "\n")
            ft.write(t + "\n")


def filter_train_pairs(
    pairs: List[Tuple[str, str]],
    max_len: int = 150,
    max_ratio: float = 2.5,
) -> List[Tuple[str, str]]:
    """Chỉ lọc câu rỗng, câu quá dài, lệch độ dài cực đoan và câu trùng trên tập Train."""
    cleaned: List[Tuple[str, str]] = []
    seen = set()
    for s, t in pairs:
        if not s or not t:
            continue
        ls, lt = len(s.split()), len(t.split())
        if ls == 0 or lt == 0 or ls > max_len or lt > max_len:
            continue
        if max(ls / lt, lt / ls) > max_ratio:
            continue
        if (s, t) in seen:
            continue
        seen.add((s, t))
        cleaned.append((s, t))
    return cleaned


def prepare_splits(
    raw_dir: str | Path,
    processed_dir: str | Path,
    src_lang: str = "en",
    tgt_lang: str = "de",
    max_train_len: int = 150,
    max_len_ratio: float = 2.5,
    subset_pcts: Tuple[int, ...] = (10, 25, 50, 100),
    seed: int = 42,
) -> None:
    """
    Làm sạch tập Train, sinh 4 tập con lồng nhau (10% ⊂ 25% ⊂ 50% ⊂ 100%) cho Q2.
    Giữ nguyên toàn bộ câu tập Validation và Test.
    """
    in_dir = Path(raw_dir) / f"{src_lang}-{tgt_lang}"
    out_dir = Path(processed_dir) / f"{src_lang}-{tgt_lang}"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_train = read_parallel(in_dir / f"train.{src_lang}", in_dir / f"train.{tgt_lang}")
    clean_train = filter_train_pairs(raw_train, max_len=max_train_len, max_ratio=max_len_ratio)
    rng = random.Random(seed)
    rng.shuffle(clean_train)
    print(f"[Preprocess] Train: {len(raw_train):,} -> {len(clean_train):,} cặp sau khi làm sạch.")

    n_total = len(clean_train)
    for pct in sorted(subset_pcts):
        k = max(1, int(round(n_total * pct / 100.0)))
        sub_pairs = clean_train[:k]
        write_parallel(sub_pairs, out_dir, f"train_{pct}pct", src_lang, tgt_lang)
        print(f"  - Lưu train_{pct}pct: {len(sub_pairs):,} cặp câu")

    for split in ("validation", "test"):
        pairs = read_parallel(in_dir / f"{split}.{src_lang}", in_dir / f"{split}.{tgt_lang}")
        write_parallel(pairs, out_dir, split, src_lang, tgt_lang)
        print(f"  - Lưu {split} (nguyên bản): {len(pairs):,} cặp câu")
