import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.evaluation.metrics import compute_corpus_metrics

DEFAULT_BUCKETS: List[Tuple[int, int]] = [
    (1, 10),
    (11, 20),
    (21, 30),
    (31, 40),
    (41, 1000),
]


def _bucket_label(lo: int, hi: int) -> str:
    return f">{lo - 1}" if hi >= 1000 else f"{lo}-{hi}"


def evaluate_by_length_buckets(
    sources: List[str],
    hyps: List[str],
    refs: List[str],
    buckets: List[Tuple[int, int]] = DEFAULT_BUCKETS,
) -> List[Dict[str, Any]]:
    """Phân nhóm theo độ dài câu nguồn (số từ) và tính BLEU/chrF++ cho từng nhóm (Q1)."""
    rows: List[Dict[str, Any]] = []
    src_word_lens = [len(s.split()) for s in sources]

    for lo, hi in buckets:
        idx = [i for i, l in enumerate(src_word_lens) if lo <= l <= hi]
        sub_hyps = [hyps[i] for i in idx]
        sub_refs = [refs[i] for i in idx]
        scores = compute_corpus_metrics(sub_hyps, sub_refs) if idx else {"bleu": 0.0, "chrf": 0.0}
        rows.append({
            "bucket": _bucket_label(lo, hi),
            "min_len": lo,
            "max_len": hi,
            "count": len(idx),
            "bleu": scores["bleu"],
            "chrf": scores["chrf"],
        })
    return rows


def save_bucket_results(rows: List[Dict[str, Any]], out_csv: str | Path, out_json: str | Path) -> None:
    out_csv, out_json = Path(out_csv), Path(out_json)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["bucket", "min_len", "max_len", "count", "bleu", "chrf"])
        writer.writeheader()
        writer.writerows(rows)
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
