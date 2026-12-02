import csv
import json
from pathlib import Path
from typing import Dict, List

from src.evaluation.metrics import compute_sentence_bleu

ERROR_TAXONOMY = [
    "Omission",
    "Repetition",
    "Hallucination",
    "Mistranslation/Rare",
    "Reordering",
    "Acceptable",
]


def load_predictions_jsonl(path: str | Path) -> List[Dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    records.sort(key=lambda r: r["id"])
    return records


def export_comparative_error_csv(
    pred_files: Dict[str, str | Path],
    out_csv: str | Path,
    num_samples: int = 60,
    min_long_samples: int = 20,
    long_threshold_words: int = 25,
) -> Path:
    """
    Hợp nhất bản dịch trên tập Test của các mô hình (vd: vanilla, seq2seq_attn, transformer),
    tính sentence-BLEU, chọn ra `num_samples` mẫu khó/sai tiêu biểu (gồm ít nhất `min_long_samples`
    câu dài để phục vụ Q1) và xuất ra file CSV sẵn sàng gán nhãn lỗi thủ công.
    """
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    model_names = list(pred_files.keys())
    loaded = {name: load_predictions_jsonl(p) for name, p in pred_files.items()}

    base_records = loaded[model_names[0]]
    n = len(base_records)
    for name, recs in loaded.items():
        assert len(recs) == n, f"Số lượng mẫu tập Test không khớp giữa {model_names[0]} và {name}"

    merged_rows = []
    for i in range(n):
        src = base_records[i]["source"]
        ref = base_records[i]["reference"]
        src_words = len(src.split())

        row = {
            "id": base_records[i]["id"],
            "src_word_len": src_words,
            "source": src,
            "reference": ref,
        }
        bleus = []
        for name in model_names:
            hyp = loaded[name][i]["prediction"]
            sb = compute_sentence_bleu(hyp, ref)
            row[f"pred_{name}"] = hyp
            row[f"bleu_{name}"] = sb
            row[f"error_type_{name}"] = ""
            bleus.append(sb)
        row["avg_bleu"] = round(sum(bleus) / len(bleus), 2)
        row["notes"] = ""
        merged_rows.append(row)

    # Chọn mẫu: ưu tiên câu dài có điểm BLEU thấp + câu ngắn/trung bình có điểm BLEU thấp
    long_candidates = sorted(
        [r for r in merged_rows if r["src_word_len"] >= long_threshold_words],
        key=lambda r: r["avg_bleu"],
    )
    selected_long = long_candidates[:min_long_samples]
    selected_ids = {r["id"] for r in selected_long}

    remaining = sorted(
        [r for r in merged_rows if r["id"] not in selected_ids],
        key=lambda r: r["avg_bleu"],
    )
    selected = selected_long + remaining[: max(0, num_samples - len(selected_long))]
    selected.sort(key=lambda r: r["avg_bleu"])

    fieldnames = ["id", "src_word_len", "source", "reference", "avg_bleu"]
    for name in model_names:
        fieldnames.extend([f"pred_{name}", f"bleu_{name}", f"error_type_{name}"])
    fieldnames.append("notes")

    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)

    print(f"[ErrorAnalysis] Đã xuất {len(selected)} mẫu lỗi ra {out_csv}")
    print(f"  Gợi ý nhãn hợp lệ cho cột error_type_*: {', '.join(ERROR_TAXONOMY)}")
    return out_csv
