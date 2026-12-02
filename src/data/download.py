import html
import io
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple
import requests

_SEG_RE = re.compile(r'<seg\s+id=["\']\d+["\']>\s*(.*?)\s*</seg>')


def _save_parallel(
    pairs: List[Tuple[str, str]],
    out_dir: Path,
    split: str,
    src_lang: str,
    tgt_lang: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    src_path = out_dir / f"{split}.{src_lang}"
    tgt_path = out_dir / f"{split}.{tgt_lang}"
    with open(src_path, "w", encoding="utf-8") as fs, open(tgt_path, "w", encoding="utf-8") as ft:
        for s, t in pairs:
            fs.write(s.replace("\n", " ").strip() + "\n")
            ft.write(t.replace("\n", " ").strip() + "\n")


def _extract_train_pairs(src_text: str, tgt_text: str) -> List[Tuple[str, str]]:
    """Lọc cặp câu train.tags theo từng dòng đồng bộ để không bao giờ lệch hàng."""
    src_lines = src_text.splitlines()
    tgt_lines = tgt_text.splitlines()
    pairs: List[Tuple[str, str]] = []
    for s_raw, t_raw in zip(src_lines, tgt_lines):
        s, t = s_raw.strip(), t_raw.strip()
        if not s or not t:
            continue
        if s.startswith("<") or t.startswith("<"):
            continue
        pairs.append((html.unescape(s), html.unescape(t)))
    return pairs


def _extract_xml_segs(text: str) -> List[str]:
    return [html.unescape(m.group(1).strip()) for m in _SEG_RE.finditer(text)]


def _download_via_direct_zip(out_dir: Path, src_lang: str, tgt_lang: str) -> Dict[str, int]:
    """Tải trực tiếp gói .zip chính thức của IWSLT 2017 từ HuggingFace."""
    pair = f"{src_lang}-{tgt_lang}"
    url = (
        f"https://huggingface.co/datasets/IWSLT/iwslt2017/resolve/main/"
        f"data/2017-01-trnted/texts/{src_lang}/{tgt_lang}/{pair}.zip"
    )
    print(f"[Download] Đang tải trực tiếp gói gốc IWSLT 2017 từ:\n  {url}")
    resp = requests.get(url, timeout=180)
    resp.raise_for_status()
    print(f"[Download] Tải xong ({len(resp.content) / (1024 * 1024):.1f} MB). Đang giải nén...")

    with zipfile.ZipFile(io.BytesIO(resp.content), mode="r") as zf:
        members = {Path(name).name: name for name in zf.namelist() if not name.endswith("/")}

        # 1. Tập Train
        tr_s_name = f"train.tags.{pair}.{src_lang}"
        tr_t_name = f"train.tags.{pair}.{tgt_lang}"
        if tr_s_name not in members or tr_t_name not in members:
            raise RuntimeError(f"Không thấy {tr_s_name}/{tr_t_name} trong file zip.")

        train_pairs = _extract_train_pairs(
            zf.read(members[tr_s_name]).decode("utf-8"),
            zf.read(members[tr_t_name]).decode("utf-8"),
        )

        # 2. Hàm đọc XML cho Validation (dev2010) & Test (tst2015..tst2010)
        def load_xml_pairs(prefix: str) -> List[Tuple[str, str]]:
            s_file = f"IWSLT17.TED.{prefix}.{pair}.{src_lang}.xml"
            t_file = f"IWSLT17.TED.{prefix}.{pair}.{tgt_lang}.xml"
            if s_file in members and t_file in members:
                s_lines = _extract_xml_segs(zf.read(members[s_file]).decode("utf-8"))
                t_lines = _extract_xml_segs(zf.read(members[t_file]).decode("utf-8"))
                if len(s_lines) == len(t_lines) and len(s_lines) > 0:
                    return list(zip(s_lines, t_lines))
            return []

        val_pairs = load_xml_pairs("dev2010")
        test_pairs: List[Tuple[str, str]] = []
        for test_tag in ("tst2015", "tst2014", "tst2013", "tst2012", "tst2011", "tst2010"):
            cand = load_xml_pairs(test_tag)
            if cand:
                test_pairs = cand
                print(f"  - Chọn tập kiểm thử chuẩn: {test_tag} ({len(cand):,} câu)")
                break

    if not train_pairs or not val_pairs or not test_pairs:
        raise RuntimeError(
            f"Trích xuất dữ liệu không đầy đủ: train={len(train_pairs)}, "
            f"val={len(val_pairs)}, test={len(test_pairs)}"
        )

    _save_parallel(train_pairs, out_dir, "train", src_lang, tgt_lang)
    _save_parallel(val_pairs, out_dir, "validation", src_lang, tgt_lang)
    _save_parallel(test_pairs, out_dir, "test", src_lang, tgt_lang)
    return {
        "train": len(train_pairs),
        "validation": len(val_pairs),
        "test": len(test_pairs),
    }


def download_iwslt2017(
    raw_dir: str | Path,
    src_lang: str = "en",
    tgt_lang: str = "de",
) -> Dict[str, int]:
    """
    Tải dữ liệu văn bản thô IWSLT 2017 (không dùng mô hình hay tokenizer pre-trained).
    Ưu tiên: (1) File cục bộ có sẵn -> (2) Tải trực tiếp gói .zip gốc từ IWSLT/iwslt2017.
    """
    out_dir = Path(raw_dir) / f"{src_lang}-{tgt_lang}"
    expected = [
        out_dir / f"{sp}.{lg}"
        for sp in ("train", "validation", "test")
        for lg in (src_lang, tgt_lang)
    ]
    if all(p.exists() and p.stat().st_size > 0 for p in expected):
        print(f"[Download] Dữ liệu thô đã tồn tại tại {out_dir}, bỏ qua tải lại.")
        return {
            sp: sum(1 for _ in open(out_dir / f"{sp}.{src_lang}", encoding="utf-8"))
            for sp in ("train", "validation", "test")
        }

    counts = _download_via_direct_zip(out_dir, src_lang, tgt_lang)
    for sp, n in counts.items():
        print(f"  - {sp}: {n:,} cặp câu")
    return counts