import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.tokenizer import FromScratchBPETokenizer
from src.inference.beam_search import beam_search_batch
from src.inference.greedy import greedy_decode_batch
from src.models.base_model import build_model
from src.training.checkpoint import load_checkpoint

MODEL_SPECS = [
    ("Vanilla Seq2Seq", "vanilla_seq2seq"),
    ("Seq2Seq + Attention", "seq2seq_attn"),
    ("Transformer", "transformer"),
]

# Cache tokenizer để không phải load lại từ ổ cứng nếu 3 model dùng chung 1 file .model
_TOKENIZER_CACHE: Dict[str, FromScratchBPETokenizer] = {}


def get_tokenizer(tok_path: str) -> FromScratchBPETokenizer:
    resolved = str(Path(tok_path).resolve())
    if resolved not in _TOKENIZER_CACHE:
        _TOKENIZER_CACHE[resolved] = FromScratchBPETokenizer(resolved)
    return _TOKENIZER_CACHE[resolved]


def resolve_tokenizer_path(ckpt: dict, cfg: dict) -> str:
    subset_pct = cfg.get("data", {}).get("subset_pct", 100)
    candidates = [
        ckpt.get("tokenizer_path"),
        cfg.get("tokenizer_path"),
        cfg.get("data", {}).get("tokenizer_path"),
        ROOT_DIR / f"data/tokenizers/en-de/bpe_{subset_pct}pct.model",
        ROOT_DIR / "data/tokenizers/en-de/bpe_100pct.model",
    ]
    for p in candidates:
        if p and Path(p).exists():
            return str(p)

    found = list((ROOT_DIR / "data/tokenizers").glob("**/bpe_*.model"))
    if found:
        return str(found[0])
    raise FileNotFoundError("Không tìm thấy tệp tokenizer BPE (.model) trong data/tokenizers/.")


def load_bundle(ckpt_path: str, device: torch.device) -> dict:
    """Nạp trọng số mô hình, cấu hình và bộ tách từ BPE với kiểm tra khớp kích thước từ điển."""
    ckpt = load_checkpoint(ckpt_path, device=device)
    cfg = ckpt["config"]
    tok_path = resolve_tokenizer_path(ckpt, cfg)
    tokenizer = get_tokenizer(tok_path)

    # Kiểm tra vocab_size trong checkpoint (nếu có) để cảnh báo sớm nếu lệch tokenizer
    ckpt_vocab = cfg.get("model", {}).get("vocab_size") or cfg.get("vocab_size")
    if ckpt_vocab and int(ckpt_vocab) != tokenizer.vocab_size:
        raise ValueError(
            f"Lệch vocab_size tại {ckpt_path}: checkpoint yêu cầu {ckpt_vocab}, "
            f"nhưng tokenizer ({Path(tok_path).name}) có {tokenizer.vocab_size}."
        )

    model = build_model(cfg, vocab_size=tokenizer.vocab_size, pad_id=tokenizer.PAD_ID).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return {
        "model": model,
        "tokenizer": tokenizer,
        "cfg": cfg,
        "epoch": ckpt.get("epoch", "?"),
        "val_bleu": ckpt.get("best_bleu") or ckpt.get("val_bleu"),
    }


@torch.inference_mode()
def translate_sentence(
    bundle: dict,
    text: str,
    decode_method: str = "beam",
    beam_size: int = 3,
    length_penalty: float = 0.6,
    device: torch.device = torch.device("cpu"),
) -> str:
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return ""

    tokenizer = bundle["tokenizer"]
    model = bundle["model"]
    cfg = bundle["cfg"]

    src_ids = tokenizer.encode(cleaned)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_lens = torch.tensor([len(src_ids)], dtype=torch.long, device=device)
    max_len = int(cfg.get("decoding", {}).get("max_decode_len", 100))

    if decode_method == "greedy":
        _, pred_texts, _ = greedy_decode_batch(
            model, src, src_lens, tokenizer, max_len=max_len, return_attention=False
        )
    else:
        _, pred_texts, _ = beam_search_batch(
            model, src, src_lens, tokenizer,
            beam_size=beam_size, max_len=max_len,
            length_penalty=length_penalty, return_attention=False
        )
    return pred_texts[0]


def select_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_targets(checkpoint: Optional[str], subset: str, seed: int) -> List[Tuple[str, str]]:
    if checkpoint:
        return [("Custom Model", checkpoint)]
    return [
        (
            label,
            str(ROOT_DIR / f"outputs/checkpoints/{prefix}_data{subset}_seed{seed}_best.pt"),
        )
        for label, prefix in MODEL_SPECS
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo dịch trực tiếp En -> De so sánh các kiến trúc NMT.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Đường dẫn 1 checkpoint cụ thể.")
    parser.add_argument("--subset", type=str, default="100pct", help="Tỉ lệ dữ liệu của bộ 3 model mặc định (vd: 10pct, 25pct, 100pct).")
    parser.add_argument("--seed", type=int, default=42, help="Seed của checkpoint mặc định.")
    parser.add_argument("--decode", type=str, choices=["beam", "greedy"], default="beam", help="Chiến lược giải mã.")
    parser.add_argument("--beam_size", type=int, default=3, help="Kích thước beam khi dùng --decode beam.")
    parser.add_argument("--length_penalty", type=float, default=0.6, help="Hệ số phạt độ dài cho Beam Search.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Thiết bị chạy inference.")
    parser.add_argument("--text", type=str, default=None, help="Dịch ngay 1 câu rồi thoát.")
    parser.add_argument("--input_file", type=str, default=None, help="File .txt chứa danh sách câu tiếng Anh (mỗi dòng 1 câu).")
    parser.add_argument("--output_file", type=str, default=None, help="Xuất kết quả dịch hàng loạt ra file.")
    args = parser.parse_args()

    device = select_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(4)

    targets = build_targets(args.checkpoint, args.subset, args.seed)
    loaded = []
    for label, path in targets:
        if Path(path).exists():
            bundle = load_bundle(path, device)
            bleu_info = f" | val_BLEU={bundle['val_bleu']:.2f}" if isinstance(bundle["val_bleu"], (int, float)) else ""
            print(f"[Load] {label:20s} <- {Path(path).name} (epoch={bundle['epoch']}{bleu_info})")
            loaded.append((label, bundle))
        else:
            print(f"[Skip] Không tìm thấy: {path}")

    if not loaded:
        print("[Error] Không nạp được checkpoint nào. Kiểm tra lại thư mục outputs/checkpoints/.")
        sys.exit(1)

    def run_once(sentence: str, out_lines: Optional[List[str]] = None) -> None:
        header = "\n" + "=" * 76 + f"\nEN (Input): {sentence}\n" + "-" * 76
        print(header)
        if out_lines is not None:
            out_lines.append(header)

        for label, bundle in loaded:
            t0 = time.perf_counter()
            de_text = translate_sentence(
                bundle, sentence,
                decode_method=args.decode,
                beam_size=args.beam_size,
                length_penalty=args.length_penalty,
                device=device,
            )
            ms = (time.perf_counter() - t0) * 1000
            line = f"{label:20s} ({ms:6.1f} ms): {de_text}"
            print(line)
            if out_lines is not None:
                out_lines.append(line)

        footer = "=" * 76
        print(footer)
        if out_lines is not None:
            out_lines.append(footer)

    # Chế độ 1: Dịch 1 câu trực tiếp
    if args.text:
        run_once(args.text)
        return

    # Chế độ 2: Dịch hàng loạt từ file .txt
    if args.input_file:
        in_path = Path(args.input_file)
        if not in_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file đầu vào: {in_path}")
        sentences = [s.strip() for s in in_path.read_text(encoding="utf-8").splitlines() if s.strip()]
        out_lines: List[str] = []
        for s in sentences:
            run_once(s, out_lines)
        if args.output_file:
            Path(args.output_file).write_text("\n".join(out_lines), encoding="utf-8")
            print(f"\n[Done] Đã lưu toàn bộ kết quả vào: {args.output_file}")
        return

    # Chế độ 3: Nhập tương tác trên Terminal
    print(f"\nSẵn sàng demo trên {str(device).upper()} ({args.decode.upper()}, beam={args.beam_size}).")
    print("Gõ câu tiếng Anh và bấm Enter (gõ 'q' để thoát):")
    while True:
        try:
            line = input("\nEN > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line or line.lower() in {"q", "quit", "exit"}:
            break
        run_once(line)


if __name__ == "__main__":
    main()