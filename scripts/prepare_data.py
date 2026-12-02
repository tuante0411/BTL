import argparse
from pathlib import Path
from src.data.download import download_iwslt2017
from src.data.preprocess import prepare_splits
from src.data.tokenizer import FromScratchBPETokenizer
from src.utils.config import load_yaml
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải IWSLT 2017, chia tập Q2 và huấn luyện BPE từ đầu.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    set_seed(cfg["seed"])

    dcfg = cfg["data"]
    src_lang, tgt_lang = dcfg["src_lang"], dcfg["tgt_lang"]
    pair = f"{src_lang}-{tgt_lang}"

    download_iwslt2017(dcfg["raw_dir"], src_lang=src_lang, tgt_lang=tgt_lang)

    subsets = (10, 25, 50, 100)
    prepare_splits(
        raw_dir=dcfg["raw_dir"],
        processed_dir=dcfg["processed_dir"],
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        max_train_len=dcfg["max_train_len"],
        max_len_ratio=dcfg["max_len_ratio"],
        subset_pcts=subsets,
        seed=cfg["seed"],
    )

    proc_dir = Path(dcfg["processed_dir"]) / pair
    tok_dir = Path(dcfg["tokenizer_dir"]) / pair
    char_cov = 0.9995 if any(l in ("zh", "ja", "ko") for l in (src_lang, tgt_lang)) else 1.0

    for pct in subsets:
        vocab_size = min(int(dcfg["vocab_size"]), 8000 if pct == 10 else int(dcfg["vocab_size"]))
        prefix = tok_dir / f"bpe_{pct}pct"
        print(f"[Tokenizer] Huấn luyện BPE from scratch cho train_{pct}pct (vocab={vocab_size})...")
        FromScratchBPETokenizer.train(
            input_files=[proc_dir / f"train_{pct}pct.{src_lang}", proc_dir / f"train_{pct}pct.{tgt_lang}"],
            model_prefix=prefix,
            vocab_size=vocab_size,
            character_coverage=char_cov,
        )

    print("[Done] Hoàn tất chuẩn bị dữ liệu và tokenizer from scratch!")


if __name__ == "__main__":
    main()
