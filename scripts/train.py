import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from src.data.dataset import TokenBucketBatchSampler, TranslationDataset, make_collate_fn
from src.data.tokenizer import FromScratchBPETokenizer
from src.models.base_model import build_model
from src.training.trainer import Trainer
from src.utils.config import load_config
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình NMT từ đầu trên IWSLT 2017.")
    parser.add_argument("--base", type=str, default="configs/base.yaml")
    parser.add_argument("--model", type=str, required=True, help="Đường dẫn file YAML mô hình")
    parser.add_argument("--exp", type=str, default=None, help="Đường dẫn file YAML thí nghiệm ghi đè")
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè nhanh số epoch (nếu cần)")
    args = parser.parse_args()

    cfg = load_config(model_cfg_path=args.model, exp_cfg_path=args.exp, base_cfg_path=args.base)
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs

    set_seed(cfg["seed"])
    device = torch.device("cuda" if (cfg["device"] == "cuda" and torch.cuda.is_available()) else "cpu")

    dcfg = cfg["data"]
    src_lang, tgt_lang = dcfg["src_lang"], dcfg["tgt_lang"]
    pair = f"{src_lang}-{tgt_lang}"
    pct = int(dcfg["subset_pct"])

    proc_dir = Path(dcfg["processed_dir"]) / pair
    tok_path = Path(dcfg["tokenizer_dir"]) / pair / f"bpe_{pct}pct.model"
    if not tok_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy tokenizer tại {tok_path}. Hãy chạy `scripts/prepare_data.py` trước!"
        )

    tokenizer = FromScratchBPETokenizer(tok_path)
    max_seq = int(dcfg.get("max_tokens_seq", 200))

    train_ds = TranslationDataset(
        proc_dir / f"train_{pct}pct.{src_lang}",
        proc_dir / f"train_{pct}pct.{tgt_lang}",
        tokenizer=tokenizer,
        max_tokens_seq=max_seq,
    )
    val_ds = TranslationDataset(
        proc_dir / f"validation.{src_lang}",
        proc_dir / f"validation.{tgt_lang}",
        tokenizer=tokenizer,
        max_tokens_seq=max_seq,
    )

    collate = make_collate_fn(tokenizer.PAD_ID)
    train_sampler = TokenBucketBatchSampler(
        train_ds.lengths,
        max_tokens=int(dcfg["max_tokens_per_batch"]),
        shuffle=True,
        seed=cfg["seed"],
    )
    val_sampler = TokenBucketBatchSampler(
        val_ds.lengths,
        max_tokens=int(dcfg["max_tokens_per_batch"]),
        shuffle=False,
        seed=cfg["seed"],
    )

    nw = int(dcfg.get("num_workers", 0))
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate, num_workers=nw)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, collate_fn=collate, num_workers=nw)

    model = build_model(cfg, vocab_size=tokenizer.vocab_size, pad_id=tokenizer.PAD_ID)
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        tokenizer=tokenizer,
        cfg=cfg,
        device=device,
    )
    trainer.fit()


if __name__ == "__main__":
    main()
