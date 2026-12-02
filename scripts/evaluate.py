import argparse
import json
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import TokenBucketBatchSampler, TranslationDataset, make_collate_fn
from src.data.tokenizer import FromScratchBPETokenizer
from src.evaluation.attention_viz import plot_attention_heatmap
from src.evaluation.length_buckets import evaluate_by_length_buckets, save_bucket_results
from src.evaluation.metrics import compute_corpus_metrics
from src.inference.beam_search import beam_search_batch
from src.inference.greedy import greedy_decode_batch
from src.models.base_model import build_model
from src.training.checkpoint import load_checkpoint
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá tập Test, Q1 length buckets và vẽ Attention Heatmap.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--decode-method", type=str, default=None, choices=["beam", "greedy"])
    parser.add_argument("--beam-size", type=int, default=None)
    parser.add_argument("--buckets", action="store_true", help="Tính BLEU/chrF++ theo 5 nhóm độ dài (Q1)")
    parser.add_argument("--heatmaps", action="store_true", help="Xuất Attention Heatmap cho câu dài (Q1)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(args.checkpoint, device=device)
    cfg = ckpt["config"]
    set_seed(cfg["seed"])

    tokenizer = FromScratchBPETokenizer(ckpt["tokenizer_path"])
    model = build_model(cfg, vocab_size=tokenizer.vocab_size, pad_id=tokenizer.PAD_ID).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dcfg = cfg["data"]
    src_lang, tgt_lang = dcfg["src_lang"], dcfg["tgt_lang"]
    proc_dir = Path(dcfg["processed_dir"]) / f"{src_lang}-{tgt_lang}"

    test_ds = TranslationDataset(
        proc_dir / f"test.{src_lang}",
        proc_dir / f"test.{tgt_lang}",
        tokenizer=tokenizer,
        max_tokens_seq=int(dcfg.get("max_tokens_seq", 200)),
    )
    sampler = TokenBucketBatchSampler(test_ds.lengths, max_tokens=2048, shuffle=False, seed=cfg["seed"])
    test_loader = DataLoader(test_ds, batch_sampler=sampler, collate_fn=make_collate_fn(tokenizer.PAD_ID))

    method = args.decode_method or cfg["decoding"]["method"]
    beam_size = args.beam_size or int(cfg["decoding"]["beam_size"])
    length_penalty = float(cfg["decoding"]["length_penalty"])
    max_len = int(cfg["decoding"]["max_decode_len"])

    run_tag = cfg["run_id"] if method == "beam" else f"{cfg['run_id']}_greedy"
    need_attn = args.heatmaps and (cfg["model"]["type"] != "vanilla_seq2seq")

    records = []
    heatmap_candidates = []
    total_gen_tokens = 0
    t0 = time.perf_counter()

    for batch in tqdm(test_loader, desc=f"Evaluating {run_tag} ({method})"):
        src = batch["src"].to(device)
        src_lens = batch["src_lens"].to(device)

        if method == "greedy":
            pred_ids_list, pred_texts, attn_list = greedy_decode_batch(
                model, src, src_lens, tokenizer, max_len=max_len, return_attention=need_attn
            )
        else:
            pred_ids_list, pred_texts, attn_list = beam_search_batch(
                model, src, src_lens, tokenizer,
                beam_size=beam_size, max_len=max_len,
                length_penalty=length_penalty, return_attention=need_attn
            )

        for i in range(len(pred_texts)):
            total_gen_tokens += len(pred_ids_list[i])
            rec = {
                "id": batch["indices"][i],
                "source": batch["src_raw"][i],
                "reference": batch["tgt_raw"][i],
                "prediction": pred_texts[i],
            }
            records.append(rec)

            if need_attn and attn_list is not None:
                min_w = int(cfg["evaluation"].get("min_heatmap_src_words", 20))
                if len(rec["source"].split()) >= min_w and len(heatmap_candidates) < int(cfg["evaluation"].get("num_heatmap_samples", 3)):
                    s_len = int(src_lens[i].item())
                    src_toks = tokenizer.ids_to_pieces(src[i, :s_len].cpu().tolist())
                    tgt_toks = tokenizer.ids_to_pieces(pred_ids_list[i])
                    heatmap_candidates.append((rec["id"], attn_list[i].numpy(), src_toks, tgt_toks))

    elapsed = time.perf_counter() - t0
    records.sort(key=lambda r: r["id"])

    sources = [r["source"] for r in records]
    hyps = [r["prediction"] for r in records]
    refs = [r["reference"] for r in records]
    overall = compute_corpus_metrics(hyps, refs)

    summary = {
        "run_id": run_tag,
        "model_type": cfg["model"]["type"],
        "subset_pct": int(dcfg["subset_pct"]),
        "decode_method": method,
        "beam_size": beam_size if method == "beam" else 1,
        "params": model.count_parameters(),
        "test_bleu": overall["bleu"],
        "test_chrf": overall["chrf"],
        "inference_sec": round(elapsed, 2),
        "sentences_per_sec": round(len(records) / max(1e-6, elapsed), 2),
        "tokens_per_sec": round(total_gen_tokens / max(1e-6, elapsed), 1),
    }

    pred_dir = Path(cfg["outputs"]["prediction_dir"])
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_jsonl = pred_dir / f"{run_tag}_test.jsonl"
    with open(pred_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary_json = pred_dir / f"{run_tag}_summary.json"
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== KẾT QUẢ TẬP TEST ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    if args.buckets:
        buckets = [tuple(b) for b in cfg["evaluation"]["length_buckets"]]
        bucket_rows = evaluate_by_length_buckets(sources, hyps, refs, buckets=buckets)
        save_bucket_results(
            bucket_rows,
            out_csv=pred_dir / f"{run_tag}_buckets.csv",
            out_json=pred_dir / f"{run_tag}_buckets.json",
        )
        print("\n=== Q1: BLEU THEO NHÓM ĐỘ DÀI CÂU ===")
        for r in bucket_rows:
            print(f"  [{r['bucket']:>5} từ] (n={r['count']:4d}) -> BLEU={r['bleu']:5.2f} | chrF++={r['chrf']:5.2f}")

    if args.heatmaps and heatmap_candidates:
        fig_dir = Path(cfg["outputs"]["figure_dir"]) / "heatmaps"
        for sample_id, mat, s_toks, t_toks in heatmap_candidates:
            out_path = fig_dir / f"{run_tag}_sample{sample_id}_heatmap"
            plot_attention_heatmap(
                mat, s_toks, t_toks, save_path=out_path,
                title=f"Attention Alignment ({run_tag}, Test #{sample_id})"
            )
        print(f"\n[Heatmap] Đã xuất {len(heatmap_candidates)} Attention Heatmap vào {fig_dir}")


if __name__ == "__main__":
    main()
