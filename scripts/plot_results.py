import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_q1_length_buckets(pred_dir: Path, fig_dir: Path, seed: int = 42) -> None:
    models = {
        "Vanilla Seq2Seq": f"vanilla_seq2seq_data100pct_seed{seed}_buckets.csv",
        "Seq2Seq + Attention": f"seq2seq_attn_data100pct_seed{seed}_buckets.csv",
        "Transformer (From Scratch)": f"transformer_data100pct_seed{seed}_buckets.csv",
    }
    plt.figure(figsize=(8.5, 5.2))
    plotted = False
    for label, fname in models.items():
        p = pred_dir / fname
        if p.exists():
            df = pd.read_csv(p)
            plt.plot(df["bucket"], df["bleu"], marker="o", linewidth=2.2, label=label)
            plotted = True

    if not plotted:
        print("[Plot Q1] Chưa có file *_buckets.csv để vẽ.")
        return

    plt.xlabel("Độ dài câu nguồn (số từ)")
    plt.ylabel("sacreBLEU")
    plt.title("Q1: Tác động của độ dài câu nguồn đến chất lượng dịch (IWSLT 2017)")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_dir / "q1_bleu_by_length.png", dpi=220)
    plt.savefig(fig_dir / "q1_bleu_by_length.pdf")
    plt.close()
    print(f"[Plot Q1] Đã lưu biểu đồ tại {fig_dir / 'q1_bleu_by_length.png'}")


def plot_q2_data_scaling(pred_dir: Path, fig_dir: Path, seed: int = 42) -> None:
    all_pcts = [10, 25, 50, 100]
    series = {
        "Seq2Seq + Attention": "seq2seq_attn",
        "Transformer (From Scratch)": "transformer",
    }
    plt.figure(figsize=(8.5, 5.2))
    used_pcts = set()
    for label, prefix in series.items():
        xs, ys = [], []
        for pct in all_pcts:
            p = pred_dir / f"{prefix}_data{pct}pct_seed{seed}_summary.json"
            if p.exists():
                data = json.loads(p.read_text(encoding="utf-8"))
                xs.append(pct)
                ys.append(data["test_bleu"])
                used_pcts.add(pct)
        if xs:
            plt.plot(xs, ys, marker="s", linewidth=2.2, label=label)

    if not used_pcts:
        print("[Plot Q2] Chưa có file *_summary.json cho các mức dữ liệu 10%-100%.")
        return

    ticks = sorted(used_pcts)
    plt.xticks(ticks, [f"{p}%" for p in ticks])
    plt.xlabel("Tỷ lệ dữ liệu huấn luyện IWSLT 2017")
    plt.ylabel("Test sacreBLEU")
    plt.title("Q2: Đường cong hiệu năng theo quy mô dữ liệu (Transformer vs. LSTM+Attention)")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_dir / "q2_data_scaling.png", dpi=220)
    plt.savefig(fig_dir / "q2_data_scaling.pdf")
    plt.close()
    print(f"[Plot Q2] Đã lưu biểu đồ tại {fig_dir / 'q2_data_scaling.png'}")


def export_ablation_summary_table(pred_dir: Path, fig_dir: Path, seed: int = 42) -> None:
    entries = [
        ("Seq2Seq+Attn (Luong @ 25%)", f"seq2seq_attn_data25pct_seed{seed}_summary.json"),
        ("Seq2Seq+Attn (Bahdanau @ 25%)", f"seq2seq_attn_ablation_bahdanau_seed{seed}_summary.json"),
        ("Seq2Seq+Attn (Unidir @ 25%)", f"seq2seq_attn_ablation_unidir_seed{seed}_summary.json"),
        ("Transformer (Full @ 25%)", f"transformer_data25pct_seed{seed}_summary.json"),
        ("Transformer (1-Head @ 25%)", f"transformer_ablation_1head_seed{seed}_summary.json"),
        ("Transformer (No PE @ 25%)", f"transformer_ablation_no_pe_seed{seed}_summary.json"),
        ("Transformer (No Reg @ 25%)", f"transformer_ablation_no_reg_seed{seed}_summary.json"),
        ("Transformer (No Warmup @ 25%)", f"transformer_ablation_no_warmup_seed{seed}_summary.json"),
        ("Seq2Seq+Attn (Beam @ 100%)", f"seq2seq_attn_data100pct_seed{seed}_summary.json"),
        ("Seq2Seq+Attn (Greedy @ 100%)", f"seq2seq_attn_data100pct_seed{seed}_greedy_summary.json"),
        ("Transformer (Beam @ 100%)", f"transformer_data100pct_seed{seed}_summary.json"),
        ("Transformer (Greedy @ 100%)", f"transformer_data100pct_seed{seed}_greedy_summary.json"),
    ]
    rows = []
    for label, fname in entries:
        p = pred_dir / fname
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            rows.append({
                "variant": label,
                "params": d["params"],
                "test_bleu": d["test_bleu"],
                "test_chrf": d["test_chrf"],
                "sent_per_sec": d["sentences_per_sec"],
            })
    if rows:
        fig_dir.mkdir(parents=True, exist_ok=True)
        out_csv = fig_dir / "ablation_summary.csv"
        pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"[Ablation] Đã tổng hợp {len(rows)} kết quả vào {out_csv}")


def main() -> None:
    pred_dir = Path("outputs/predictions")
    fig_dir = Path("outputs/figures")
    plot_q1_length_buckets(pred_dir, fig_dir)
    plot_q2_data_scaling(pred_dir, fig_dir)
    export_ablation_summary_table(pred_dir, fig_dir)


if __name__ == "__main__":
    main()