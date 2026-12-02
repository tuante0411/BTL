from pathlib import Path
from typing import List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_attention_heatmap(
    attn_matrix: np.ndarray,   # [T, S]
    src_tokens: List[str],
    tgt_tokens: List[str],
    save_path: str | Path,
    title: str = "Attention Alignment Heatmap",
) -> None:
    """Vẽ và lưu Attention Heatmap (PNG & PDF) để chứng minh căn chỉnh câu dài ở Q1."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Làm đẹp ký tự đặc biệt của SentencePiece (▁ -> khoảng trắng)
    src_labels = [t.replace("▁", "_") for t in src_tokens[: attn_matrix.shape[1]]]
    tgt_labels = [t.replace("▁", "_") for t in tgt_tokens[: attn_matrix.shape[0]]]
    mat = attn_matrix[: len(tgt_labels), : len(src_labels)]

    fig_w = max(8.0, min(20.0, len(src_labels) * 0.42))
    fig_h = max(6.0, min(16.0, len(tgt_labels) * 0.38))

    plt.figure(figsize=(fig_w, fig_h))
    sns.heatmap(
        mat,
        xticklabels=src_labels,
        yticklabels=tgt_labels,
        cmap="viridis",
        cbar=True,
        square=False,
    )
    plt.xlabel("Source Tokens (BPE)")
    plt.ylabel("Predicted Target Tokens (BPE)")
    plt.title(title)
    plt.xticks(rotation=55, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path.with_suffix(".png"), dpi=220)
    plt.savefig(save_path.with_suffix(".pdf"))
    plt.close()
