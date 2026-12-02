#!/usr/bin/env bash
set -e
export PYTHONPATH=.

echo "=== [1/3] Huấn luyện & Đánh giá Q1 (100% dữ liệu cho 3 mô hình) ==="
for MODEL in vanilla_seq2seq seq2seq_attn transformer; do
  python scripts/train.py --model configs/models/${MODEL}.yaml --exp configs/experiments/q2_scaling/data_100pct.yaml
  python scripts/evaluate.py --checkpoint outputs/checkpoints/${MODEL}_data100pct_seed42_best.pt --buckets --heatmaps
done

echo "=== [2/3] Huấn luyện & Đánh giá Q2 (Data Scaling 10%, 25%, 50%) ==="
for PCT in 10 25 50; do
  for MODEL in seq2seq_attn transformer; do
    python scripts/train.py --model configs/models/${MODEL}.yaml --exp configs/experiments/q2_scaling/data_${PCT}pct.yaml
    python scripts/evaluate.py --checkpoint outputs/checkpoints/${MODEL}_data${PCT}pct_seed42_best.pt
  done
done

echo "=== [3/3] Xuất CSV Phân tích lỗi & Vẽ biểu đồ Q1, Q2 ==="
python scripts/export_errors.py \
  --vanilla outputs/predictions/vanilla_seq2seq_data100pct_seed42_test.jsonl \
  --attn outputs/predictions/seq2seq_attn_data100pct_seed42_test.jsonl \
  --transformer outputs/predictions/transformer_data100pct_seed42_test.jsonl
python scripts/plot_results.py
