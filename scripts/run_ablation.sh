#!/usr/bin/env bash
set -e
export PYTHONPATH=.

echo "=== Ablation Study: Seq2Seq + Attention ==="
python scripts/train.py --model configs/models/seq2seq_attn.yaml --exp configs/experiments/ablation/attn_bahdanau.yaml
python scripts/evaluate.py --checkpoint outputs/checkpoints/seq2seq_attn_ablation_bahdanau_seed42_best.pt

python scripts/train.py --model configs/models/seq2seq_attn.yaml --exp configs/experiments/ablation/enc_unidirectional.yaml
python scripts/evaluate.py --checkpoint outputs/checkpoints/seq2seq_attn_ablation_unidir_seed42_best.pt

echo "=== Ablation Study: Transformer ==="
for EXP in tf_single_head tf_no_pe tf_no_reg tf_no_warmup; do
  python scripts/train.py --model configs/models/transformer.yaml --exp configs/experiments/ablation/${EXP}.yaml
done
python scripts/evaluate.py --checkpoint outputs/checkpoints/transformer_ablation_1head_seed42_best.pt
python scripts/evaluate.py --checkpoint outputs/checkpoints/transformer_ablation_no_pe_seed42_best.pt
python scripts/evaluate.py --checkpoint outputs/checkpoints/transformer_ablation_no_reg_seed42_best.pt
python scripts/evaluate.py --checkpoint outputs/checkpoints/transformer_ablation_no_warmup_seed42_best.pt

echo "=== Ablation Study: Greedy vs Beam Decoding ==="
python scripts/evaluate.py --checkpoint outputs/checkpoints/seq2seq_attn_data100pct_seed42_best.pt --decode-method greedy
python scripts/evaluate.py --checkpoint outputs/checkpoints/transformer_data100pct_seed42_best.pt --decode-method greedy
