$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "."
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"

Write-Host "=== [1/3] Huan luyen & Danh gia Q1 (100% du lieu cho 3 mo hinh) ==="
foreach ($model in @("vanilla_seq2seq", "seq2seq_attn", "transformer")) {
    $ckpt = "outputs/checkpoints/${model}_data100pct_seed42_best.pt"
    $summary = "outputs/predictions/${model}_data100pct_seed42_summary.json"

    if (-not (Test-Path $ckpt)) {
        python -u scripts/train.py --model "configs/models/$model.yaml" --exp "configs/experiments/q2_scaling/data_100pct.yaml"
    } else {
        Write-Host "[Skip Train] Da co checkpoint: $ckpt"
    }

    if (-not (Test-Path $summary)) {
        if ($model -eq "vanilla_seq2seq") {
            python -u scripts/evaluate.py --checkpoint $ckpt --buckets
        } else {
            python -u scripts/evaluate.py --checkpoint $ckpt --buckets --heatmaps
        }
    } else {
        Write-Host "[Skip Eval] Da co ket qua: $summary"
    }
}

Write-Host "=== [2/3] Huan luyen & Danh gia Q2 (Data Scaling: 10% va 25%) ==="
foreach ($pct in @(10, 25)) {
    foreach ($model in @("seq2seq_attn", "transformer")) {
        $ckpt = "outputs/checkpoints/${model}_data${pct}pct_seed42_best.pt"
        $summary = "outputs/predictions/${model}_data${pct}pct_seed42_summary.json"

        if (-not (Test-Path $ckpt)) {
            python -u scripts/train.py --model "configs/models/$model.yaml" --exp "configs/experiments/q2_scaling/data_${pct}pct.yaml"
        } else {
            Write-Host "[Skip Train] Da co checkpoint: $ckpt"
        }

        if (-not (Test-Path $summary)) {
            python -u scripts/evaluate.py --checkpoint $ckpt
        } else {
            Write-Host "[Skip Eval] Da co ket qua: $summary"
        }
    }
}

Write-Host "=== [3/3] Xuat CSV Phan tich loi & Ve bieu do Q1, Q2 ==="
python -u scripts/export_errors.py `
    --vanilla outputs/predictions/vanilla_seq2seq_data100pct_seed42_test.jsonl `
    --attn outputs/predictions/seq2seq_attn_data100pct_seed42_test.jsonl `
    --transformer outputs/predictions/transformer_data100pct_seed42_test.jsonl
python -u scripts/plot_results.py