$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "."
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"

Write-Host "=== [1/3] Ablation Study: Seq2Seq + Attention (Bahdanau vs Luong @ 25%) ==="
$bahCkpt = "outputs/checkpoints/seq2seq_attn_ablation_bahdanau_seed42_best.pt"
$bahSum = "outputs/predictions/seq2seq_attn_ablation_bahdanau_seed42_summary.json"
if (-not (Test-Path $bahCkpt)) {
    python -u scripts/train.py --model configs/models/seq2seq_attn.yaml --exp configs/experiments/ablation/attn_bahdanau.yaml
} else {
    Write-Host "[Skip Train] Da co checkpoint: $bahCkpt"
}
if (-not (Test-Path $bahSum)) {
    python -u scripts/evaluate.py --checkpoint $bahCkpt
}

Write-Host "=== [2/3] Ablation Study: Transformer (1-Head, No-PE, No-Warmup @ 25%) ==="
$tfExps = @(
    @("tf_single_head", "ablation_1head"),
    @("tf_no_pe", "ablation_no_pe"),
    @("tf_no_warmup", "ablation_no_warmup")
)
foreach ($pair in $tfExps) {
    $yamlName = $pair[0]
    $suffix = $pair[1]
    $ckpt = "outputs/checkpoints/transformer_${suffix}_seed42_best.pt"
    $summary = "outputs/predictions/transformer_${suffix}_seed42_summary.json"

    if (-not (Test-Path $ckpt)) {
        python -u scripts/train.py --model configs/models/transformer.yaml --exp "configs/experiments/ablation/$yamlName.yaml"
    } else {
        Write-Host "[Skip Train] Da co checkpoint: $ckpt"
    }
    if (-not (Test-Path $summary)) {
        python -u scripts/evaluate.py --checkpoint $ckpt
    }
}

Write-Host "=== [3/3] Ablation Study: Greedy (k=1) vs Beam Search (k=3) @ 100% ==="
foreach ($model in @("seq2seq_attn", "transformer")) {
    $gSum = "outputs/predictions/${model}_data100pct_seed42_greedy_summary.json"
    if (-not (Test-Path $gSum)) {
        python -u scripts/evaluate.py --checkpoint "outputs/checkpoints/${model}_data100pct_seed42_best.pt" --decode-method greedy
    } else {
        Write-Host "[Skip Greedy] Da co ket qua: $gSum"
    }
}

python -u scripts/plot_results.py