# Neural Machine Translation From Scratch trên Benchmark IWSLT 2017

Dự án bài tập lớn triển khai hoàn toàn từ đầu (**from scratch**, không sử dụng bất kỳ trọng số, word embedding hay tokenizer pre-trained nào) 3 kiến trúc dịch máy nơ-ron bằng PyTorch thuần trên cặp ngôn ngữ Anh - Đức (`en-de`):

1. **Baseline 1 (`VanillaSeq2Seq`):** Bi-LSTM Encoder + LSTM Decoder (không Attention, `2,505,344` tham số).
2. **Baseline 2 (`Seq2SeqAttention`):** Bi-LSTM Encoder + LSTM Decoder + Luong/Bahdanau Attention (vector hóa `torch.bmm`, `2,701,952` tham số).
3. **Target (`TransformerNMT`):** Transformer Encoder-Decoder tự cài đặt từ đầu (Vaswani et al., 2017, `2,412,544` tham số).

## Cấu trúc mã nguồn

```text
nmt-iwslt2017-from-scratch/
├── configs/                          # Cấu hình thực nghiệm (YAML)
│   ├── base.yaml                     # Tham số chung (CPU, BPE 8k, batch=3072, epochs=5, beam=3)
│   ├── models/                       # Kiến trúc 3 mô hình (vanilla_seq2seq, seq2seq_attn, transformer)
│   └── experiments/                  # Cấu hình Q1, Q2 scaling (10%, 25%, 50%, 100%) và Ablation Study
├── src/                              # Mã nguồn lõi PyTorch thuần (from scratch)
│   ├── data/                         # Tải dữ liệu IWSLT 2017, huấn luyện BPE và DataLoader dynamic batching
│   ├── models/                       # Cài đặt VanillaSeq2Seq, Seq2SeqAttention (Luong/Bahdanau), TransformerNMT
│   ├── training/                     # Vòng lặp huấn luyện, Label Smoothing, Warmup Scheduler, Early Stopping
│   ├── inference/                    # Giải mã Greedy (greedy.py) và Beam Search (beam_search.py)
│   ├── evaluation/                   # Tính sacreBLEU/chrF++, chia nhóm độ dài Q1, trích xuất Attention Heatmap
│   └── utils/                        # Tiện ích cố định seed, đọc config, ghi log CSV (logger.py)
├── scripts/                          # Script chạy pipeline và tự động hóa thực nghiệm
│   ├── prepare_data.py               # Tải dữ liệu, chia tập con Q2 và huấn luyện tokenizer BPE 8k
│   ├── train.py                      # Huấn luyện mô hình từ đầu theo cấu hình YAML
│   ├── evaluate.py                   # Đánh giá tập Test, xuất kết quả Q1 buckets và Attention Heatmap
│   ├── export_errors.py              # Trích xuất 60 mẫu dịch lỗi (gồm >=20 câu dài) ra CSV
│   ├── plot_results.py               # Vẽ biểu đồ Q1, Q2 và tổng hợp bảng ablation_summary.csv
│   ├── translate.py                  # Demo
│   ├── run_q1_q2.ps1                 # Script PowerShell chạy trọn bộ Q1 & Q2 (hỗ trợ skip checkpoint)
│   └── run_ablation.ps1              # Script PowerShell chạy trọn bộ chuỗi Ablation Study
├── tests/                            # Kiểm thử tự động với pytest (11/11 passed)
│   ├── test_no_leakage.py            # Kiểm tra tính lồng nhau của tập con Q2 và chống rò rỉ dữ liệu
│   └── test_shapes.py                # Kiểm tra tensor shapes, Causal Mask và cân bằng ngân sách tham số
├── notebooks/                        # 4 Notebook phân tích trực quan đã chạy sẵn kết quả
│   ├── 01_eda_iwslt2017.ipynb        # Khám phá dữ liệu và phân bố độ dài câu
│   ├── 02_plot_q1_length.ipynb       # Phân tích suy giảm BLEU theo độ dài câu (Q1)
│   ├── 03_plot_q2_scaling.ipynb      # Phân tích đường cong Data Scaling & Overfitting (Q2)
│   └── 04_error_analysis_stats.ipynb # Thống kê Ablation Study và phân bố 6 loại lỗi
├── outputs/                          # Kết quả thực nghiệm
│   ├── checkpoints/                  # Trọng số tốt nhất (*_best.pt, bỏ qua khi đẩy Git)
│   ├── logs/                         # Lịch sử huấn luyện theo từng epoch (*.csv)
│   ├── predictions/                  # Bản dịch Test (*_test.jsonl), *_summary.json và *_buckets.csv
│   ├── error_cases/                  # 60 mẫu dịch lỗi đã gán nhãn (error_samples_to_annotate_done.csv)
│   └── figures/                      # Biểu đồ Q1, Q2, Overfitting, phân bố lỗi, Heatmaps, ablation_summary.csv
├── requirements.txt                  # Danh sách thư viện Python cần thiết
└── README.md                         # Tài liệu hướng dẫn và mô tả dự án
```

## Cài đặt nhanh (Windows PowerShell)

```powershell
cd nmt-iwslt2017-from-scratch
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

*(Dự án đã được cấu hình tối ưu chạy trực tiếp trên CPU với `device: "cpu"`, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4` và bộ từ vựng BPE `8,000` từ trong `configs/base.yaml`.)*

## Quy trình chạy đầy đủ (4 Bước)

### Bước 1: Tải IWSLT 2017, tạo tập con Q2 và huấn luyện BPE 8k từ đầu

```powershell
$env:PYTHONPATH="."; python -u scripts/prepare_data.py --config configs/base.yaml
```

### Bước 2: Chạy kiểm thử toàn vẹn kiến trúc, Causal Mask và không rò rỉ dữ liệu (`11/11 passed`)

```powershell
$env:PYTHONPATH="."; pytest tests/ -v
```

### Bước 3: Chạy toàn bộ thực nghiệm Q1 (Độ dài câu) và Q2 (Quy mô dữ liệu 10%, 25%, 100%)

```powershell
.\scripts\run_q1_q2.ps1
# Trên Linux / macOS / Google Colab:
# bash scripts/run_q1_q2.sh
```

### Bước 4: Chạy toàn bộ chuỗi Ablation Study (Bahdanau, 1-Head, No-PE, No-Warmup, Greedy vs. Beam)

```powershell
.\scripts\run_ablation.ps1
# Trên Linux / macOS / Google Colab:
# bash scripts/run_ablation.sh
```

## Đọc kết quả & Phân tích lỗi

* Biểu đồ Q1, Q2, Overfitting, phân bố lỗi, Attention Heatmap và bảng tổng hợp `ablation_summary.csv`: `outputs/figures/`
* Log huấn luyện từng epoch (Train/Val Loss, Val BLEU, tốc độ `tok/s`): `outputs/logs/`
* Bảng tổng hợp BLEU/chrF++ và tốc độ suy luận: `outputs/predictions/*_summary.json` và `*_buckets.csv`
* File CSV 60 mẫu lỗi (có ít nhất 20 câu dài) đã hoàn tất gán nhãn 6 loại lỗi: `outputs/error_cases/error_samples_to_annotate_done.csv`
* 4 Notebook phân tích trực quan đã thực thi sẵn kết quả: `notebooks/01_eda_iwslt2017.ipynb` đến `notebooks/04_error_analysis_stats.ipynb`