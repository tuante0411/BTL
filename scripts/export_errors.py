import argparse
from src.evaluation.error_analysis import export_comparative_error_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Xuất CSV so sánh 3 mô hình trên các mẫu dịch lỗi.")
    parser.add_argument("--vanilla", type=str, required=True, help="File JSONL kết quả test của Vanilla Seq2Seq")
    parser.add_argument("--attn", type=str, required=True, help="File JSONL kết quả test của Seq2Seq+Attention")
    parser.add_argument("--transformer", type=str, required=True, help="File JSONL kết quả test của Transformer")
    parser.add_argument("--out", type=str, default="outputs/error_cases/error_samples_to_annotate.csv")
    parser.add_argument("--num-samples", type=int, default=60)
    args = parser.parse_args()

    export_comparative_error_csv(
        pred_files={
            "vanilla": args.vanilla,
            "seq2seq_attn": args.attn,
            "transformer": args.transformer,
        },
        out_csv=args.out,
        num_samples=args.num_samples,
    )


if __name__ == "__main__":
    main()
