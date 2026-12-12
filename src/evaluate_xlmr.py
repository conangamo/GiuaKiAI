"""
Đánh giá checkpoint XLM-R 2-Head trên toàn bộ dev/test và lưu kết quả JSON + TSV
cùng định dạng với evaluate_model.py để so sánh trực tiếp trên Web UI & biểu đồ.
"""
import os
import sys
import argparse

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_xlmr import XLMRABSADataset  # noqa: E402
from model_xlmr import XLMRMultiTaskABSA  # noqa: E402
from train_xlmr import evaluate_xlmr  # noqa: E402
from metrics import compute_metrics, format_report  # noqa: E402
from evaluate_model import save_outputs  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Đánh giá XLM-R 2-Head trên dev/test")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--data_dir", type=str, default="data/multi_domain")
    p.add_argument("--split", type=str, default="test", choices=["dev", "test"])
    p.add_argument("--lang", type=str, default="en")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument("--results_dir", type=str, default="results")
    p.add_argument("--num_examples_to_show", type=int, default=5)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"XLM-R Model: {args.model_path} | Data: {args.data_dir} ({args.split}) | Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    model = XLMRMultiTaskABSA.load_checkpoint(args.model_path, device=device)
    ds = XLMRABSADataset(tokenizer, args.data_dir, split=args.split, lang=args.lang, max_len=args.max_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    res = evaluate_xlmr(model, loader, device, desc=f"Evaluating XLM-R {args.split}")
    domains = res["domains"] if ds.domains else None
    report = compute_metrics(res["preds"], res["golds"], task="uabsa", domains=domains)
    print(format_report(report, title=f"KẾT QUẢ {args.split.upper()} - {args.run_name}"))

    meta = {"model_path": args.model_path, "model_type": "xlmr_2head", "data_dir": args.data_dir, "split": args.split}
    jp, tp = save_outputs(report, res, args.results_dir, args.run_name, args.split, meta)
    print(f"\nĐã lưu: {jp}\n        {tp}")

    for i in range(min(args.num_examples_to_show, len(res["preds"]))):
        print(f"[{i+1}] ({res['domains'][i]}) {res['sentences'][i]}\n    Gold: {res['golds'][i]}\n    Pred: {res['preds'][i]}")


if __name__ == "__main__":
    main()
