"""
Huấn luyện mô hình XLM-RoBERTa 2-Head Hard Parameter Sharing cho ABSA Đa miền & Đa ngôn ngữ.
Hỗ trợ --fp16 (chạy rất nhanh trên Kaggle P100 / Colab T4 / GTX 1650).

Ví dụ:
  python src/train_xlmr.py --data_dir data/multilingual_en_vi_zh --epochs 8 --batch_size 16 --fp16 --output_dir checkpoints/xlmr_multi_e8_s42
"""
import os
import sys
import math
import json
import time
import random
import argparse
from collections import Counter

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_xlmr import XLMRABSADataset, decode_xlmr_prediction  # noqa: E402
from model_xlmr import XLMRMultiTaskABSA  # noqa: E402
from metrics import compute_metrics, POLARITIES  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune XLM-R 2-Head Hard Parameter Sharing cho ABSA")
    p.add_argument("--model_name_or_path", type=str, default="xlm-roberta-base")
    p.add_argument("--data_dir", type=str, default="data/multilingual_en_vi_zh")
    p.add_argument("--lang", type=str, default="en")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--max_seq_len", type=int, default=128)
    p.add_argument("--lambda_sent", type=float, default=1.0)
    p.add_argument("--lambda_null", type=float, default=0.5)
    p.add_argument("--power", type=float, default=0.3, help="Trọng số cân bằng lớp cảm xúc (0 = tắt)")
    p.add_argument("--select_metric", type=str, default="macro_f1", choices=["f1", "macro_f1"])
    p.add_argument("--early_stopping_patience", type=int, default=3)
    p.add_argument("--fp16", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", type=str, default="checkpoints/xlmr_run")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_sentiment_weights(dataset, power, device):
    cnt = Counter()
    null_cnt = Counter()
    for ex in dataset.examples:
        for lbl in ex["sent_labels"].tolist():
            if lbl >= 0:
                cnt[lbl] += 1
        null_cnt[int(ex["null_label"].item())] += 1

    if power <= 0:
        return None, None, dict(cnt)

    max_s = max(cnt.get(i, 1) for i in range(3))
    s_w = torch.tensor([(max_s / max(1, cnt.get(i, 1))) ** power for i in range(3)],
                       dtype=torch.float32, device=device)

    max_n = max(null_cnt.get(i, 1) for i in range(4))
    n_w = torch.tensor([(max_n / max(1, null_cnt.get(i, 1))) ** power for i in range(4)],
                       dtype=torch.float32, device=device)
    return s_w, n_w, dict(cnt)


@torch.no_grad()
def evaluate_xlmr(model, dataloader, device, desc="Dev eval"):
    model.eval()
    preds, golds, sentences, domains = [], [], [], []
    total_loss, n_batches = 0.0, 0
    for batch in tqdm(dataloader, desc=desc, leave=False):
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        bio_l = batch["bio_labels"].to(device)
        sent_l = batch["sent_labels"].to(device)
        null_l = batch["null_label"].to(device)

        out = model(input_ids=ids, attention_mask=mask,
                    bio_labels=bio_l, sent_labels=sent_l, null_labels=null_l)
        total_loss += out["loss"].item()
        n_batches += 1

        bio_preds = torch.argmax(out["bio_logits"], dim=-1).cpu()
        sent_logits = out["sent_logits"].cpu()
        null_preds = torch.argmax(out["null_logits"], dim=-1).cpu()
        offsets = batch["offsets"]
        mask_cpu = batch["attention_mask"]

        for k in range(len(batch["raw_sentence"])):
            pred_str = decode_xlmr_prediction(
                batch["raw_sentence"][k], offsets[k], mask_cpu[k],
                bio_preds[k], sent_logits[k], null_preds[k]
            )
            preds.append(pred_str)
        golds.extend(batch["raw_target"])
        sentences.extend(batch["raw_sentence"])
        domains.extend(batch["domain"])

    return {
        "val_loss": total_loss / max(1, n_batches),
        "preds": preds, "golds": golds, "sentences": sentences, "domains": domains,
    }


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== XLM-R 2-Head Hard Parameter Sharing | {args.model_name_or_path} | device={device} ===")
    print(f"data={args.data_dir} epochs={args.epochs} batch={args.batch_size}x{args.gradient_accumulation_steps} "
          f"lr={args.lr} power={args.power} fp16={args.fp16}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    train_ds = XLMRABSADataset(tokenizer, args.data_dir, "train", lang=args.lang, max_len=args.max_seq_len)
    dev_ds = XLMRABSADataset(tokenizer, args.data_dir, "dev", lang=args.lang, max_len=args.max_seq_len)
    align_rate = 100.0 * train_ds.n_aligned_spans / max(1, train_ds.n_total_explicit)
    print(f"Train={len(train_ds)} | Dev={len(dev_ds)} | Span alignment rate={align_rate:.2f}%")

    sent_w, null_w, tok_cnt = compute_sentiment_weights(train_ds, args.power, device)
    print(f"Token sentiment counts={tok_cnt} | sent_weights={sent_w.tolist() if sent_w is not None else None}")

    model = XLMRMultiTaskABSA(
        model_name=args.model_name_or_path,
        lambda_sent=args.lambda_sent,
        lambda_null=args.lambda_null,
    ).to(device)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    dev_loader = DataLoader(dev_ds, batch_size=args.eval_batch_size, shuffle=False)

    no_decay = ["bias", "LayerNorm.weight", "layer_norm"]
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = AdamW(params, lr=args.lr)
    total_steps = max(1, math.ceil(len(train_loader) / args.gradient_accumulation_steps) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    use_amp = args.fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best_score, no_improve, t0 = [], -1.0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        run_loss, n_steps = 0.0, 0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for step, batch in enumerate(pbar):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            bio_l = batch["bio_labels"].to(device)
            sent_l = batch["sent_labels"].to(device)
            null_l = batch["null_label"].to(device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(
                    input_ids=ids, attention_mask=mask,
                    bio_labels=bio_l, sent_labels=sent_l, null_labels=null_l,
                    sent_class_weights=sent_w, null_class_weights=null_w,
                )
                loss = out["loss"]
                loss_scaled = loss / args.gradient_accumulation_steps

            if use_amp:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            run_loss += loss.item()
            n_steps += 1

            if (step + 1) % args.gradient_accumulation_steps == 0 or (step + 1) == len(train_loader):
                if use_amp:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if use_amp:
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    stepped = scaler.get_scale() >= old_scale
                else:
                    optimizer.step()
                    stepped = True
                optimizer.zero_grad()
                if stepped:
                    scheduler.step()

            pbar.set_postfix(loss=f"{run_loss / n_steps:.4f}")
            if args.dry_run and step >= 2:
                print(f"[dry-run] train_loss={run_loss / n_steps:.4f} - XLM-R 2-Head pipeline OK")
                return

        train_loss = run_loss / max(1, n_steps)
        res = evaluate_xlmr(model, dev_loader, device)
        rep = compute_metrics(res["preds"], res["golds"], task="uabsa",
                              domains=res["domains"] if dev_ds.domains else None)

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(res["val_loss"], 4),
            "dev_precision": rep["precision"],
            "dev_recall": rep["recall"],
            "dev_f1": rep["f1"],
            "dev_macro_f1": rep["macro_f1"],
            "dev_aspect_f1": rep["aspect_only"]["f1"],
            "dev_polarity_acc": rep["polarity_acc_on_matched_aspects"],
            "dev_f1_per_class": {c: rep["per_class"][c]["f1"] for c in POLARITIES},
            "elapsed_min": round((time.time() - t0) / 60, 1),
        }
        history.append(row)
        print(f"\n--- Epoch {epoch} --- train_loss={train_loss:.4f} val_loss={res['val_loss']:.4f} | "
              f"P={rep['precision']} R={rep['recall']} F1={rep['f1']} macroF1={rep['macro_f1']} "
              f"| F1/lớp={row['dev_f1_per_class']}")

        score = rep["f1"] if args.select_metric == "f1" else rep["macro_f1"]
        if score > best_score:
            best_score = score
            no_improve = 0
            best_dir = os.path.join(args.output_dir, "best_model")
            model.save_checkpoint(best_dir, tokenizer=tokenizer)
            row["is_best"] = True
            print(f"--> lưu best_model ({args.select_metric}={score})")
        else:
            no_improve += 1

        with open(os.path.join(args.output_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

        if args.early_stopping_patience > 0 and no_improve >= args.early_stopping_patience:
            print(f"--> Early stopping sau {no_improve} epoch không cải thiện.")
            break

    print(f"\nHoàn tất. Best dev {args.select_metric} = {best_score} | thời gian = {(time.time() - t0) / 60:.1f} phút")


if __name__ == "__main__":
    main()
