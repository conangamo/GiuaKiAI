"""
Xây dựng tập dữ liệu đa miền (Hotel + Laptop + Restaurant) cho 1 ngôn ngữ hoặc trộn nhiều ngôn ngữ.

Ví dụ:
  # 1 ngôn ngữ (mặc định: en -> data/multi_domain)
  python src/build_multi_domain.py --langs en --output_dir data/multi_domain

  # Tiếng Việt & Tiếng Trung
  python src/build_multi_domain.py --langs vi --output_dir data/multi_domain_vi
  python src/build_multi_domain.py --langs zh --output_dir data/multi_domain_zh

  # Trộn đa ngôn ngữ (en + vi + zh -> data/multilingual_en_vi_zh)
  python src/build_multi_domain.py --langs en vi zh --output_dir data/multilingual_en_vi_zh
"""
import os
import ast
import json
import random
import argparse
from collections import Counter


def parse_mabsa_file(file_path, drop_conflict=True):
    examples = []
    if not os.path.exists(file_path):
        print(f"Warning: File not found: {file_path}")
        return examples

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("####", 1)
            if len(parts) != 2:
                continue
            sentence, raw_labels = parts[0].strip(), parts[1].strip()
            try:
                triplets = ast.literal_eval(raw_labels)
            except (ValueError, SyntaxError):
                print(f"Warning: bỏ qua dòng lỗi định dạng trong {file_path}")
                continue

            if drop_conflict:
                kept = [t for t in triplets if len(t) < 3 or str(t[2]).strip().lower() != "conflict"]
                if len(kept) != len(triplets):
                    triplets = kept
                    line = f"{sentence}####{repr(triplets)}"

            examples.append({
                "line": line,
                "sentence": sentence,
                "triplets": triplets,
            })
    return examples


def analyze_split(examples):
    total_sentences = len(examples)
    total_triplets = sum(len(ex["triplets"]) for ex in examples)
    polarity_counts = Counter()
    aspect_terms = set()

    for ex in examples:
        for tri in ex["triplets"]:
            if len(tri) >= 3:
                aspect_terms.add(str(tri[0]).strip().lower())
                polarity_counts[str(tri[2]).strip().lower()] += 1

    return {
        "num_sentences": total_sentences,
        "num_triplets": total_triplets,
        "num_unique_aspects": len(aspect_terms),
        "polarity_distribution": dict(polarity_counts),
    }


def merge_domains(domains=("hotel", "laptop", "restaurant"), langs=("en",),
                  base_data_dir="M-ABSA/data", output_dir="data/multi_domain", seed=42):
    random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    print(f"=== Creating Multi-Domain / Multilingual ABSA Dataset ===")
    print(f"Domains : {list(domains)} | Languages: {list(langs)}")
    print(f"Output  : {output_dir}\n")

    overall_stats = {}

    for split in ("train", "dev", "test"):
        combined_examples = []
        per_group_stats = {}

        for lang in langs:
            for domain in domains:
                file_path = os.path.join(base_data_dir, domain, lang, f"{split}.txt")
                if not os.path.exists(file_path):
                    file_path = os.path.join("..", base_data_dir, domain, lang, f"{split}.txt")

                examples = parse_mabsa_file(file_path, drop_conflict=True)
                for ex in examples:
                    ex["domain"] = domain
                    ex["lang"] = lang
                stats = analyze_split(examples)
                key = f"{lang}/{domain}" if len(langs) > 1 else domain
                per_group_stats[key] = stats
                combined_examples.extend(examples)
                print(f"[{split.upper()}] {lang}/{domain}: {len(examples)} sentences, {stats['num_triplets']} triplets")

        random.shuffle(combined_examples)

        out_file = os.path.join(output_dir, f"{split}.txt")
        with open(out_file, "w", encoding="utf-8") as f:
            for ex in combined_examples:
                f.write(ex["line"] + "\n")

        with open(os.path.join(output_dir, f"{split}_domains.txt"), "w", encoding="utf-8") as f:
            for ex in combined_examples:
                f.write(ex["domain"] + "\n")

        with open(os.path.join(output_dir, f"{split}_langs.txt"), "w", encoding="utf-8") as f:
            for ex in combined_examples:
                f.write(ex["lang"] + "\n")

        combined_stats = analyze_split(combined_examples)
        overall_stats[split] = {
            "per_group": per_group_stats,
            "combined": combined_stats,
        }
        print(f"--> Saved {split.upper()}: {len(combined_examples)} sentences -> {out_file}\n")

    stats_file = os.path.join(output_dir, "dataset_statistics.json")
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(overall_stats, f, indent=2, ensure_ascii=False)

    print("=" * 68)
    print(f"SUMMARY -> {output_dir}")
    print(f"{'Split':<8} | {'Sentences':<10} | {'Triplets':<10} | {'Polarity (Pos / Neg / Neu)'}")
    print("-" * 68)
    for split in ("train", "dev", "test"):
        s = overall_stats[split]["combined"]
        pd = s["polarity_distribution"]
        print(f"{split.upper():<8} | {s['num_sentences']:<10} | {s['num_triplets']:<10} | "
              f"{pd.get('positive', 0)} / {pd.get('negative', 0)} / {pd.get('neutral', 0)}")
    print("=" * 68)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="+", default=["hotel", "laptop", "restaurant"])
    ap.add_argument("--langs", nargs="+", default=["en"])
    ap.add_argument("--base_data_dir", default="M-ABSA/data")
    ap.add_argument("--output_dir", default="data/multi_domain")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    merge_domains(args.domains, args.langs, args.base_data_dir, args.output_dir, args.seed)


if __name__ == "__main__":
    main()
