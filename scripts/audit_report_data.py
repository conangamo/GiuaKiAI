"""
Kiểm toán & tính lại toàn bộ số liệu dùng cho báo cáo chuyên ngành (chỉ đọc data/ và results/).
Đầu ra: results/verified/*.json  (mọi số trong báo cáo lấy từ đây).

Chạy: .\.venv\Scripts\python.exe scripts/audit_report_data.py
"""
import os, sys, csv, json, ast, glob
from collections import Counter, defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, "src")
from metrics import parse_uabsa_string, compute_metrics  # noqa: E402

csv.field_size_limit(10 ** 8)
OUT = "results/verified"
os.makedirs(OUT, exist_ok=True)
POLS = ["positive", "negative", "neutral"]
rng = np.random.default_rng(42)


def read(path):
    out = []
    for l in open(path, encoding="utf-8"):
        l = l.rstrip("\n")
        if l.strip():
            s, lab = l.split("####", 1)
            out.append((s.strip(), ast.literal_eval(lab)))
    return out


def dump(name, obj):
    with open(f"{OUT}/{name}.json", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------- A. Thống kê dữ liệu
DATASETS = {"en": "data/multi_domain", "vi": "data/multi_domain_vi", "zh": "data/multi_domain_zh",
            "multi": "data/multilingual_en_vi_zh"}
data_stats = {}
for key, d in DATASETS.items():
    data_stats[key] = {}
    for sp in ["train", "dev", "test"]:
        ex = read(f"{d}/{sp}.txt")
        doms = [x.strip() for x in open(f"{d}/{sp}_domains.txt", encoding="utf-8") if x.strip()]
        langs = [x.strip() for x in open(f"{d}/{sp}_langs.txt", encoding="utf-8")] if os.path.exists(f"{d}/{sp}_langs.txt") else None
        assert len(doms) == len(ex)
        pol_t = Counter(t[2] for _, l in ex for t in l)
        pairs = [{(t[0].lower(), t[2]) for t in l} for _, l in ex]
        pol_p = Counter(p for s in pairs for _, p in s)
        n_tri = sum(len(l) for _, l in ex)
        n_null = sum(t[0] == "NULL" for _, l in ex for t in l)
        n_null_pairs = sum(1 for s in pairs for a, _ in s if a == "null")
        n_pairs = sum(len(s) for s in pairs)
        data_stats[key][sp] = {
            "sentences": len(ex), "triplets": n_tri, "pairs": n_pairs,
            "polarity_triplets": dict(pol_t), "polarity_pairs": dict(pol_p),
            "null_triplets": n_null, "null_pct_triplets": round(100 * n_null / n_tri, 2),
            "null_pairs": n_null_pairs, "null_pct_pairs": round(100 * n_null_pairs / n_pairs, 2),
            "sentences_without_label": sum(1 for _, l in ex if not l),
            "avg_chars": round(float(np.mean([len(s) for s, _ in ex])), 1),
            "unique_aspects": len({a for s in pairs for a, _ in s if a != "null"}),
            "by_domain": dict(Counter(doms)),
            "by_lang": dict(Counter(langs)) if langs else None,
            "polarity_by_domain": {dm: dict(Counter(t[2] for (_, l), dd in zip(ex, doms) if dd == dm for t in l))
                                   for dm in sorted(set(doms))},
        }
    tr = {s for s, _ in read(f"{d}/train.txt")}
    for sp in ["dev", "test"]:
        data_stats[key][sp]["exact_duplicate_with_train"] = sum(s in tr for s, _ in read(f"{d}/{sp}.txt"))

# dòng hỏng trong dữ liệu gốc
raw_bad = {}
for lang in ["en", "vi", "zh"]:
    tot = bad = 0
    for dom in ["hotel", "laptop", "restaurant"]:
        for sp in ["train", "dev", "test"]:
            for x in open(f"M-ABSA/data/{dom}/{lang}/{sp}.txt", encoding="utf-8"):
                if not x.strip():
                    continue
                tot += 1
                try:
                    ast.literal_eval(x.rstrip("\n").split("####", 1)[1])
                except Exception:
                    bad += 1
    raw_bad[lang] = {"raw_lines": tot, "malformed_dropped": bad}
data_stats["raw_malformed"] = raw_bad
dump("data_stats", data_stats)

# ---------------------------------------------------------------- B. Tỉ lệ căn chỉnh span XLM-R
align = {}
try:
    from transformers import AutoTokenizer
    sys.path.insert(0, "src")
    from dataset_xlmr import find_aspect_char_spans
    tok = AutoTokenizer.from_pretrained("checkpoints/xlmr_multi_e8_s42/best_model")
    for key in ["en", "vi", "zh"]:
        for sp in ["train", "test"]:
            ex = read(f"{DATASETS[key]}/{sp}.txt")
            n_exp = n_found = n_tok = 0
            for s, labs in ex:
                pairs = {(str(t[0]).strip().lower(), t[2].lower()) for t in labs if str(t[0]).strip().upper() != "NULL"}
                n_exp += len(pairs)
                spans, _ = find_aspect_char_spans(s, labs)
                n_found += len(spans)
                enc = tok(s, max_length=128, truncation=True, return_offsets_mapping=True)
                offs = enc["offset_mapping"]
                for cs, ce, _ in spans:
                    if any(te > ts and not (te <= cs or ts >= ce) for ts, te in offs):
                        n_tok += 1
            align[f"{key}/{sp}"] = {"explicit_pairs": n_exp, "found_in_sentence": n_found,
                                    "aligned_to_tokens": n_tok,
                                    "rate_pct": round(100 * n_tok / n_exp, 2) if n_exp else None}
except Exception as e:  # pragma: no cover
    align["error"] = repr(e)
dump("span_alignment", align)

# ---------------------------------------------------------------- C. Bootstrap CI cho mô hình
SYSTEMS = {  # tên hiển thị -> (file, nhãn nhóm)
    "mt5_ce3": "legacy_baseline_test",
    "mt5_ce8": "baseline_e8_s42_test",
    "mt5_wl3": "weighted_loss_s42_test",
    "mt5_wl8": "wl_p03_e8_s42_test",
    "flan_wl8": "flan_t5_small_wl_e8_s42_test",
    "bart_wl8": "bart_base_wl_e8_s42_test",
    "xlmr_en": "xlmr_multi_on_en_test",
    "xlmr_vi": "xlmr_multi_on_vi_test",
    "xlmr_zh": "xlmr_multi_on_zh_test",
    "mt5multi_en": "mt5_multi_on_en_test",
    "mt5multi_vi": "mt5_multi_on_vi_test",
    "mt5multi_zh": "mt5_multi_on_zh_test",
    "mt5_vi_mono": "mt5_vi_wl_e8_s42_on_vi_test",
    "mt5_en_zs_vi": "mt5_en_zeroshot_on_vi_test",
    "mt5_en_zs_zh": "mt5_en_zeroshot_on_zh_test",
    "bart_en_zs_vi": "bart_base_zeroshot_on_vi_test",
}


def load_tsv(name):
    rows = list(csv.DictReader(open(f"results/{name}_predictions.tsv", encoding="utf-8"),
                               delimiter="\t", quoting=csv.QUOTE_NONE))
    return rows


def per_sentence_counts(rows):
    """Mỗi câu -> mảng [tp,npred,ngold] cho (all, pos, neg, neu)."""
    arr = np.zeros((len(rows), 4, 3), dtype=np.int64)
    for i, r in enumerate(rows):
        P, G = parse_uabsa_string(r["prediction"]), parse_uabsa_string(r["gold"])
        for k, c in enumerate([None] + POLS):
            p = {x for x in P if c is None or x[1] == c}
            g = {x for x in G if c is None or x[1] == c}
            arr[i, k] = (len(p & g), len(p), len(g))
    return arr


def f1_from(sum_counts):
    tp, npd, ng = sum_counts
    p = tp / npd if npd else 0.0
    r = tp / ng if ng else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def micro_macro(arr_sum):
    micro = f1_from(arr_sum[0])
    macro = np.mean([f1_from(arr_sum[k]) for k in (1, 2, 3)])
    return 100 * micro, 100 * macro, 100 * f1_from(arr_sum[3])


B = 2000
cache, results = {}, {}
for key, name in SYSTEMS.items():
    rows = load_tsv(name)
    arr = per_sentence_counts(rows)
    cache[key] = (rows, arr)
    n = len(rows)
    base = micro_macro(arr.sum(0))
    idx = rng.integers(0, n, size=(B, n))
    boots = np.array([micro_macro(arr[ix].sum(0)) for ix in idx])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    results[key] = {"file": name, "n_sentences": n,
                    "micro_f1": round(base[0], 2), "micro_ci": [round(lo[0], 2), round(hi[0], 2)],
                    "macro_f1": round(base[1], 2), "macro_ci": [round(lo[1], 2), round(hi[1], 2)],
                    "neutral_f1": round(base[2], 2), "neutral_ci": [round(lo[2], 2), round(hi[2], 2)]}
    rep = compute_metrics([r["prediction"] for r in rows], [r["gold"] for r in rows], domains=[r["domain"] for r in rows])
    results[key].update({
        "precision": rep["precision"], "recall": rep["recall"],
        "pos_f1": rep["per_class"]["positive"]["f1"], "neg_f1": rep["per_class"]["negative"]["f1"],
        "aspect_f1": rep["aspect_only"]["f1"], "polarity_acc": rep["polarity_acc_on_matched_aspects"],
        "explicit_f1": rep["explicit_only"]["f1"], "null_f1": rep["null_only"]["f1"],
        "null_gold": rep["null_only"]["n_gold"],
        "per_domain": {d: {"micro_f1": v["f1"], "macro_f1": v["macro_f1"], "neutral_f1": v["per_class"]["neutral"]["f1"],
                           "n": v["n_sentences"]} for d, v in rep["per_domain"].items()},
        "confusion": rep["polarity_confusion(gold->pred)"],
    })
dump("model_results", results)

# so sánh ghép cặp (paired bootstrap): xác suất mô hình A không hơn B
PAIRS = [("xlmr_en", "bart_wl8"), ("bart_wl8", "flan_wl8"), ("flan_wl8", "mt5_wl8"), ("mt5_wl8", "mt5_ce8"),
         ("xlmr_en", "mt5multi_en"), ("xlmr_vi", "mt5multi_vi"), ("xlmr_zh", "mt5multi_zh"),
         ("mt5multi_en", "mt5_wl8"), ("mt5multi_vi", "mt5_vi_mono")]
paired = {}
for a, b in PAIRS:
    ra, aa = cache[a]
    rb, ab = cache[b]
    if [r["sentence"] for r in ra] != [r["sentence"] for r in rb]:
        paired[f"{a}-{b}"] = "câu không trùng thứ tự — bỏ qua"
        continue
    n = len(ra)
    idx = rng.integers(0, n, size=(B, n))
    d_micro, d_macro = [], []
    for ix in idx:
        ma, mb = micro_macro(aa[ix].sum(0)), micro_macro(ab[ix].sum(0))
        d_micro.append(ma[0] - mb[0])
        d_macro.append(ma[1] - mb[1])
    d_micro, d_macro = np.array(d_micro), np.array(d_macro)
    paired[f"{a} - {b}"] = {
        "diff_micro": round(results[a]["micro_f1"] - results[b]["micro_f1"], 2),
        "diff_micro_ci": [round(float(np.percentile(d_micro, 2.5)), 2), round(float(np.percentile(d_micro, 97.5)), 2)],
        "diff_macro": round(results[a]["macro_f1"] - results[b]["macro_f1"], 2),
        "diff_macro_ci": [round(float(np.percentile(d_macro, 2.5)), 2), round(float(np.percentile(d_macro, 97.5)), 2)],
        "significant_micro": bool(np.percentile(d_micro, 2.5) > 0 or np.percentile(d_micro, 97.5) < 0),
        "significant_macro": bool(np.percentile(d_macro, 2.5) > 0 or np.percentile(d_macro, 97.5) < 0),
    }
dump("paired_comparison", paired)

# ---------------------------------------------------------------- D. Phân loại lỗi
def overlap(a, b):
    return a != b and (a in b or b in a)


err = {}
examples = {}
for key in ["mt5_wl8", "bart_wl8", "xlmr_en", "xlmr_vi", "xlmr_zh", "mt5multi_vi"]:
    rows, _ = cache[key]
    c = Counter()
    ex = defaultdict(list)
    for r in rows:
        P, G = parse_uabsa_string(r["prediction"]), parse_uabsa_string(r["gold"])
        gold_by, pred_by = defaultdict(set), defaultdict(set)
        for a, p in G: gold_by[a].add(p)
        for a, p in P: pred_by[a].add(p)
        for a, p in G:
            c["gold_total"] += 1
            if (a, p) in P:
                c["correct"] += 1
            elif a in pred_by:
                c["wrong_polarity" + ("_neutral_gold" if p == "neutral" else "")] += 1
                if len(ex["wrong_polarity"]) < 4: ex["wrong_polarity"].append((r["sentence"], r["gold"], r["prediction"]))
            elif a == "null":
                c["missed_NULL"] += 1
            elif any(overlap(a, pa) for pa in pred_by if pa != "null"):
                c["boundary_error"] += 1
                if len(ex["boundary_error"]) < 4: ex["boundary_error"].append((r["sentence"], r["gold"], r["prediction"]))
            else:
                c["missed_aspect"] += 1
                if len(ex["missed_aspect"]) < 4: ex["missed_aspect"].append((r["sentence"], r["gold"], r["prediction"]))
        for a, p in P:
            c["pred_total"] += 1
            if a not in gold_by:
                if a == "null":
                    c["spurious_NULL"] += 1
                elif any(overlap(a, ga) for ga in gold_by if ga != "null"):
                    c["boundary_error_pred"] += 1
                else:
                    c["spurious_aspect"] += 1
                    if len(ex["spurious_aspect"]) < 4: ex["spurious_aspect"].append((r["sentence"], r["gold"], r["prediction"]))
    err[key] = dict(c)
    examples[key] = dict(ex)
dump("error_analysis", {"counts": err, "examples": examples})

# ---------------------------------------------------------------- tóm tắt in ra
print(json.dumps(data_stats["raw_malformed"], ensure_ascii=False))
for k, v in align.items():
    print("align", k, v)
for k, v in results.items():
    print(f"{k:14s} micro {v['micro_f1']:6.2f} {v['micro_ci']}  macro {v['macro_f1']:6.2f} {v['macro_ci']}  neu {v['neutral_f1']:6.2f}")
for k, v in paired.items():
    print(k, v)
for k, v in err.items():
    print(k, v)
print("Đã ghi vào", OUT)
