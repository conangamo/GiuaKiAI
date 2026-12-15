"""
Sinh toàn bộ hình cho báo cáo chuyên ngành từ results/verified/*.json (số liệu đã kiểm toán).
Chạy sau scripts/audit_report_data.py:
    .\.venv\Scripts\python.exe docs/report_figures/make_figures.py
Đầu ra: docs/report_figures/*.png
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "docs", "report_figures")
os.makedirs(OUT, exist_ok=True)
V = os.path.join(ROOT, "results", "verified")
D = json.load(open(f"{V}/data_stats.json", encoding="utf-8"))
M = json.load(open(f"{V}/model_results.json", encoding="utf-8"))
E = json.load(open(f"{V}/error_analysis.json", encoding="utf-8"))["counts"]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
C = {"pos": "#4C9F70", "neg": "#D1495B", "neu": "#EDAE49", "blue": "#2E6F95", "grey": "#8D99AE", "purple": "#7B5EA7"}


def save(name):
    plt.savefig(f"{OUT}/{name}.png")
    plt.close()
    print("saved", name)


def err_bars(key, metric):
    v = M[key][metric]
    lo, hi = M[key][metric.replace("_f1", "_ci")]
    return v, v - lo, hi - v


def bar_ci(ax, keys, labels, metric, color, offset=0.0, width=0.38):
    xs = np.arange(len(keys)) + offset
    vals, lo, hi = zip(*[err_bars(k, metric) for k in keys])
    ax.bar(xs, vals, width, yerr=[lo, hi], capsize=3, color=color, edgecolor="white")
    for x, v, h in zip(xs, vals, hi):
        ax.text(x, v + h + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    return xs


# ---------- Hình 3.1: tổng quan dữ liệu
fig, axs = plt.subplots(1, 3, figsize=(14, 4))
ax = axs[0]
doms = ["hotel", "laptop", "restaurant"]
w = 0.25
for i, lg in enumerate(["en", "vi", "zh"]):
    tr = [D[lg]["train"]["by_domain"][d] for d in doms]
    ax.bar(np.arange(3) + (i - 1) * w, tr, w, label=lg, color=[C["blue"], C["pos"], C["neu"]][i])
ax.set_xticks(range(3)); ax.set_xticklabels(["Hotel", "Laptop", "Restaurant"])
ax.set_title("(a) Số câu train theo miền"); ax.set_ylabel("Số câu"); ax.set_ylim(0, 1600); ax.legend(ncol=3, loc="upper center")
ax = axs[1]
pols = ["positive", "negative", "neutral"]
tot = [D["multi"]["train"]["polarity_pairs"][p] for p in pols]
ax.bar(["Positive", "Negative", "Neutral"], tot, color=[C["pos"], C["neg"], C["neu"]])
for i, v in enumerate(tot):
    ax.text(i, v + 100, f"{v:,}\n({100*v/sum(tot):.1f}%)", ha="center", fontsize=9)
ax.set_title("(b) Cảm xúc (số cặp, train)"); ax.set_ylabel("Số cặp"); ax.set_ylim(0, max(tot) * 1.2)
ax = axs[2]
x = np.arange(3)
nul = [D[l]["test"]["null_pct_pairs"] for l in ["en", "vi", "zh"]]
ax.bar(x, nul, color=C["purple"])
for i, v in enumerate(nul):
    ax.text(i, v + 0.4, f"{v:.1f}%", ha="center")
ax.set_xticks(x); ax.set_xticklabels(["en", "vi", "zh"]); ax.set_ylim(0, 32)
ax.set_title("(c) Tỉ lệ NULL trong tập test"); ax.set_ylabel("% số cặp")
save("hinh_3_1_tong_quan_du_lieu")

# ---------- Hình 3.2: lệch phân phối train/test (câu không nhãn)
fig, ax = plt.subplots(figsize=(6.5, 4))
splits = ["train", "dev", "test"]
vals = [100 * D["en"][s]["sentences_without_label"] / D["en"][s]["sentences"] for s in splits]
ax.bar(["Train", "Dev", "Test"], vals, color=[C["blue"], C["blue"], C["grey"]])
for i, v in enumerate(vals):
    n = D["en"][splits[i]]["sentences_without_label"]
    ax.text(i, v + 0.2, f"{v:.1f}%\n({n} câu)", ha="center")
ax.set_ylim(0, 14); ax.set_ylabel("% câu không có nhãn khía cạnh")
ax.set_title("Câu không có nhãn trong từng tập (tiếng Anh)")
save("hinh_3_2_cau_khong_nhan")

# ---------- Hình 3.3 & 3.4: sơ đồ kiến trúc / pipeline
def box(ax, xy, wh, text, fc="#E8F1F8", ec="#2E6F95", fs=9, bold=False):
    x, y = xy; w, h = wh
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, lw=1.3, color="#444"))


fig, ax = plt.subplots(figsize=(11, 5.2)); ax.set_xlim(0, 11); ax.set_ylim(0, 5.2); ax.axis("off")
box(ax, (0.2, 2.1), (1.9, 1.0), "Câu đầu vào\n(en / vi / zh)")
box(ax, (2.6, 2.1), (2.0, 1.0), "Tokenizer\nXLM-R", fc="#F3F3F3", ec="#777")
box(ax, (5.0, 1.6), (2.0, 2.0), "Shared Encoder\nxlm-roberta-base\n(dùng chung)", fc="#FDEBD0", ec="#D68910", bold=True)
box(ax, (7.7, 3.8), (3.1, 1.05), "Head 1 – Trích xuất khía cạnh\nBIO: O / B-ASP / I-ASP (từng token)", fc="#E4F3E8", ec="#4C9F70")
box(ax, (7.7, 2.35), (3.1, 1.05), "Head 2 – Phân loại cảm xúc\npos / neg / neu (trên token khía cạnh)", fc="#FBE3E6", ec="#D1495B")
box(ax, (7.7, 0.9), (3.1, 1.05), "Head phụ – NULL (trên [CLS])\nnone / pos / neg / neu", fc="#EFE7F7", ec="#7B5EA7")
arrow(ax, (2.1, 2.6), (2.6, 2.6)); arrow(ax, (4.6, 2.6), (5.0, 2.6))
for yy in (4.3, 2.9, 1.4):
    arrow(ax, (7.0, 2.6), (7.7, yy))
ax.text(5.5, 0.45, "Hàm mất mát:  L = L_BIO + 1.0 × L_sent(có trọng số) + 0.5 × L_NULL(có trọng số)", fontsize=10, style="italic")
ax.set_title("Kiến trúc XLM-RoBERTa 2-Head (Hard Parameter Sharing) + NULL Head", fontsize=11, fontweight="bold")
save("hinh_3_3_kien_truc_xlmr_2head")

fig, ax = plt.subplots(figsize=(11, 3.6)); ax.set_xlim(0, 11); ax.set_ylim(0, 3.6); ax.axis("off")
steps = [("M-ABSA\n(Hotel, Laptop,\nRestaurant × en/vi/zh)", "#F3F3F3", "#777"),
         ("Làm sạch\nbỏ nhãn conflict,\nbỏ dòng hỏng", "#E8F1F8", "#2E6F95"),
         ("Trộn đa miền\ntheo từng tập\n(seed = 42)", "#E8F1F8", "#2E6F95"),
         ("train / dev / test\n+ file miền, ngôn ngữ", "#E4F3E8", "#4C9F70"),
         ("Huấn luyện\nmT5 / Flan-T5 / BART\nXLM-R 2-Head", "#FDEBD0", "#D68910"),
         ("Đánh giá\nExact-match F1\n+ Web UI", "#EFE7F7", "#7B5EA7")]
for i, (t, fc, ec) in enumerate(steps):
    box(ax, (0.1 + i * 1.8, 1.1), (1.55, 1.4), t, fc=fc, ec=ec, fs=8.5)
    if i:
        arrow(ax, (0.1 + i * 1.8 - 0.25, 1.8), (0.1 + i * 1.8, 1.8))
ax.set_title("Quy trình xử lý dữ liệu, huấn luyện và đánh giá", fontsize=11, fontweight="bold")
save("hinh_3_4_pipeline")

fig, ax = plt.subplots(figsize=(10.5, 3.6)); ax.set_xlim(0, 10.5); ax.set_ylim(0, 3.6); ax.axis("off")
box(ax, (0.1, 1.2), (2.4, 1.2), "Đầu vào\n\"Food was great but\nservice was slow .\"")
box(ax, (3.1, 1.2), (2.4, 1.2), "Encoder–Decoder\n(mT5 / Flan-T5 / BART)\nsinh văn bản", fc="#FDEBD0", ec="#D68910", bold=True)
box(ax, (6.1, 1.2), (4.3, 1.2), "Đầu ra dạng chuỗi\n(Food, positive); (service, negative)", fc="#E4F3E8", ec="#4C9F70")
arrow(ax, (2.5, 1.8), (3.1, 1.8)); arrow(ax, (5.5, 1.8), (6.1, 1.8))
ax.text(5.2, 0.5, "Loss: Cross-Entropy, token cảm xúc (positive/negative/neutral) nhân trọng số lớp", ha="center", style="italic")
ax.set_title("Hướng 1 – Generative Seq2Seq (text-to-text)", fontsize=11, fontweight="bold")
save("hinh_3_5_seq2seq")

# ---------- Hình 4.1: ablation mất cân bằng (mT5-small)
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
keys = ["mt5_ce3", "mt5_ce8", "mt5_wl3", "mt5_wl8"]
labs = ["CE\n3 epoch", "CE\n8 epoch", "Weighted\n3 epoch", "Weighted\n8 epoch"]
ax = axs[0]
a = bar_ci(ax, keys, labs, "micro_f1", C["blue"], -0.2, 0.38)
b = bar_ci(ax, keys, labs, "macro_f1", C["neu"], 0.2, 0.38)
ax.set_xticks(range(4)); ax.set_xticklabels(labs); ax.set_ylim(0, 95); ax.set_ylabel("F1 (%)")
ax.legend(["Micro-F1", "Macro-F1"], loc="upper left", ncol=2)
ax.set_title("(a) Micro/Macro-F1 (có khoảng tin cậy 95%)")
ax = axs[1]
nv = [M[k]["neutral_f1"] for k in keys]
ax.bar(range(4), nv, color=C["neu"])
for i, v in enumerate(nv):
    ax.text(i, v + 0.6, f"{v:.1f}", ha="center", fontweight="bold")
ax.set_xticks(range(4)); ax.set_xticklabels(labs); ax.set_ylim(0, 40); ax.set_ylabel("F1 lớp Neutral (%)")
ax.set_title("(b) F1 của lớp Neutral")
fig.suptitle("Ablation xử lý mất cân bằng nhãn (mT5-small, tiếng Anh, tập test)", fontweight="bold")
save("hinh_4_1_ablation_mat_can_bang")

# ---------- Hình 4.2: so sánh kiến trúc trên tiếng Anh
fig, ax = plt.subplots(figsize=(11, 4.4))
keys = ["mt5_ce8", "mt5_wl8", "flan_wl8", "bart_wl8", "xlmr_en"]
labs = ["mT5-small\n(CE)", "mT5-small\n(Weighted)", "Flan-T5-small\n(Weighted)", "BART-base\n(Weighted)", "XLM-R 2-Head\n(train en+vi+zh)"]
bar_ci(ax, keys, labs, "micro_f1", C["blue"], -0.2, 0.38)
bar_ci(ax, keys, labs, "macro_f1", C["neu"], 0.2, 0.38)
ax.set_xticks(range(5)); ax.set_xticklabels(labs); ax.set_ylim(0, 95); ax.set_ylabel("F1 (%)")
ax.legend(["Micro-F1", "Macro-F1"], loc="upper left", ncol=2)
ax.set_title("So sánh các mô hình trên tập test tiếng Anh (thanh sai số = khoảng tin cậy 95%)", fontweight="bold")
save("hinh_4_2_so_sanh_tieng_anh")

# ---------- Hình 4.3: đa ngôn ngữ mT5 vs XLM-R
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
langs = ["en", "vi", "zh"]
for ax, metric, ttl in zip(axs, ["micro_f1", "macro_f1"], ["Micro-F1", "Macro-F1"]):
    bar_ci(ax, [f"mt5multi_{l}" for l in langs], langs, metric, C["grey"], -0.2, 0.38)
    bar_ci(ax, [f"xlmr_{l}" for l in langs], langs, metric, C["blue"], 0.2, 0.38)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Tiếng Anh", "Tiếng Việt", "Tiếng Trung"])
    ax.set_ylim(0, 95); ax.set_ylabel("F1 (%)"); ax.set_title(ttl)
    ax.legend(["mT5-small (Multi)", "XLM-R 2-Head (Multi)"], loc="upper center", ncol=2, fontsize=8)
fig.suptitle("Mô hình huấn luyện chung en+vi+zh, đánh giá riêng từng ngôn ngữ", fontweight="bold")
save("hinh_4_3_da_ngon_ngu")

# ---------- Hình 4.4: chuyển giao xuyên ngôn ngữ (tiếng Việt)
fig, ax = plt.subplots(figsize=(10.5, 4.2))
keys = ["bart_en_zs_vi", "mt5_en_zs_vi", "mt5_vi_mono", "mt5multi_vi", "xlmr_vi"]
labs = ["BART\nzero-shot\n(train en)", "mT5\nzero-shot\n(train en)", "mT5\nđơn ngữ\n(train vi)", "mT5\nđa ngôn ngữ\n(en+vi+zh)", "XLM-R 2-Head\nđa ngôn ngữ\n(en+vi+zh)"]
bar_ci(ax, keys, labs, "micro_f1", C["blue"], 0, 0.55)
ax.set_xticks(range(5)); ax.set_xticklabels(labs); ax.set_ylim(0, 80); ax.set_ylabel("Micro-F1 (%)")
ax.set_title("Tập test tiếng Việt: zero-shot, đơn ngữ và đa ngôn ngữ", fontweight="bold")
save("hinh_4_4_chuyen_giao_tieng_viet")

# ---------- Hình 4.5: phân loại lỗi
cats = [("correct", "Dự đoán đúng", "#4C9F70"), ("wrong_polarity", "Đúng khía cạnh, sai cảm xúc", C["neu"]),
        ("boundary_error", "Sai ranh giới cụm từ", "#E08E45"), ("missed_aspect", "Bỏ sót khía cạnh", C["neg"]),
        ("missed_NULL", "Bỏ sót NULL", C["purple"])]
sys_ = [("mt5_wl8", "mT5 (en)"), ("bart_wl8", "BART (en)"), ("xlmr_en", "XLM-R (en)"), ("xlmr_vi", "XLM-R (vi)"), ("xlmr_zh", "XLM-R (zh)")]
fig, ax = plt.subplots(figsize=(10.5, 4.2))
left = np.zeros(len(sys_))
for key, lab, col in cats:
    vals = np.array([100 * E[s][key] / E[s]["gold_total"] if key != "wrong_polarity" else
                     100 * (E[s]["wrong_polarity"] + E[s].get("wrong_polarity_neutral_gold", 0)) / E[s]["gold_total"]
                     for s, _ in sys_])
    ax.barh([n for _, n in sys_], vals, left=left, color=col, label=lab)
    for i, (v, l0) in enumerate(zip(vals, left)):
        if v > 4:
            ax.text(l0 + v / 2, i, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    left += vals
ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("% số cặp gold")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8)
ax.set_title("Số phận của các cặp (khía cạnh, cảm xúc) gold trong tập test", fontweight="bold")
save("hinh_4_5_phan_loai_loi")

# ---------- Hình 4.6: theo miền & hiện/ẩn
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4))
ax = axs[0]
w = 0.25
for i, (l, col) in enumerate(zip(langs, [C["blue"], C["pos"], C["neu"]])):
    vals = [M[f"xlmr_{l}"]["per_domain"][d]["micro_f1"] for d in doms]
    ax.bar(np.arange(3) + (i - 1) * w, vals, w, label=l, color=col)
    for j, v in enumerate(vals):
        ax.text(j + (i - 1) * w, v + 0.6, f"{v:.1f}", ha="center", fontsize=7)
ax.set_xticks(range(3)); ax.set_xticklabels(["Hotel", "Laptop", "Restaurant"]); ax.set_ylim(50, 80)
ax.set_ylabel("Micro-F1 (%)"); ax.legend(); ax.set_title("(a) XLM-R 2-Head theo miền")
ax = axs[1]
for i, (key, lab, col) in enumerate([("mt5multi_vi", "mT5 (vi)", C["grey"]), ("xlmr_vi", "XLM-R (vi)", C["blue"])]):
    vals = [M[key]["explicit_f1"], M[key]["null_f1"]]
    ax.bar(np.arange(2) + (i - 0.5) * 0.35, vals, 0.35, label=lab, color=col)
    for j, v in enumerate(vals):
        ax.text(j + (i - 0.5) * 0.35, v + 0.6, f"{v:.1f}", ha="center", fontsize=8)
ax.set_xticks(range(2)); ax.set_xticklabels(["Khía cạnh hiện", "Khía cạnh ẩn (NULL)"])
ax.set_ylim(40, 80); ax.set_ylabel("F1 (%)"); ax.legend(); ax.set_title("(b) Hiện và ẩn – tập test tiếng Việt")
save("hinh_4_6_theo_mien_va_null")

# ---------- Hình 4.7: ma trận nhầm lẫn cảm xúc
fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, key, ttl in zip(axs, ["xlmr_en", "xlmr_vi"], ["XLM-R – tiếng Anh", "XLM-R – tiếng Việt"]):
    cm = M[key]["confusion"]; names = ["positive", "negative", "neutral"]
    arr = np.array([[cm[g][p] for p in names] for g in names], dtype=float)
    pct = arr / arr.sum(1, keepdims=True) * 100
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{int(arr[i, j])}\n({pct[i, j]:.0f}%)", ha="center", va="center",
                    color="white" if pct[i, j] > 55 else "black", fontsize=9)
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(["Pos", "Neg", "Neu"]); ax.set_yticklabels(["Pos", "Neg", "Neu"])
    ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế"); ax.set_title(ttl)
fig.suptitle("Ma trận nhầm lẫn cảm xúc (chỉ các khía cạnh đã tìm đúng)", fontweight="bold")
save("hinh_4_7_ma_tran_nham_lan")


