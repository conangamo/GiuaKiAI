"""
Sinh toàn bộ 14 hình vẽ & biểu đồ chuẩn 300 DPI cho Báo cáo Chuyên ngành ABSA.
Mọi số liệu biểu đồ đều được đọc trực tiếp từ:
  - results/verified/data_stats.json
  - results/verified/model_results.json
  - results/verified/error_analysis.json
  - checkpoints/baseline_e8_s42/history.json
  - checkpoints/wl_p03_e8_s42/history.json

Đầu ra: docs/report_figures/fig*.png
Chạy: .\.venv\Scripts\python.exe scripts/generate_report_figures.py
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Segoe UI", "Microsoft YaHei", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.edgecolor"] = "#BDBDBD"
plt.rcParams["axes.linewidth"] = 0.8

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "docs", "report_figures")
os.makedirs(OUT_DIR, exist_ok=True)


def load_json(rel_path):
    with open(os.path.join(ROOT, rel_path), "r", encoding="utf-8") as f:
        return json.load(f)


DATA_STATS = load_json("results/verified/data_stats.json")
MODEL_RES = load_json("results/verified/model_results.json")
ERR_RES = load_json("results/verified/error_analysis.json")
HIST_BASE = load_json("checkpoints/baseline_e8_s42/history.json")
HIST_WL = load_json("checkpoints/wl_p03_e8_s42/history.json")


def save_fig(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] {name}")


def add_box(ax, x, y, w, h, title, body, fc="#E3F2FD", ec="#1565C0", tc="#0D47A1",
            title_fs=10.5, body_fs=9.0, lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, facecolor=fc, edgecolor=ec, lw=lw,
                                boxstyle="round,pad=0.015,rounding_size=0.02"))
    ax.text(x + w / 2, y + h * 0.74, title, ha="center", va="center",
            fontsize=title_fs, fontweight="bold", color=tc)
    ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center",
            fontsize=body_fs, color="#263238", linespacing=1.32)


def add_arrow(ax, x1, y1, x2, y2, color="#455A64", lw=2.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, mutation_scale=13))


def annotate_bars(ax, rects, fmt="{:.1f}", color="#212121", fontsize=8.3, dy=3):
    for r in rects:
        h = r.get_height()
        ax.annotate(fmt.format(h),
                    xy=(r.get_x() + r.get_width() / 2, h),
                    xytext=(0, dy), textcoords="offset points",
                    ha="center", va="bottom", fontsize=fontsize, fontweight="bold", color=color)


# ==============================================================================
# HÌNH 1.1: Sentence-Level SA vs UABSA Đa Ngôn Ngữ (EN / VI / ZH)
# ==============================================================================
def fig1_1():
    fig, ax = plt.subplots(figsize=(11.2, 5.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.94, "SO SÁNH PHÂN LOẠI CẢM XÚC CẤP CÂU VÀ BÀI TOÁN UABSA ĐA NGÔN NGỮ",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#1A237E")

    # Input multilingual box
    ax.add_patch(FancyBboxPatch((0.06, 0.68), 0.88, 0.19, facecolor="#F5F7FA", edgecolor="#90A4AE",
                                lw=1.3, boxstyle="round,pad=0.015,rounding_size=0.02"))
    ax.text(0.5, 0.825, "Cùng một đánh giá trên 3 ngôn ngữ (EN / VI / ZH):",
            ha="center", va="center", fontsize=10, fontweight="bold", color="#37474F")
    ax.text(0.5, 0.77,
            "EN: \"The food was amazing, but the service was slow.\"\n"
            "VI: \"Đồ ăn rất ngon, nhưng nhân viên phục vụ quá chậm.\"",
            ha="center", va="center", fontsize=9.4, fontstyle="italic", color="#263238", linespacing=1.35)
    ax.text(0.5, 0.708, "ZH: \"食物非常美味，但是服务太慢了。\"",
            ha="center", va="center", fontsize=9.4, color="#263238", fontfamily="Microsoft YaHei")

    add_arrow(ax, 0.30, 0.67, 0.25, 0.57, "#C62828")
    add_arrow(ax, 0.70, 0.67, 0.75, 0.57, "#2E7D32")

    # Left: Sentence-Level
    add_box(ax, 0.04, 0.18, 0.42, 0.38,
            "Phân loại cảm xúc cấp câu (Sentence-Level)",
            "• Gán duy nhất 1 nhãn cho cả câu:\n  \"Mixed\" hoặc \"Negative\"\n\n"
            "• Mất hoàn toàn thông tin chi tiết:\n  Không biết khách khen món ăn\n  hay chê nhân viên phục vụ",
            fc="#FFEBEE", ec="#E53935", tc="#B71C1C", title_fs=10.5, body_fs=9.3)

    # Right: UABSA
    ax.add_patch(FancyBboxPatch((0.54, 0.18), 0.42, 0.38, facecolor="#E8F5E9", edgecolor="#43A047", lw=1.6,
                                boxstyle="round,pad=0.015,rounding_size=0.02"))
    ax.text(0.75, 0.18 + 0.38 * 0.74, "Phân tích theo khía cạnh (Unified ABSA)", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#1B5E20")
    ax.text(0.75, 0.375,
            "• Thực hiện đồng thời AE + ASC:\n"
            "  [+] EN: (food, positive); (service, negative)\n"
            "  [+] VI: (đồ ăn, positive); (nhân viên phục vụ, negative)",
            ha="center", va="center", fontsize=8.8, color="#263238", linespacing=1.38)
    ax.text(0.75, 0.285, "[+] ZH: (食物, positive); (服务, negative)",
            ha="center", va="center", fontsize=8.8, color="#263238", fontfamily="Microsoft YaHei")
    ax.text(0.75, 0.23, "• Bóc tách chính xác từng thực thể & cực tính",
            ha="center", va="center", fontsize=8.8, color="#1B5E20", fontweight="bold")

    ax.text(0.5, 0.07,
            "UABSA mở rộng đa miền (Hotel, Laptop, Restaurant) và đa ngôn ngữ (EN, VI, ZH) — xử lý cả khía cạnh ẩn (NULL).",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1A237E",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#E8EAF6", edgecolor="#9FA8DA"))

    save_fig(fig, "fig1_1_absa_multilingual_concept.png")


# ==============================================================================
# HÌNH 2.1: Kiến trúc Transformer Encoder-only vs Encoder-Decoder (Seq2Seq)
# ==============================================================================
def fig2_1():
    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.94, "SO SÁNH HAI NHÁNH KIẾN TRÚC TRANSFORMER SỬ DỤNG TRONG ĐỒ ÁN",
            ha="center", va="center", fontsize=12.8, fontweight="bold", color="#1A237E")

    # Left panel: Encoder-only
    ax.add_patch(FancyBboxPatch((0.03, 0.10), 0.44, 0.77, facecolor="#F1F8E9", edgecolor="#66BB6A",
                                lw=1.6, boxstyle="round,pad=0.015,rounding_size=0.02"))
    ax.text(0.25, 0.82, "Nhánh 1: Encoder-Only (XLM-RoBERTa)", ha="center", va="center",
            fontsize=11, fontweight="bold", color="#1B5E20")
    add_box(ax, 0.08, 0.62, 0.34, 0.14, "Input Tokens (SentencePiece)",
            "<s>  Đồ ăn  rất  ngon  ...  </s>", fc="#FFFFFF", ec="#81C784", tc="#2E7D32", title_fs=9.5, body_fs=8.8)
    add_arrow(ax, 0.25, 0.61, 0.25, 0.54, "#2E7D32")
    add_box(ax, 0.08, 0.36, 0.34, 0.17, "Bidirectional Self-Attention (12 lớp)",
            "Mỗi token nhìn thấy ngữ cảnh 2 chiều\n→ Biểu diễn ngữ cảnh giàu thông tin",
            fc="#C8E6C9", ec="#2E7D32", tc="#1B5E20", title_fs=9.5, body_fs=8.6)
    add_arrow(ax, 0.25, 0.35, 0.25, 0.28, "#2E7D32")
    add_box(ax, 0.08, 0.14, 0.34, 0.13, "Các đầu phân loại (Classification Heads)",
            "Gán nhãn song song 1 lượt (O(1) bước)\nKhông bị lỗi định dạng chuỗi",
            fc="#FFFFFF", ec="#43A047", tc="#1B5E20", title_fs=9.3, body_fs=8.4)

    # Right panel: Encoder-Decoder
    ax.add_patch(FancyBboxPatch((0.53, 0.10), 0.44, 0.77, facecolor="#E3F2FD", edgecolor="#42A5F5",
                                lw=1.6, boxstyle="round,pad=0.015,rounding_size=0.02"))
    ax.text(0.75, 0.82, "Nhánh 2: Encoder-Decoder (mT5, Flan-T5, BART)", ha="center", va="center",
            fontsize=11, fontweight="bold", color="#0D47A1")
    add_box(ax, 0.58, 0.62, 0.34, 0.14, "Input Text (Source)",
            "\"Đồ ăn rất ngon, phục vụ chậm.\"", fc="#FFFFFF", ec="#64B5F6", tc="#1565C0", title_fs=9.5, body_fs=8.8)
    add_arrow(ax, 0.75, 0.61, 0.75, 0.54, "#1565C0")
    add_box(ax, 0.58, 0.36, 0.34, 0.17, "Encoder + Cross-Attention + Decoder",
            "Mã hóa câu nguồn → Sinh tự hồi quy\ntừng token đích từ trái sang phải",
            fc="#BBDEFB", ec="#1565C0", tc="#0D47A1", title_fs=9.3, body_fs=8.6)
    add_arrow(ax, 0.75, 0.35, 0.75, 0.28, "#1565C0")
    add_box(ax, 0.58, 0.14, 0.34, 0.13, "Chuỗi đích văn bản (Target Sequence)",
            "(đồ ăn, positive); (phục vụ, negative)\nLinh hoạt nhưng chậm hơn (O(T) bước)",
            fc="#FFFFFF", ec="#1E88E5", tc="#0D47A1", title_fs=9.3, body_fs=8.4)

    save_fig(fig, "fig2_1_encoder_vs_seq2seq.png")


# ==============================================================================
# HÌNH 2.2: Cơ chế Multi-Task: Hard Parameter Sharing vs Unified Generative
# ==============================================================================
def fig2_2():
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.94, "HAI HƯỚNG TIẾP CẬN HỌC ĐA TÁC VỤ (MULTI-TASK LEARNING) CHO UABSA",
            ha="center", va="center", fontsize=12.6, fontweight="bold", color="#1A237E")

    # Top row: Hard Parameter Sharing
    ax.add_patch(FancyBboxPatch((0.02, 0.50), 0.96, 0.38, facecolor="#F1F8E9", edgecolor="#43A047",
                                lw=1.4, boxstyle="round,pad=0.012,rounding_size=0.02"))
    ax.text(0.04, 0.83, "A. Hard Parameter Sharing (XLM-R 2-Head + NULL Head)", ha="left", va="center",
            fontsize=10.5, fontweight="bold", color="#1B5E20")
    add_box(ax, 0.04, 0.55, 0.18, 0.21, "Câu đầu vào", "Chuỗi token\n[CLS] w1 w2 ... wn",
            fc="#FFFFFF", ec="#66BB6A", tc="#1B5E20", title_fs=9.5, body_fs=8.6)
    add_arrow(ax, 0.23, 0.655, 0.28, 0.655, "#2E7D32")
    add_box(ax, 0.29, 0.55, 0.22, 0.21, "Shared Encoder", "XLM-RoBERTa-base\n(dùng chung toàn bộ\ntham số biểu diễn)",
            fc="#C8E6C9", ec="#2E7D32", tc="#1B5E20", title_fs=9.5, body_fs=8.5)
    add_arrow(ax, 0.52, 0.70, 0.58, 0.74, "#2E7D32")
    add_arrow(ax, 0.52, 0.655, 0.58, 0.655, "#2E7D32")
    add_arrow(ax, 0.52, 0.61, 0.58, 0.57, "#2E7D32")
    add_box(ax, 0.59, 0.70, 0.36, 0.085, "Head 1 (AE): BIO Token Classification", "O / B-ASP / I-ASP",
            fc="#FFFFFF", ec="#2E7D32", tc="#1B5E20", title_fs=8.8, body_fs=8.2)
    add_box(ax, 0.59, 0.605, 0.36, 0.085, "Head 2 (ASC): Aspect-Token Sentiment", "positive / negative / neutral (Weighted CE)",
            fc="#FFFFFF", ec="#2E7D32", tc="#1B5E20", title_fs=8.8, body_fs=8.2)
    add_box(ax, 0.59, 0.515, 0.36, 0.08, "Head phụ (NULL): CLS Classification", "none / positive / negative / neutral",
            fc="#FFFDE7", ec="#F9A825", tc="#E65100", title_fs=8.8, body_fs=8.2)

    # Bottom row: Unified Generative
    ax.add_patch(FancyBboxPatch((0.02, 0.07), 0.96, 0.38, facecolor="#E3F2FD", edgecolor="#1E88E5",
                                lw=1.4, boxstyle="round,pad=0.012,rounding_size=0.02"))
    ax.text(0.04, 0.40, "B. Unified Generative Text-to-Text (mT5 / Flan-T5 / BART)", ha="left", va="center",
            fontsize=10.5, fontweight="bold", color="#0D47A1")
    add_box(ax, 0.04, 0.12, 0.18, 0.21, "Câu đầu vào", "Văn bản thô\n\"Đồ ăn ngon,\nphục vụ chậm.\"",
            fc="#FFFFFF", ec="#64B5F6", tc="#0D47A1", title_fs=9.5, body_fs=8.6)
    add_arrow(ax, 0.23, 0.225, 0.28, 0.225, "#1565C0")
    add_box(ax, 0.29, 0.12, 0.24, 0.21, "Seq2Seq Encoder-Decoder", "Một mô hình duy nhất\nTối ưu Cross-Entropy trên\ntừng token đích (Weighted)",
            fc="#BBDEFB", ec="#1565C0", tc="#0D47A1", title_fs=9.3, body_fs=8.4)
    add_arrow(ax, 0.54, 0.225, 0.59, 0.225, "#1565C0")
    add_box(ax, 0.60, 0.12, 0.35, 0.21, "Chuỗi UABSA hợp nhất (AE + ASC)",
            "(đồ ăn, positive); (phục vụ, negative)\n(hoặc (NULL, positive) nếu khía cạnh ẩn)\nKhông tách rời các đầu phân loại riêng",
            fc="#FFFFFF", ec="#1E88E5", tc="#0D47A1", title_fs=9.3, body_fs=8.4)

    save_fig(fig, "fig2_2_mtl_hard_sharing_vs_gen.png")


# ==============================================================================
# HÌNH 3.1: Quy trình Xây dựng & Trộn Tập Dữ Liệu Đa Miền – Đa Ngôn Ngữ (Sửa chuẩn)
# ==============================================================================
def fig3_1():
    en = DATA_STATS["en"]
    vi = DATA_STATS["vi"]
    zh = DATA_STATS["zh"]
    mu = DATA_STATS["multi"]
    rm = DATA_STATS["raw_malformed"]

    en_tot = sum(en[s]["sentences"] for s in ("train", "dev", "test"))
    vi_tot = sum(vi[s]["sentences"] for s in ("train", "dev", "test"))
    zh_tot = sum(zh[s]["sentences"] for s in ("train", "dev", "test"))
    mu_tot = sum(mu[s]["sentences"] for s in ("train", "dev", "test"))
    mu_tri = sum(mu[s]["triplets"] for s in ("train", "dev", "test"))
    mu_pairs = sum(mu[s]["pairs"] for s in ("train", "dev", "test"))

    fig, ax = plt.subplots(figsize=(11.8, 5.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.93, "QUY TRÌNH XÂY DỰNG TẬP DỮ LIỆU ĐA MIỀN & ĐA NGÔN NGỮ (src/build_multi_domain.py)",
            ha="center", va="center", fontsize=12.4, fontweight="bold", color="#1A237E")

    add_box(ax, 0.02, 0.28, 0.21, 0.52,
            "1. Nguồn M-ABSA gốc",
            f"3 Miền: Hotel, Laptop,\nRestaurant × 3 Ngôn ngữ\n\n"
            f"• EN gốc: {rm['en']['raw_lines']:,} dòng\n"
            f"• VI gốc: {rm['vi']['raw_lines']:,} dòng\n"
            f"• ZH gốc: {rm['zh']['raw_lines']:,} dòng\n"
            f"(VI/ZH dịch từ EN)",
            fc="#ECEFF1", ec="#546E7A", tc="#263238", title_fs=10, body_fs=8.7)

    add_arrow(ax, 0.235, 0.54, 0.275, 0.54)

    add_box(ax, 0.28, 0.28, 0.21, 0.52,
            "2. Tiền xử lý & Lọc nhiễu",
            f"• Loại nhãn 'conflict'\n"
            f"• Loại dòng lỗi cú pháp:\n"
            f"  - EN: {rm['en']['malformed_dropped']} dòng\n"
            f"  - VI: {rm['vi']['malformed_dropped']} dòng\n"
            f"  - ZH: {rm['zh']['malformed_dropped']} dòng\n"
            f"• Giữ nguyên split gốc\n  Train / Dev / Test",
            fc="#E3F2FD", ec="#1976D2", tc="#0D47A1", title_fs=10, body_fs=8.7)

    add_arrow(ax, 0.495, 0.54, 0.535, 0.54)

    add_box(ax, 0.54, 0.28, 0.21, 0.52,
            "3. Trộn cân bằng (seed=42)",
            f"• EN sạch: {en_tot:,} câu\n"
            f"• VI sạch: {vi_tot:,} câu\n"
            f"• ZH sạch: {zh_tot:,} câu\n"
            f"• Tỷ lệ 3 miền ≈ 1:1:1\n"
            f"• Tỷ lệ 3 ngôn ngữ ≈ 1:1:1\n"
            f"• Lưu thẻ *_domains.txt\n  và *_langs.txt",
            fc="#FFF3E0", ec="#F57C00", tc="#E65100", title_fs=10, body_fs=8.7)

    add_arrow(ax, 0.755, 0.54, 0.795, 0.54)

    add_box(ax, 0.80, 0.28, 0.18, 0.52,
            "4. Bộ Multilingual",
            f"Tổng: {mu_tot:,} câu\n"
            f"• Train: {mu['train']['sentences']:,}\n"
            f"• Dev  : {mu['dev']['sentences']:,}\n"
            f"• Test : {mu['test']['sentences']:,}\n\n"
            f"• {mu_tri:,} triplets\n"
            f"• {mu_pairs:,} cặp UABSA",
            fc="#E8F5E9", ec="#2E7D32", tc="#1B5E20", title_fs=10, body_fs=8.7)

    ax.text(0.5, 0.12,
            f"Chuẩn hóa UABSA: khử trùng lặp cặp (aspect, polarity) trong cùng câu "
            f"(EN: 9,209 triplets → 7,882 cặp; Multilingual: {mu_tri:,} triplets → {mu_pairs:,} cặp).",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1A237E",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#F5F5F5", edgecolor="#BDBDBD"))

    save_fig(fig, "fig3_1_data_pipeline_multilingual.png")


# ==============================================================================
# HÌNH 3.2: EDA — Phân bố 3 Miền × 3 Ngôn Ngữ & Mất cân bằng Cảm xúc + NULL
# ==============================================================================
def fig3_2():
    mu = DATA_STATS["multi"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=300)

    # Subplot 1: Sentences by Domain across Train / Dev / Test (Multilingual)
    doms = ["hotel", "laptop", "restaurant"]
    d_labels = ["Hotel\n(Khách sạn)", "Laptop\n(Máy tính)", "Restaurant\n(Nhà hàng)"]
    tr = [mu["train"]["by_domain"][d] for d in doms]
    dv = [mu["dev"]["by_domain"][d] for d in doms]
    te = [mu["test"]["by_domain"][d] for d in doms]

    x = np.arange(len(doms))
    w = 0.25
    r1 = ax1.bar(x - w, tr, w, label=f"Train ({mu['train']['sentences']:,})", color="#1976D2", edgecolor="white")
    r2 = ax1.bar(x, dv, w, label=f"Dev ({mu['dev']['sentences']:,})", color="#FB8C00", edgecolor="white")
    r3 = ax1.bar(x + w, te, w, label=f"Test ({mu['test']['sentences']:,})", color="#2E7D32", edgecolor="white")

    annotate_bars(ax1, r1, "{:,.0f}", "#0D47A1", 8.2)
    annotate_bars(ax1, r2, "{:,.0f}", "#E65100", 8.2)
    annotate_bars(ax1, r3, "{:,.0f}", "#1B5E20", 8.2)

    ax1.set_title("Phân bố câu theo 3 Miền (Tập Đa ngôn ngữ 19,158 câu)", fontsize=11, fontweight="bold", color="#1A237E", pad=10)
    ax1.set_ylabel("Số lượng câu", fontsize=10, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(d_labels, fontsize=9.8, fontweight="bold")
    ax1.set_ylim(0, 4450)
    ax1.legend(frameon=True, fontsize=9)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)

    # Subplot 2: Polarity distribution (Unique pairs on Multilingual total)
    pos = sum(mu[s]["polarity_pairs"]["positive"] for s in ("train", "dev", "test"))
    neg = sum(mu[s]["polarity_pairs"]["negative"] for s in ("train", "dev", "test"))
    neu = sum(mu[s]["polarity_pairs"]["neutral"] for s in ("train", "dev", "test"))
    tot = pos + neg + neu
    null_tot = sum(mu[s]["null_pairs"] for s in ("train", "dev", "test"))

    sizes = [pos, neg, neu]
    labels = [f"Positive\n({pos:,} cặp)", f"Negative\n({neg:,} cặp)", f"Neutral\n({neu:,} cặp)"]
    colors = ["#2E7D32", "#C62828", "#FB8C00"]
    wedges, texts, autotexts = ax2.pie(
        sizes, labels=labels, autopct="%1.1f%%", startangle=140, colors=colors,
        explode=(0.02, 0.02, 0.08), pctdistance=0.73,
        wedgeprops=dict(width=0.45, edgecolor="white", lw=2)
    )
    for at in autotexts:
        at.set_color("white")
        at.set_fontsize(9.8)
        at.set_weight("bold")
    for t in texts:
        t.set_fontsize(9.5)
        t.set_weight("bold")

    ax2.text(0, 0, f"{tot:,}\ncặp UABSA\n(NULL: {100*null_tot/tot:.1f}%)",
             ha="center", va="center", fontsize=9.8, fontweight="bold", color="#37474F")
    ax2.set_title("Mất cân bằng Cực tính trên Tập Đa ngôn ngữ", fontsize=11, fontweight="bold", color="#1A237E", pad=10)

    plt.tight_layout()
    save_fig(fig, "fig3_2_eda_domain_and_polarity.png")


# ==============================================================================
# HÌNH 3.3: Kiến trúc Chi tiết XLM-R 2-Head (+ NULL Head) & Căn chỉnh BIO
# ==============================================================================
def fig3_3():
    fig, ax = plt.subplots(figsize=(11.8, 5.8), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.95, "KIẾN TRÚC XLM-ROBERTA 2-HEAD HARD PARAMETER SHARING (+ NULL HEAD)",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#1A237E")

    # Input sentence & tokens
    ax.add_patch(FancyBboxPatch((0.04, 0.77), 0.92, 0.12, facecolor="#F5F7FA", edgecolor="#90A4AE",
                                lw=1.2, boxstyle="round,pad=0.01,rounding_size=0.015"))
    ax.text(0.5, 0.85, "Đầu vào (Fast Tokenizer + offset_mapping hỗ trợ EN / VI / ZH không khoảng trắng):",
            ha="center", va="center", fontsize=9.4, fontweight="bold", color="#37474F")
    tokens = ["<s> [CLS]", "Đồ", "ăn", "rất", "ngon", ",", "phục", "vụ", "chậm", "</s>"]
    xs = np.linspace(0.10, 0.90, len(tokens))
    for tx, tk in zip(xs, tokens):
        fc = "#FFF9C4" if tk.startswith("<s>") else ("#C8E6C9" if tk in ("Đồ", "ăn", "phục", "vụ") else "#FFFFFF")
        ax.text(tx, 0.80, tk, ha="center", va="center", fontsize=8.6, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=fc, edgecolor="#78909C", lw=0.9))

    add_arrow(ax, 0.50, 0.76, 0.50, 0.69, "#2E7D32")

    # Shared Encoder
    add_box(ax, 0.12, 0.52, 0.76, 0.16,
            "Shared Encoder: xlm-roberta-base (12 Transformer Layers, hidden=768, 278M tham số) + Dropout (0.1)",
            "Đầu ra chuỗi biểu diễn ngữ cảnh H (kích thước B × L × 768)   |   Vector đại diện câu h_CLS = H[:, 0, :] (B × 768)",
            fc="#E8F5E9", ec="#2E7D32", tc="#1B5E20", title_fs=10.2, body_fs=9.0)

    # Arrows to 3 heads
    add_arrow(ax, 0.22, 0.51, 0.18, 0.43, "#1565C0")
    add_arrow(ax, 0.50, 0.51, 0.50, 0.43, "#6A1B9A")
    add_arrow(ax, 0.78, 0.51, 0.82, 0.43, "#E65100")

    # 3 Heads
    add_box(ax, 0.03, 0.19, 0.29, 0.23,
            "Head 1: BIO Head (AE)",
            "Linear(768 → 3)\nNhãn: O / B-ASP / I-ASP\nVí dụ: [Đồ=B, ăn=I, phục=B, vụ=I]\nLoss: Cross-Entropy (L_bio)",
            fc="#E3F2FD", ec="#1565C0", tc="#0D47A1", title_fs=9.8, body_fs=8.5)

    add_box(ax, 0.355, 0.19, 0.29, 0.23,
            "Head 2: Sentiment Head (ASC)",
            "Linear(768 → 3) trên token khía cạnh\nNhãn: pos / neg / neu (bỏ qua O = -100)\nGộp span: trung bình logits các token\nLoss: Weighted CE (power=0.3)",
            fc="#F3E5F5", ec="#7B1FA2", tc="#4A148C", title_fs=9.8, body_fs=8.5)

    add_box(ax, 0.68, 0.19, 0.29, 0.23,
            "Head phụ: NULL Head (CLS)",
            "Linear(768 → 4) trên vector [CLS]\nNhãn: none / pos / neg / neu\nBắt khía cạnh ẩn không hiện trong câu\nLoss: Weighted CE (λ_null = 0.5)",
            fc="#FFF3E0", ec="#EF6C00", tc="#E65100", title_fs=9.8, body_fs=8.5)

    # Joint loss + decoding bar
    ax.text(0.5, 0.08,
            "Hàm mất mát tổng hợp:  L = L_bio + 1.0 · L_sent + 0.5 · L_null     |     Giải mã (decode_xlmr_prediction) → '(đồ ăn, positive); (phục vụ, negative)'",
            ha="center", va="center", fontsize=9.4, fontweight="bold", color="#1A237E",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#E8EAF6", edgecolor="#7986CB"))

    save_fig(fig, "fig3_3_xlmr_2head_architecture.png")


# ==============================================================================
# HÌNH 3.4: Kiến trúc Tổng thể Hệ thống & Ứng dụng Demo Streamlit (app.py)
# ==============================================================================
def fig3_4():
    fig, ax = plt.subplots(figsize=(11.6, 5.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.94, "KIẾN TRÚC TỔNG THỂ HỆ THỐNG ABSA ĐA MIỀN – ĐA NGÔN NGỮ & ỨNG DỤNG STREAMLIT",
            ha="center", va="center", fontsize=12.2, fontweight="bold", color="#1A237E")

    add_box(ax, 0.02, 0.22, 0.21, 0.62,
            "1. Lớp Dữ liệu",
            "• M-ABSA (EN/VI/ZH)\n• build_multi_domain.py\n• data/multi_domain*\n• data/multilingual_*\n\n• 19,158 câu sạch\n• Đọc bởi dataset.py\n  & dataset_xlmr.py",
            fc="#ECEFF1", ec="#546E7A", tc="#263238", title_fs=10, body_fs=8.6)

    add_arrow(ax, 0.235, 0.53, 0.275, 0.53)

    add_box(ax, 0.28, 0.22, 0.23, 0.62,
            "2. Lớp Huấn luyện & Đánh giá",
            "• train_xlmr.py (XLM-R)\n• train.py (mT5/Flan/BART)\n• Weighted Loss (p=0.3)\n• evaluate_*.py + metrics.py\n\n• checkpoints/*/best_model\n• results/*.json & *.tsv",
            fc="#E3F2FD", ec="#1565C0", tc="#0D47A1", title_fs=10, body_fs=8.6)

    add_arrow(ax, 0.515, 0.53, 0.555, 0.53)

    add_box(ax, 0.56, 0.22, 0.19, 0.62,
            "3. Lớp Suy luận (app.py)",
            "• discover_models()\n  tự quét checkpoint\n• @st.cache_resource\n  nạp mô hình 1 lần\n• run_inference()\n  hỗ trợ cả XLM-R\n  & Seq2Seq (GPU/CPU)",
            fc="#F3E5F5", ec="#7B1FA2", tc="#4A148C", title_fs=9.8, body_fs=8.5)

    add_arrow(ax, 0.755, 0.53, 0.795, 0.53)

    add_box(ax, 0.80, 0.22, 0.18, 0.62,
            "4. Giao diện Web (4 Tab)",
            "• Tab 1: Suy luận trực\n  tiếp & tô màu span\n  (so sánh song song)\n• Tab 2: Khám phá EDA\n• Tab 3: Chi tiết mô hình\n  & lọc mẫu dự đoán sai\n• Tab 4: Bảng xếp hạng",
            fc="#E8F5E9", ec="#2E7D32", tc="#1B5E20", title_fs=9.6, body_fs=8.4)

    ax.text(0.5, 0.09,
            "Hệ thống tách biệt rõ pipeline huấn luyện (offline/cloud GPU) và tầng phục vụ suy luận thời gian thực (Streamlit Web App).",
            ha="center", va="center", fontsize=9.4, fontweight="bold", color="#37474F",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8E1", edgecolor="#FFB300"))

    save_fig(fig, "fig3_4_system_architecture.png")


# ==============================================================================
# HÌNH 4.1: Đường cong Hội tụ 8 Epoch (Baseline CE vs Weighted Loss p=0.3)
# ==============================================================================
def fig4_1():
    ep = [r["epoch"] for r in HIST_BASE]
    b_vl = [r["val_loss"] for r in HIST_BASE]
    w_vl = [r["val_loss"] for r in HIST_WL]
    b_mi = [r["dev_f1"] for r in HIST_BASE]
    w_mi = [r["dev_f1"] for r in HIST_WL]
    b_ma = [r["dev_macro_f1"] for r in HIST_BASE]
    w_ma = [r["dev_macro_f1"] for r in HIST_WL]
    b_ne = [r["dev_f1_per_class"]["neutral"] for r in HIST_BASE]
    w_ne = [r["dev_f1_per_class"]["neutral"] for r in HIST_WL]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)

    # Subplot 1: Validation Loss & Dev Micro-F1
    l1 = ax1.plot(ep, b_vl, color="#90A4AE", marker="o", linestyle="--", lw=1.8, label="Val Loss (Baseline CE)")
    l2 = ax1.plot(ep, w_vl, color="#D32F2F", marker="s", lw=2.1, label="Val Loss (Weighted Loss p=0.3)")
    ax1.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Validation Loss", color="#B71C1C", fontsize=10, fontweight="bold")
    ax1.set_xticks(ep)
    ax1.set_ylim(0.30, 0.80)
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax1b = ax1.twinx()
    l3 = ax1b.plot(ep, b_mi, color="#64B5F6", marker="^", linestyle="--", lw=1.8, label="Dev Micro-F1 (Baseline CE)")
    l4 = ax1b.plot(ep, w_mi, color="#1565C0", marker="D", lw=2.2, label="Dev Micro-F1 (WL p=0.3)")
    ax1b.set_ylabel("Dev Micro-F1 (%)", color="#0D47A1", fontsize=10, fontweight="bold")
    ax1b.set_ylim(35, 72)

    lines = l1 + l2 + l3 + l4
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.3, frameon=True)
    ax1.set_title("Hội tụ Val Loss & Dev Micro-F1 qua 8 Epoch (mT5-small EN)", fontsize=10.8, fontweight="bold", color="#1A237E", pad=10)

    # Subplot 2: Dev Macro-F1 & Neutral F1
    ax2.plot(ep, b_ma, color="#90A4AE", marker="o", linestyle="--", lw=1.9, label="Dev Macro-F1 (Baseline CE)")
    ax2.plot(ep, w_ma, color="#2E7D32", marker="s", lw=2.3, label="Dev Macro-F1 (WL p=0.3)")
    ax2.plot(ep, b_ne, color="#FFCC80", marker="^", linestyle="--", lw=1.9, label="Dev Neutral F1 (Baseline CE)")
    ax2.plot(ep, w_ne, color="#EF6C00", marker="D", lw=2.3, label="Dev Neutral F1 (WL p=0.3)")
    ax2.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Điểm F1 trên Dev 950 câu (%)", fontsize=10, fontweight="bold")
    ax2.set_xticks(ep)
    ax2.set_ylim(-2, 62)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax2.set_title("Khôi phục Macro-F1 & Neutral F1 nhờ Weighted Loss (p=0.3)", fontsize=10.8, fontweight="bold", color="#1A237E", pad=10)

    plt.tight_layout()
    save_fig(fig, "fig4_1_training_convergence_8ep.png")


# ==============================================================================
# HÌNH 4.2: Hiệu quả Xử lý Mất cân bằng Lớp (4 Cấu hình mT5-small trên Test EN)
# ==============================================================================
def fig4_2():
    keys = ["mt5_ce3", "mt5_wl3", "mt5_ce8", "mt5_wl8"]
    labels = ["CE chuẩn\n(3 epoch)", "Weighted Loss\n(p=0.5, 3 epoch)", "CE chuẩn\n(8 epoch)", "Weighted Loss\n(p=0.3, 8 epoch)"]
    micro = [MODEL_RES[k]["micro_f1"] for k in keys]
    macro = [MODEL_RES[k]["macro_f1"] for k in keys]
    neu = [MODEL_RES[k]["neutral_f1"] for k in keys]

    fig, ax = plt.subplots(figsize=(10.5, 4.9), dpi=300)
    x = np.arange(len(labels))
    w = 0.25
    r1 = ax.bar(x - w, micro, w, label="Micro-F1 (%)", color="#1976D2", edgecolor="black", lw=0.7)
    r2 = ax.bar(x, macro, w, label="Macro-F1 (%)", color="#2E7D32", edgecolor="black", lw=0.7)
    r3 = ax.bar(x + w, neu, w, label="Neutral F1 (%)", color="#FB8C00", edgecolor="black", lw=0.7)

    annotate_bars(ax, r1, "{:.2f}", "#0D47A1", 8.3)
    annotate_bars(ax, r2, "{:.2f}", "#1B5E20", 8.3)
    annotate_bars(ax, r3, "{:.2f}", "#E65100", 8.3)

    ax.set_ylabel("Điểm F1 trên Tập Test Tiếng Anh (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("HIỆU QUẢ CỦA WEIGHTED LOSS & SỐ EPOCH TRÊN mT5-SMALL (TEST EN — 1,660 CÂU)",
                 fontsize=11.8, fontweight="bold", color="#1A237E", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8, fontweight="bold")
    ax.set_ylim(0, 78)
    ax.legend(ncol=3, loc="upper left", frameon=True, fontsize=9.5)
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    save_fig(fig, "fig4_2_imbalance_weighted_loss.png")


# ==============================================================================
# HÌNH 4.3: So sánh 4 Kiến trúc Mô hình trên Tập Test Tiếng Anh (1,660 câu)
# ==============================================================================
def fig4_3():
    keys = ["mt5_wl8", "flan_wl8", "bart_wl8", "xlmr_en"]
    labels = [
        "mT5-small\n(Đa ngữ 300M,\ntrain EN)",
        "Flan-T5-small\n(Anh 77M,\ntrain EN)",
        "BART-base\n(Anh 139M,\ntrain EN)",
        "XLM-R 2-Head\n(Đa ngữ 278M,\ntrain EN+VI+ZH)",
    ]
    micro = [MODEL_RES[k]["micro_f1"] for k in keys]
    macro = [MODEL_RES[k]["macro_f1"] for k in keys]
    neu = [MODEL_RES[k]["neutral_f1"] for k in keys]
    pol = [MODEL_RES[k]["polarity_acc"] for k in keys]

    fig, ax = plt.subplots(figsize=(10.8, 5.1), dpi=300)
    x = np.arange(len(labels))
    w = 0.20
    r1 = ax.bar(x - 1.5 * w, micro, w, label="Micro-F1 (%)", color="#1976D2", edgecolor="black", lw=0.7)
    r2 = ax.bar(x - 0.5 * w, macro, w, label="Macro-F1 (%)", color="#2E7D32", edgecolor="black", lw=0.7)
    r3 = ax.bar(x + 0.5 * w, neu, w, label="Neutral F1 (%)", color="#FB8C00", edgecolor="black", lw=0.7)
    r4 = ax.bar(x + 1.5 * w, pol, w, label="Polarity Acc* (%)", color="#7B1FA2", edgecolor="black", lw=0.7)

    annotate_bars(ax, r1, "{:.2f}", "#0D47A1", 8.0)
    annotate_bars(ax, r2, "{:.2f}", "#1B5E20", 8.0)
    annotate_bars(ax, r3, "{:.2f}", "#E65100", 8.0)
    annotate_bars(ax, r4, "{:.1f}", "#4A148C", 8.0)

    ax.set_ylabel("Điểm số (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("SO SÁNH 4 KIẾN TRÚC MÔ HÌNH TRÊN TẬP TEST TIẾNG ANH ĐA MIỀN (1,660 CÂU)",
                 fontsize=12, fontweight="bold", color="#1A237E", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.3, fontweight="bold")
    ax.set_ylim(0, 106)
    ax.legend(ncol=4, loc="upper center", frameon=True, fontsize=9.2)
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    save_fig(fig, "fig4_3_en_4models_benchmark.png")


# ==============================================================================
# HÌNH 4.4: Đối đầu Công bằng Đa ngôn ngữ — XLM-R 2-Head vs mT5-small (EN/VI/ZH)
# ==============================================================================
def fig4_4():
    langs = ["Tiếng Anh (EN)\n1,660 câu", "Tiếng Việt (VI)\n1,656 câu", "Tiếng Trung (ZH)\n1,656 câu"]
    mt5_k = ["mt5multi_en", "mt5multi_vi", "mt5multi_zh"]
    xlmr_k = ["xlmr_en", "xlmr_vi", "xlmr_zh"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.9), dpi=300)
    x = np.arange(len(langs))
    w = 0.34

    r1 = ax1.bar(x - w / 2, [MODEL_RES[k]["micro_f1"] for k in mt5_k], w,
                 label="mT5-small (Seq2Seq)", color="#42A5F5", edgecolor="black", lw=0.7)
    r2 = ax1.bar(x + w / 2, [MODEL_RES[k]["micro_f1"] for k in xlmr_k], w,
                 label="XLM-R 2-Head (Hard Sharing)", color="#2E7D32", edgecolor="black", lw=0.7)
    annotate_bars(ax1, r1, "{:.2f}%", "#0D47A1", 8.8)
    annotate_bars(ax1, r2, "{:.2f}%", "#1B5E20", 8.8)
    ax1.set_title("Micro-F1 trên 3 Ngôn ngữ (Cùng tập train EN+VI+ZH)", fontsize=10.8, fontweight="bold", color="#1A237E", pad=10)
    ax1.set_ylabel("Micro-F1 (%)", fontsize=10, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(langs, fontsize=9.6, fontweight="bold")
    ax1.set_ylim(0, 85)
    ax1.legend(frameon=True, fontsize=9.2)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)

    r3 = ax2.bar(x - w / 2, [MODEL_RES[k]["macro_f1"] for k in mt5_k], w,
                 label="mT5-small (Seq2Seq)", color="#FFA726", edgecolor="black", lw=0.7)
    r4 = ax2.bar(x + w / 2, [MODEL_RES[k]["macro_f1"] for k in xlmr_k], w,
                 label="XLM-R 2-Head (Hard Sharing)", color="#6A1B9A", edgecolor="black", lw=0.7)
    annotate_bars(ax2, r3, "{:.2f}%", "#E65100", 8.8)
    annotate_bars(ax2, r4, "{:.2f}%", "#4A148C", 8.8)
    ax2.set_title("Macro-F1 (3 lớp cảm xúc) trên 3 Ngôn ngữ", fontsize=10.8, fontweight="bold", color="#1A237E", pad=10)
    ax2.set_ylabel("Macro-F1 (%)", fontsize=10, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(langs, fontsize=9.6, fontweight="bold")
    ax2.set_ylim(0, 72)
    ax2.legend(frameon=True, fontsize=9.2)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    save_fig(fig, "fig4_4_multilingual_xlmr_vs_mt5.png")


# ==============================================================================
# HÌNH 4.5: Chuyển giao Xuyên ngôn ngữ trên Tập Test Tiếng Việt (1,656 câu)
# ==============================================================================
def fig4_5():
    cfgs = [
        ("BART-base\nZero-shot\n(EN → VI)", "bart_en_zs_vi"),
        ("mT5-small\nZero-shot\n(EN → VI)", "mt5_en_zs_vi"),
        ("mT5-small\nĐơn ngữ VI\n(train VI)", "mt5_vi_mono"),
        ("mT5-small\nĐa ngôn ngữ\n(EN+VI+ZH)", "mt5multi_vi"),
        ("XLM-R 2-Head\nĐa ngôn ngữ\n(EN+VI+ZH)", "xlmr_vi"),
    ]
    labels = [c[0] for c in cfgs]
    micro = [MODEL_RES[c[1]]["micro_f1"] for c in cfgs]
    macro = [MODEL_RES[c[1]]["macro_f1"] for c in cfgs]
    neu = [MODEL_RES[c[1]]["neutral_f1"] for c in cfgs]

    fig, ax = plt.subplots(figsize=(11.2, 5.0), dpi=300)
    x = np.arange(len(labels))
    w = 0.25
    r1 = ax.bar(x - w, micro, w, label="Micro-F1 (%)", color="#1976D2", edgecolor="black", lw=0.7)
    r2 = ax.bar(x, macro, w, label="Macro-F1 (%)", color="#2E7D32", edgecolor="black", lw=0.7)
    r3 = ax.bar(x + w, neu, w, label="Neutral F1 (%)", color="#FB8C00", edgecolor="black", lw=0.7)

    annotate_bars(ax, r1, "{:.2f}", "#0D47A1", 8.0)
    annotate_bars(ax, r2, "{:.2f}", "#1B5E20", 8.0)
    annotate_bars(ax, r3, "{:.2f}", "#E65100", 8.0)

    ax.set_ylabel("Điểm F1 trên Tập Test Tiếng Việt (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("CHUYỂN GIAO XUYÊN NGÔN NGỮ TRÊN TIẾNG VIỆT (1,656 CÂU TEST)",
                 fontsize=12, fontweight="bold", color="#1A237E", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.3, fontweight="bold")
    ax.set_ylim(0, 78)
    ax.legend(frameon=True, fontsize=9.5, loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    save_fig(fig, "fig4_5_crosslingual_transfer_vi.png")


# ==============================================================================
# HÌNH 4.6: Khía cạnh Hiện vs Ẩn (NULL) & Phân rã theo 3 Miền
# ==============================================================================
def fig4_6():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=300)

    # Subplot 1: Explicit vs NULL across EN, VI, ZH
    cats = ["EN\nExplicit", "EN\nNULL", "VI\nExplicit", "VI\nNULL", "ZH\nExplicit", "ZH\nNULL"]
    v_mt5 = [
        MODEL_RES["mt5multi_en"]["explicit_f1"], MODEL_RES["mt5multi_en"]["null_f1"],
        MODEL_RES["mt5multi_vi"]["explicit_f1"], MODEL_RES["mt5multi_vi"]["null_f1"],
        MODEL_RES["mt5multi_zh"]["explicit_f1"], MODEL_RES["mt5multi_zh"]["null_f1"],
    ]
    v_xlmr = [
        MODEL_RES["xlmr_en"]["explicit_f1"], MODEL_RES["xlmr_en"]["null_f1"],
        MODEL_RES["xlmr_vi"]["explicit_f1"], MODEL_RES["xlmr_vi"]["null_f1"],
        MODEL_RES["xlmr_zh"]["explicit_f1"], MODEL_RES["xlmr_zh"]["null_f1"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    r1 = ax1.bar(x - w / 2, v_mt5, w, label="mT5-small (Seq2Seq)", color="#42A5F5", edgecolor="black", lw=0.7)
    r2 = ax1.bar(x + w / 2, v_xlmr, w, label="XLM-R 2-Head (+NULL Head)", color="#2E7D32", edgecolor="black", lw=0.7)
    annotate_bars(ax1, r1, "{:.1f}", "#0D47A1", 7.6)
    annotate_bars(ax1, r2, "{:.1f}", "#1B5E20", 7.6)
    ax1.set_title("F1 Khía cạnh Hiện (Explicit) vs Ẩn (NULL) trên EN/VI/ZH", fontsize=10.5, fontweight="bold", color="#1A237E", pad=10)
    ax1.set_ylabel("F1-Score (%)", fontsize=10, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.8, fontweight="bold")
    ax1.set_ylim(0, 86)
    ax1.legend(frameon=True, fontsize=8.8)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)

    # Subplot 2: Per-Domain Micro-F1 of XLM-R 2-Head across EN, VI, ZH
    doms = ["hotel", "laptop", "restaurant"]
    d_labels = ["Hotel\n(Khách sạn)", "Laptop\n(Máy tính)", "Restaurant\n(Nhà hàng)"]
    x_en = [MODEL_RES["xlmr_en"]["per_domain"][d]["micro_f1"] for d in doms]
    x_vi = [MODEL_RES["xlmr_vi"]["per_domain"][d]["micro_f1"] for d in doms]
    x_zh = [MODEL_RES["xlmr_zh"]["per_domain"][d]["micro_f1"] for d in doms]

    xd = np.arange(len(doms))
    wd = 0.25
    rb1 = ax2.bar(xd - wd, x_en, wd, label="EN (Tiếng Anh)", color="#1976D2", edgecolor="black", lw=0.7)
    rb2 = ax2.bar(xd, x_vi, wd, label="VI (Tiếng Việt)", color="#2E7D32", edgecolor="black", lw=0.7)
    rb3 = ax2.bar(xd + wd, x_zh, wd, label="ZH (Tiếng Trung)", color="#FB8C00", edgecolor="black", lw=0.7)
    annotate_bars(ax2, rb1, "{:.1f}", "#0D47A1", 8.0)
    annotate_bars(ax2, rb2, "{:.1f}", "#1B5E20", 8.0)
    annotate_bars(ax2, rb3, "{:.1f}", "#E65100", 8.0)
    ax2.set_title("Micro-F1 của XLM-R 2-Head theo 3 Miền × 3 Ngôn ngữ", fontsize=10.5, fontweight="bold", color="#1A237E", pad=10)
    ax2.set_ylabel("Micro-F1 (%)", fontsize=10, fontweight="bold")
    ax2.set_xticks(xd)
    ax2.set_xticklabels(d_labels, fontsize=9.6, fontweight="bold")
    ax2.set_ylim(0, 86)
    ax2.legend(frameon=True, fontsize=8.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    save_fig(fig, "fig4_6_explicit_null_and_domains.png")


# ==============================================================================
# HÌNH 4.7: Ma trận Nhầm lẫn Cảm xúc & Phân bố Loại lỗi (XLM-R vs mT5 trên VI)
# ==============================================================================
def fig4_7():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=300)

    # Subplot 1: Polarity Confusion Matrix of XLM-R 2-Head on VI
    pols = ["positive", "negative", "neutral"]
    cm = MODEL_RES["xlmr_vi"]["confusion"]
    mat = np.array([[cm[g][p] for p in pols] for g in pols])
    row_sums = mat.sum(axis=1, keepdims=True)
    pct = 100.0 * mat / np.maximum(row_sums, 1)

    im = ax1.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax1.set_xticks(range(3))
    ax1.set_yticks(range(3))
    ax1.set_xticklabels(["Pred:\nPositive", "Pred:\nNegative", "Pred:\nNeutral"], fontsize=9.5, fontweight="bold")
    ax1.set_yticklabels(["Gold:\nPositive", "Gold:\nNegative", "Gold:\nNeutral"], fontsize=9.5, fontweight="bold")
    for i in range(3):
        for j in range(3):
            txt_col = "white" if pct[i, j] > 55 else "#212121"
            ax1.text(j, i, f"{mat[i, j]}\n({pct[i, j]:.1f}%)", ha="center", va="center",
                     fontsize=9.5, fontweight="bold", color=txt_col)
    ax1.set_title("Ma trận nhầm lẫn cảm xúc — XLM-R 2-Head (Test VI)", fontsize=10.6, fontweight="bold", color="#1A237E", pad=10)

    # Subplot 2: Error breakdown (XLM-R VI vs mT5-Multi VI)
    ec_x = ERR_RES["counts"]["xlmr_vi"]
    ec_m = ERR_RES["counts"]["mt5multi_vi"]
    err_labels = [
        "Bỏ sót\nkhía cạnh",
        "Sinh thừa\nkhía cạnh",
        "Bỏ sót\nNULL",
        "Lệch ranh\ngiới span",
        "Sai cực tính\n(tất cả)",
        "Sinh thừa\nNULL",
    ]
    v_x = [
        ec_x["missed_aspect"],
        ec_x["spurious_aspect"],
        ec_x["missed_NULL"],
        ec_x["boundary_error"],
        ec_x["wrong_polarity"] + ec_x["wrong_polarity_neutral_gold"],
        ec_x["spurious_NULL"],
    ]
    v_m = [
        ec_m["missed_aspect"],
        ec_m["spurious_aspect"],
        ec_m["missed_NULL"],
        ec_m["boundary_error"],
        ec_m["wrong_polarity"] + ec_m["wrong_polarity_neutral_gold"],
        ec_m["spurious_NULL"],
    ]
    x = np.arange(len(err_labels))
    w = 0.36
    r1 = ax2.bar(x - w / 2, v_m, w, label="mT5-small Multi (VI)", color="#EF5350", edgecolor="black", lw=0.7)
    r2 = ax2.bar(x + w / 2, v_x, w, label="XLM-R 2-Head (VI)", color="#2E7D32", edgecolor="black", lw=0.7)
    annotate_bars(ax2, r1, "{:.0f}", "#B71C1C", 8.0)
    annotate_bars(ax2, r2, "{:.0f}", "#1B5E20", 8.0)
    ax2.set_title("Phân bố số lượng lỗi theo nhóm trên Test VI (1,656 câu)", fontsize=10.6, fontweight="bold", color="#1A237E", pad=10)
    ax2.set_ylabel("Số lượng lỗi", fontsize=10, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(err_labels, fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, 460)
    ax2.legend(frameon=True, fontsize=9)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    save_fig(fig, "fig4_7_confusion_and_error_types.png")


def main():
    print("=== Sinh 14 hình ảnh báo cáo chuẩn 300 DPI vào docs/report_figures/ ===")
    fig1_1()
    fig2_1()
    fig2_2()
    fig3_1()
    fig3_2()
    fig3_3()
    fig3_4()
    fig4_1()
    fig4_2()
    fig4_3()
    fig4_4()
    fig4_5()
    fig4_6()
    fig4_7()
    print("=== Hoàn tất 14/14 hình! ===")


if __name__ == "__main__":
    main()
