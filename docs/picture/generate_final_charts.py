"""
Sinh bộ 4 biểu đồ Cuối kỳ (300 DPI) đọc 100% số liệu thật từ results/*.json.
Chạy: python docs/picture/generate_final_charts.py
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Segoe UI', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.edgecolor'] = '#CCCCCC'
plt.rcParams['axes.linewidth'] = 0.8

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(OUTPUT_DIR, "..", ".."))


def load_res(name):
    path = os.path.join(REPO_ROOT, "results", f"{name}_test.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def annotate_bars(ax, rects, color='#212121', fmt='{:.1f}', fontsize=8.2):
    for r in rects:
        h = r.get_height()
        ax.annotate(fmt.format(h),
                    xy=(r.get_x() + r.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=fontsize, fontweight='bold', color=color)


# -------------------------------------------------------------
# CHART 1: Axis 1 - English Multi-Domain 4-Architecture Benchmark
# -------------------------------------------------------------
def chart_1_en_models():
    mt5 = load_res("wl_p03_e8_s42")
    flan = load_res("flan_t5_small_wl_e8_s42")
    bart = load_res("bart_base_wl_e8_s42")
    xlmr = load_res("xlmr_multi_on_en")

    models = ['mT5-small\n(Đa ngữ 300M)', 'Flan-T5-small\n(Anh 77M)', 'BART-base\n(Anh 139M)', 'XLM-R 2-Head\n(Đa ngữ 278M)']
    data = [mt5, flan, bart, xlmr]

    micro = [d["f1"] for d in data]
    macro = [d["macro_f1"] for d in data]
    neu = [d["per_class"]["neutral"]["f1"] for d in data]
    pol = [d["polarity_acc_on_matched_aspects"] for d in data]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    x = np.arange(len(models))
    w = 0.20

    r1 = ax.bar(x - 1.5*w, micro, w, label='Micro-F1 (%)', color='#1976D2', edgecolor='black', lw=0.7)
    r2 = ax.bar(x - 0.5*w, macro, w, label='Macro-F1 (%)', color='#2E7D32', edgecolor='black', lw=0.7)
    r3 = ax.bar(x + 0.5*w, neu, w, label='Neutral F1 (%)', color='#FB8C00', edgecolor='black', lw=0.7)
    r4 = ax.bar(x + 1.5*w, pol, w, label='Polarity Acc* (%)', color='#7B1FA2', edgecolor='black', lw=0.7)

    annotate_bars(ax, r1, '#0D47A1')
    annotate_bars(ax, r2, '#1B5E20')
    annotate_bars(ax, r3, '#E65100')
    annotate_bars(ax, r4, '#4A148C')

    ax.set_ylabel('Điểm số (%)', fontsize=11, fontweight='bold')
    ax.set_title('TRỤC 1: SO SÁNH 4 KIẾN TRÚC MÔ HÌNH TRÊN TẬP TEST TIẾNG ANH ĐA MIỀN (1,660 CÂU)',
                 fontsize=12.5, fontweight='bold', color='#1A237E', pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10, fontweight='bold')
    ax.set_ylim(0, 105)
    ax.legend(ncol=4, loc='upper center', frameon=True, fontsize=9.5)
    ax.grid(axis='y', linestyle=':', alpha=0.6)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "final_1_en_models_comparison.png")
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print("Generated:", out)


# -------------------------------------------------------------
# CHART 2: Axis 2 - Multilingual Seq2Seq (mT5) vs 2-Head Encoder (XLM-R)
# -------------------------------------------------------------
def chart_2_multilingual_comparison():
    langs = ['Tiếng Anh (EN)\n1,660 câu', 'Tiếng Việt (VI)\n1,656 câu', 'Tiếng Trung (ZH)\n1,656 câu']
    mt5 = [load_res("mt5_multi_on_en"), load_res("mt5_multi_on_vi"), load_res("mt5_multi_on_zh")]
    xlmr = [load_res("xlmr_multi_on_en"), load_res("xlmr_multi_on_vi"), load_res("xlmr_multi_on_zh")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.0), dpi=300)
    x = np.arange(len(langs))
    w = 0.34

    # Micro-F1
    r1 = ax1.bar(x - w/2, [d["f1"] for d in mt5], w, label='mT5-small (Seq2Seq)', color='#42A5F5', edgecolor='black', lw=0.8)
    r2 = ax1.bar(x + w/2, [d["f1"] for d in xlmr], w, label='XLM-R 2-Head (Hard Sharing)', color='#2E7D32', edgecolor='black', lw=0.8)
    annotate_bars(ax1, r1, '#0D47A1', '{:.2f}%', 9.0)
    annotate_bars(ax1, r2, '#1B5E20', '{:.2f}%', 9.0)
    ax1.set_title('MICRO-F1 TRÊN 3 NGÔN NGỮ (EN / VI / ZH)', fontsize=11.5, fontweight='bold', color='#1A237E', pad=10)
    ax1.set_ylabel('Micro-F1 (%)', fontsize=10.5, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(langs, fontsize=9.8, fontweight='bold')
    ax1.set_ylim(0, 86)
    ax1.legend(frameon=True, fontsize=9.5)
    ax1.grid(axis='y', linestyle=':', alpha=0.6)

    # Macro-F1
    r3 = ax2.bar(x - w/2, [d["macro_f1"] for d in mt5], w, label='mT5-small (Seq2Seq)', color='#FFA726', edgecolor='black', lw=0.8)
    r4 = ax2.bar(x + w/2, [d["macro_f1"] for d in xlmr], w, label='XLM-R 2-Head (Hard Sharing)', color='#6A1B9A', edgecolor='black', lw=0.8)
    annotate_bars(ax2, r3, '#E65100', '{:.2f}%', 9.0)
    annotate_bars(ax2, r4, '#4A148C', '{:.2f}%', 9.0)
    ax2.set_title('MACRO-F1 (3 LỚP CẢM XÚC) TRÊN 3 NGÔN NGỮ', fontsize=11.5, fontweight='bold', color='#1A237E', pad=10)
    ax2.set_ylabel('Macro-F1 (%)', fontsize=10.5, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(langs, fontsize=9.8, fontweight='bold')
    ax2.set_ylim(0, 72)
    ax2.legend(frameon=True, fontsize=9.5)
    ax2.grid(axis='y', linestyle=':', alpha=0.6)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "final_2_multilingual_seq2seq_vs_xlmr.png")
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print("Generated:", out)


# -------------------------------------------------------------
# CHART 3: Axis 3 - Cross-lingual Transfer on Vietnamese (VI)
# -------------------------------------------------------------
def chart_3_crosslingual_vi():
    configs = [
        ("BART-base\nZero-shot\n(en -> vi)", load_res("bart_base_zeroshot_on_vi")),
        ("mT5-small\nZero-shot\n(en -> vi)", load_res("mt5_en_zeroshot_on_vi")),
        ("mT5-small\nMonolingual\n(train vi)", load_res("mt5_vi_wl_e8_s42_on_vi")),
        ("mT5-small\nMultilingual\n(en+vi+zh)", load_res("mt5_multi_on_vi")),
        ("XLM-R 2-Head\nMultilingual\n(en+vi+zh)", load_res("xlmr_multi_on_vi")),
    ]
    labels = [c[0] for c in configs]
    micro = [c[1]["f1"] for c in configs]
    macro = [c[1]["macro_f1"] for c in configs]
    neu = [c[1]["per_class"]["neutral"]["f1"] for c in configs]

    fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=300)
    x = np.arange(len(labels))
    w = 0.25

    r1 = ax.bar(x - w, micro, w, label='Micro-F1 (%)', color='#1976D2', edgecolor='black', lw=0.7)
    r2 = ax.bar(x, macro, w, label='Macro-F1 (%)', color='#2E7D32', edgecolor='black', lw=0.7)
    r3 = ax.bar(x + w, neu, w, label='Neutral F1 (%)', color='#FB8C00', edgecolor='black', lw=0.7)

    annotate_bars(ax, r1, '#0D47A1', '{:.1f}', 8.2)
    annotate_bars(ax, r2, '#1B5E20', '{:.1f}', 8.2)
    annotate_bars(ax, r3, '#E65100', '{:.1f}', 8.2)

    ax.set_ylabel('Điểm F1 trên Tập Test Tiếng Việt (%)', fontsize=11, fontweight='bold')
    ax.set_title('TRỤC 3: CHUYỂN GIAO XUYÊN NGÔN NGỮ TRÊN TIẾNG VIỆT (1,656 CÂU TEST)',
                 fontsize=12.5, fontweight='bold', color='#1A237E', pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight='bold')
    ax.set_ylim(0, 82)
    ax.legend(frameon=True, fontsize=10, loc='upper left')
    ax.grid(axis='y', linestyle=':', alpha=0.6)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "final_3_crosslingual_transfer_vi.png")
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print("Generated:", out)


# -------------------------------------------------------------
# CHART 4: Explicit vs NULL Aspects + Per-Domain Breakdown (VI)
# -------------------------------------------------------------
def chart_4_explicit_null_and_domains():
    mt5_vi = load_res("mt5_multi_on_vi")
    xlmr_vi = load_res("xlmr_multi_on_vi")
    mt5_en = load_res("mt5_multi_on_en")
    xlmr_en = load_res("xlmr_multi_on_en")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.0), dpi=300)

    # Subplot 1: Explicit vs NULL (EN & VI)
    cats = ['EN Explicit', 'EN NULL (Ẩn)', 'VI Explicit', 'VI NULL (Ẩn)']
    v_mt5 = [mt5_en["explicit_only"]["f1"], mt5_en["null_only"]["f1"],
             mt5_vi["explicit_only"]["f1"], mt5_vi["null_only"]["f1"]]
    v_xlmr = [xlmr_en["explicit_only"]["f1"], xlmr_en["null_only"]["f1"],
              xlmr_vi["explicit_only"]["f1"], xlmr_vi["null_only"]["f1"]]
    x = np.arange(len(cats))
    w = 0.35
    r1 = ax1.bar(x - w/2, v_mt5, w, label='mT5-small (Seq2Seq)', color='#42A5F5', edgecolor='black', lw=0.7)
    r2 = ax1.bar(x + w/2, v_xlmr, w, label='XLM-R 2-Head (+NULL Head)', color='#2E7D32', edgecolor='black', lw=0.7)
    annotate_bars(ax1, r1, '#0D47A1', '{:.1f}%', 8.5)
    annotate_bars(ax1, r2, '#1B5E20', '{:.1f}%', 8.5)
    ax1.set_title('KHÍA CẠNH HIỆN (EXPLICIT) vs KHÍA CẠNH ẨN (NULL)', fontsize=11.2, fontweight='bold', color='#1A237E', pad=10)
    ax1.set_ylabel('F1-Score (%)', fontsize=10.5, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.5, fontweight='bold')
    ax1.set_ylim(0, 88)
    ax1.legend(frameon=True, fontsize=9.2)
    ax1.grid(axis='y', linestyle=':', alpha=0.6)

    # Subplot 2: Per-Domain Micro-F1 on Vietnamese Test
    doms = ['hotel', 'laptop', 'restaurant']
    d_labels = ['Hotel\n(583 câu)', 'Laptop\n(532 câu)', 'Restaurant\n(541 câu)']
    d_mt5 = [mt5_vi["per_domain"][d]["f1"] for d in doms]
    d_xlmr = [xlmr_vi["per_domain"][d]["f1"] for d in doms]
    xd = np.arange(len(d_labels))
    r3 = ax2.bar(xd - w/2, d_mt5, w, label='mT5-small (Multilingual)', color='#42A5F5', edgecolor='black', lw=0.7)
    r4 = ax2.bar(xd + w/2, d_xlmr, w, label='XLM-R 2-Head (Multilingual)', color='#2E7D32', edgecolor='black', lw=0.7)
    annotate_bars(ax2, r3, '#0D47A1', '{:.2f}%', 9.0)
    annotate_bars(ax2, r4, '#1B5E20', '{:.2f}%', 9.0)
    ax2.set_title('MICRO-F1 PHÂN RÃ THEO 3 MIỀN TRÊN TIẾNG VIỆT', fontsize=11.2, fontweight='bold', color='#1A237E', pad=10)
    ax2.set_ylabel('Micro-F1 (%)', fontsize=10.5, fontweight='bold')
    ax2.set_xticks(xd)
    ax2.set_xticklabels(d_labels, fontsize=10, fontweight='bold')
    ax2.set_ylim(0, 85)
    ax2.legend(frameon=True, fontsize=9.2)
    ax2.grid(axis='y', linestyle=':', alpha=0.6)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "final_4_explicit_null_and_domains.png")
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print("Generated:", out)


def main():
    print("=== Generating Final-Term Publication Charts from Real JSON ===")
    chart_1_en_models()
    chart_2_multilingual_comparison()
    chart_3_crosslingual_vi()
    chart_4_explicit_null_and_domains()
    print("[OK] All 4 final-term charts created in docs/picture/")


if __name__ == "__main__":
    main()
