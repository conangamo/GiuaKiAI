import os
import re
import json
import glob
import html
import streamlit as st
import pandas as pd
import plotly.express as px
import torch
from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers.models.auto.modeling_auto import AutoModelForSeq2SeqLM

from src.dataset import resolve_data_path, read_mabsa_file, normalize_english_spacing
from src.dataset_xlmr import decode_xlmr_prediction
from src.model_xlmr import XLMRMultiTaskABSA
from src.metrics import parse_uabsa_string

# Page configuration
st.set_page_config(
    page_title="Hệ Thống ABSA Đa Miền & Đa Ngôn Ngữ (EN / VI / ZH)",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Hệ Thống Phân Tích Quan Điểm Theo Khía Cạnh (ABSA)")
st.markdown("Đồ án: **Multi-Task, Multi-Domain & Multilingual ABSA** — So sánh **XLM-R 2-Head (Hard Parameter Sharing)** vs **mT5 / Flan-T5 / BART (Seq2Seq)**")

# Sidebar
st.sidebar.header("⚙️ Cấu Hình Hệ Thống")

device_str = "cuda" if torch.cuda.is_available() else "cpu"
st.sidebar.success(f"Thiết bị sử dụng: **{device_str.upper()}** ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
st.sidebar.info("Tác vụ: **UABSA** — Trích xuất đồng thời cặp `(Khía cạnh, Cảm xúc)` trên 3 miền & 3 ngôn ngữ (`en / vi / zh`)")


def is_seq2seq_ckpt(path):
    return os.path.isdir(path) and (
        os.path.exists(os.path.join(path, "model.safetensors")) or
        os.path.exists(os.path.join(path, "pytorch_model.bin"))
    )


def is_xlmr_ckpt(path):
    return os.path.isdir(path) and os.path.exists(os.path.join(path, "xlmr_absa.pt"))


def discover_models():
    """Quét tự động toàn bộ checkpoint hợp lệ (XLM-R 2-Head & Seq2Seq)."""
    models = {}
    preferred = [
        ("🏆 XLM-R 2-Head Multilingual (en+vi+zh — Tốt nhất)", "checkpoints/xlmr_multi_e8_s42/best_model", "xlmr"),
        ("🌐 mT5-small Multilingual (en+vi+zh, Seq2Seq)", "checkpoints/mt5_multi_wl_e6_s42/best_model", "seq2seq"),
        ("🇺🇸 BART-base English Multi-Domain (Seq2Seq)", "checkpoints/bart_base_wl_e8_s42/best_model", "seq2seq"),
        ("⚡ Flan-T5-small English Multi-Domain (77M)", "checkpoints/flan_t5_small_wl_e8_s42/best_model", "seq2seq"),
        ("🇻🇳 mT5-small Monolingual English (WL p=0.3, 8ep)", "checkpoints/wl_p03_e8_s42/best_model", "seq2seq"),
        ("📌 mT5-small Baseline 8-epoch (en)", "checkpoints/baseline_e8_s42/best_model", "seq2seq"),
        ("📌 mT5-small Baseline 3-epoch gốc (en)", "checkpoints/best_model", "seq2seq"),
    ]
    seen_paths = set()
    for label, path, kind in preferred:
        if (kind == "xlmr" and is_xlmr_ckpt(path)) or (kind == "seq2seq" and is_seq2seq_ckpt(path)):
            models[label] = (path, kind)
            seen_paths.add(os.path.normpath(path))

    ckpt_root = "checkpoints"
    if os.path.isdir(ckpt_root):
        for entry in sorted(os.listdir(ckpt_root), reverse=True):
            sub_best = os.path.join(ckpt_root, entry, "best_model")
            norm = os.path.normpath(sub_best)
            if norm in seen_paths:
                continue
            if is_xlmr_ckpt(sub_best):
                models[f"{entry}/best_model (XLM-R 2-Head)"] = (sub_best, "xlmr")
            elif is_seq2seq_ckpt(sub_best):
                models[f"{entry}/best_model (Seq2Seq)"] = (sub_best, "seq2seq")

    models["google/mt5-small (Pre-trained chưa fine-tune)"] = ("google/mt5-small", "seq2seq")
    return models


model_dict = discover_models()
selected_label = st.sidebar.selectbox("Mô hình suy luận:", list(model_dict.keys()))
model_path, model_kind = model_dict[selected_label]

if model_kind == "seq2seq":
    num_beams = st.sidebar.selectbox("Chế độ giải mã (Beam Search):", [1, 2, 4], index=0,
                                     help="1 = Greedy (giống evaluate_model.py), 2-4 = Beam Search")
    use_norm_spacing = st.sidebar.checkbox("Chuẩn hóa dấu câu tiếng Anh (khớp SemEval)", value=False,
                                           help="Chỉ nên bật khi nhập câu tiếng Anh tự nhiên cho mô hình Seq2Seq")
else:
    num_beams = 1
    use_norm_spacing = False
    st.sidebar.caption("Kiến trúc XLM-R 2-Head giải mã trực tiếp bằng BIO + Sentiment Head (không dùng Beam Search).")


@st.cache_resource
def load_seq2seq_model(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSeq2SeqLM.from_pretrained(path).to(device)
    model.eval()
    return tokenizer, model, device


@st.cache_resource
def load_xlmr_model(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
    model = XLMRMultiTaskABSA.load_checkpoint(path, device=device)
    model.eval()
    return tokenizer, model, device


def run_inference(text, path, kind, beams=1, norm_en=False):
    if kind == "xlmr":
        tokenizer, model, device = load_xlmr_model(path)
        enc = tokenizer(text, max_length=128, padding="max_length", truncation=True,
                        return_offsets_mapping=True, return_tensors="pt")
        with torch.no_grad():
            out = model(input_ids=enc["input_ids"].to(device),
                        attention_mask=enc["attention_mask"].to(device))
        bio_preds = torch.argmax(out["bio_logits"], dim=-1).cpu()[0]
        sent_logits = out["sent_logits"].cpu()[0]
        null_pred = int(torch.argmax(out["null_logits"], dim=-1).cpu()[0].item())
        return decode_xlmr_prediction(text, enc["offset_mapping"][0], enc["attention_mask"][0],
                                      bio_preds, sent_logits, null_pred)
    else:
        tokenizer, model, device = load_seq2seq_model(path)
        inp_text = normalize_english_spacing(text) if norm_en else text.strip()
        inputs = tokenizer(inp_text, max_length=128, truncation=True, return_tensors="pt").to(device)
        gen_kwargs = dict(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                          max_length=64, num_beams=beams)
        if beams > 1:
            gen_kwargs["early_stopping"] = True
        with torch.no_grad():
            outputs = model.generate(**gen_kwargs)
        return tokenizer.decode(outputs[0], skip_special_tokens=True)


def highlight_aspects_html(sentence, pairs):
    """Tô màu khía cạnh không phân biệt hoa/thường và an toàn HTML (hỗ trợ EN/VI/ZH)."""
    explicit = {}
    for aspect, polarity in pairs:
        if aspect.lower() != "null" and aspect.strip():
            explicit[aspect.lower()] = polarity
    if not explicit:
        return html.escape(sentence)

    sorted_terms = sorted(explicit.keys(), key=len, reverse=True)
    pattern = re.compile(r"(?i)(" + "|".join(re.escape(t) for t in sorted_terms) + r")")
    parts = []
    last = 0
    for m in pattern.finditer(sentence):
        parts.append(html.escape(sentence[last:m.start()]))
        matched_text = m.group(0)
        pol = explicit[matched_text.lower()]
        color = "#28a745" if pol == "positive" else ("#dc3545" if pol == "negative" else "#e0a800")
        parts.append(
            f"<span style='background-color: {color}; color: white; padding: 2px 6px; "
            f"border-radius: 4px; font-weight: bold;'>{html.escape(matched_text)} ({pol})</span>"
        )
        last = m.end()
    parts.append(html.escape(sentence[last:]))
    return "".join(parts)


# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Trực Quan Hóa Dự Đoán (EN / VI / ZH)",
    "📊 Khám Phá Dữ Liệu Đa Miền",
    "📈 Chi Tiết Từng Mô Hình",
    "🏆 Bảng So Sánh Đa Mô Hình & Đa Ngôn Ngữ",
])

# TAB 1: LIVE INFERENCE
with tab1:
    st.subheader("Trích xuất Khía cạnh & Phân loại Cảm xúc theo thời gian thực (Tiếng Anh / Tiếng Việt / Tiếng Trung)")

    sample_sentences = [
        "🇻🇳 Đồ ăn ở đây rất ngon và tươi, nhưng nhân viên phục vụ quá chậm.",
        "🇻🇳 Phòng khách sạn sạch sẽ và vị trí thuận tiện, tuy nhiên giá hơi đắt.",
        "🇻🇳 Phòng ở mức cơ bản, không có gì quá nổi bật nhưng đủ dùng.",
        "🇻🇳 Thời lượng pin rất trâu và màn hình sắc nét, nhưng bàn phím hơi cứng.",
        "🇺🇸 The food was absolutely amazing, but the service was terrible and slow.",
        "🇺🇸 Rooms are on the basic side, but they have everything that you'd need.",
        "🇺🇸 Great battery life and clear screen, though the keyboard feels a bit cheap.",
        "🇨🇳 食物非常美味，但是服务太慢了。",
        "🇨🇳 酒店位置很方便，房间干净整洁，只是价格有点贵。",
        "🇨🇳 电池续航很棒，屏幕清晰，但键盘手感一般。",
    ]

    selected_sample = st.selectbox("Chọn câu ví dụ (EN / VI / ZH):", ["(Tự nhập câu đánh giá...)"] + sample_sentences)

    if selected_sample == "(Tự nhập câu đánh giá...)":
        user_input = st.text_area("Nhập văn bản đánh giá (Review):", "Đồ ăn ngon tuyệt vời, nhưng nhân viên phục vụ hơi chậm.")
    else:
        clean_sample = selected_sample.split(" ", 1)[1] if selected_sample[:2] in ("🇻🇳", "🇺🇸", "🇨🇳") else selected_sample
        user_input = st.text_area("Nhập văn bản đánh giá (Review):", clean_sample)

    compare_both = st.checkbox(
        "⚔️ So sánh song song 2 kiến trúc đa ngôn ngữ (XLM-R 2-Head vs mT5-Multi)",
        value=False,
        help="Chạy đồng thời cả XLM-R 2-Head và mT5-small Multilingual trên cùng câu vừa nhập"
    )

    if st.button("🚀 Phân Tích Quan Điểm", type="primary"):
        if not user_input.strip():
            st.warning("Vui lòng nhập văn bản cần phân tích!")
        elif compare_both and is_xlmr_ckpt("checkpoints/xlmr_multi_e8_s42/best_model") and is_seq2seq_ckpt("checkpoints/mt5_multi_wl_e6_s42/best_model"):
            with st.spinner("Đang suy luận song song bằng XLM-R 2-Head và mT5-Multi..."):
                pred_xlmr = run_inference(user_input, "checkpoints/xlmr_multi_e8_s42/best_model", "xlmr")
                pred_mt5 = run_inference(user_input, "checkpoints/mt5_multi_wl_e6_s42/best_model", "seq2seq",
                                         beams=num_beams, norm_en=use_norm_spacing)
            col_a, col_b = st.columns(2)
            for col, title, raw_p in [
                (col_a, "🏆 XLM-R 2-Head (Hard Parameter Sharing)", pred_xlmr),
                (col_b, "🌐 mT5-small Multilingual (Seq2Seq)", pred_mt5),
            ]:
                with col:
                    st.markdown(f"#### {title}")
                    st.info(f"`{raw_p}`")
                    ps = sorted(parse_uabsa_string(raw_p))
                    if not ps:
                        st.write("Không phát hiện khía cạnh mang cảm xúc (None).")
                    else:
                        st.markdown(
                            f"<div style='font-size: 16px; padding: 12px; border-left: 4px solid #007bff; "
                            f"background: #f8f9fa; color: #212529;'>{highlight_aspects_html(user_input, ps)}</div>",
                            unsafe_allow_html=True,
                        )
        else:
            with st.spinner(f"Đang suy luận bằng {selected_label}..."):
                raw_prediction = run_inference(user_input, model_path, model_kind,
                                               beams=num_beams, norm_en=use_norm_spacing)

            st.markdown("### Kết Quả Trích Xuất:")
            st.info(f"**Đầu ra chuẩn hóa (`{model_kind.upper()}`):** `{raw_prediction}`")

            pairs = sorted(parse_uabsa_string(raw_prediction))
            if not pairs:
                st.write("Không phát hiện khía cạnh nào mang cảm xúc trong câu.")
            else:
                cols = st.columns(min(len(pairs), 4))
                for idx, (aspect, polarity) in enumerate(pairs):
                    label_aspect = "KHÍA CẠNH ẨN (NULL)" if aspect == "null" else aspect.upper()
                    with cols[idx % len(cols)]:
                        if polarity == "positive":
                            st.success(f"**Khía cạnh:** {label_aspect}\n\n**Cảm xúc:** Tích cực 👍")
                        elif polarity == "negative":
                            st.error(f"**Khía cạnh:** {label_aspect}\n\n**Cảm xúc:** Tiêu cực 👎")
                        else:
                            st.warning(f"**Khía cạnh:** {label_aspect}\n\n**Cảm xúc:** Trung tính 😐")

                highlighted_html = highlight_aspects_html(user_input, pairs)
                st.markdown("### Trực quan hóa câu văn:")
                st.markdown(
                    f"<div style='font-size: 18px; padding: 15px; border-left: 5px solid #007bff; "
                    f"background: #f8f9fa; color: #212529;'>{highlighted_html}</div>",
                    unsafe_allow_html=True,
                )


# TAB 2: DATASET EXPLORER
with tab2:
    st.subheader("Khám Phá Dữ Liệu Đa Miền & Đa Ngôn Ngữ (M-ABSA Dataset)")

    col_domain, col_lang, col_split = st.columns(3)
    with col_domain:
        domain_raw = st.selectbox("Chọn tập/miền:", [
            "multilingual_en_vi_zh (Trộn EN + VI + ZH)",
            "multi_domain (EN: Hotel + Laptop + Restaurant)",
            "multi_domain_vi (VI: Hotel + Laptop + Restaurant)",
            "multi_domain_zh (ZH: Hotel + Laptop + Restaurant)",
            "restaurant", "hotel", "laptop", "phone", "food", "coursera", "sight",
        ])
        domain = domain_raw.split(" ")[0]
    with col_lang:
        lang = st.selectbox("Chọn ngôn ngữ (khi xem miền đơn):", ["en", "vi", "zh", "fr", "de", "es", "ja"])
    with col_split:
        split = st.selectbox("Chọn tập (Split):", ["train", "dev", "test"])

    try:
        file_path = resolve_data_path(domain, split=split, lang=lang)
        sents, labels = read_mabsa_file(file_path)
        st.write(f"📁 Tệp dữ liệu: `{file_path}`")

        total_sents = len(sents)
        total_triplets = sum(len(l) for l in labels)
        pol_counts = {"positive": 0, "negative": 0, "neutral": 0}
        aspect_list = []
        for l in labels:
            for tri in l:
                if len(tri) >= 3:
                    aspect_list.append(tri[0])
                    p = tri[2].lower()
                    if p in pol_counts:
                        pol_counts[p] += 1

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tổng số câu", f"{total_sents:,}")
        c2.metric("Tổng số nhãn bộ ba", f"{total_triplets:,}")
        c3.metric("Khía cạnh duy nhất", f"{len(set(a.lower() for a in aspect_list)):,}")
        c4.metric("Pos / Neg / Neu", f"{pol_counts['positive']} / {pol_counts['negative']} / {pol_counts['neutral']}")

        df_pol = pd.DataFrame(list(pol_counts.items()), columns=["Cảm xúc", "Số lượng"])
        fig_pie = px.pie(df_pol, values="Số lượng", names="Cảm xúc", color="Cảm xúc",
                         color_discrete_map={"positive": "#28a745", "negative": "#dc3545", "neutral": "#ffc107"},
                         title="Biểu đồ phân bố cảm xúc")
        st.plotly_chart(fig_pie, use_container_width=True)

        st.markdown("#### 10 mẫu câu đầu tiên:")
        samples_df = [{"STT": i + 1, "Câu đánh giá": sents[i], "Nhãn (Triplets)": str(labels[i])}
                      for i in range(min(10, len(sents)))]
        st.dataframe(pd.DataFrame(samples_df), use_container_width=True)
    except Exception as e:
        st.error(f"Không thể nạp dữ liệu cho tùy chọn này: {e}")


# TAB 3: SINGLE MODEL EVALUATION DETAIL
with tab3:
    st.subheader("📈 Chi Tiết Đánh Giá Từng Mô Hình (Đo lường trung thực từ results/)")

    res_dir = "results"
    avail_runs = sorted(
        f for f in os.listdir(res_dir) if f.endswith(".json") and f != "data_analysis.json"
    ) if os.path.isdir(res_dir) else []

    if not avail_runs:
        st.warning("Chưa tìm thấy tệp kết quả nào trong `results/`.")
    else:
        default_idx = avail_runs.index("xlmr_multi_on_en_test.json") if "xlmr_multi_on_en_test.json" in avail_runs else 0
        selected_file = st.selectbox("Chọn tệp kết quả kiểm thử:", avail_runs, index=default_idx)
        with open(os.path.join(res_dir, selected_file), "r", encoding="utf-8") as f:
            data = json.load(f)

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Micro F1-Score", f"{data.get('f1', 0):.2f}%")
        c2.metric("Macro F1-Score", f"{data.get('macro_f1', 0):.2f}%")
        c3.metric("Precision", f"{data.get('precision', 0):.2f}%")
        c4.metric("Recall", f"{data.get('recall', 0):.2f}%")
        c5.metric("Polarity Acc (Aspect đúng)", f"{data.get('polarity_acc_on_matched_aspects', 0):.2f}%")

        st.markdown("---")
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("#### 🎯 Hiệu năng theo lớp cảm xúc")
            per_class = data.get("per_class", {})
            class_rows = []
            for cls_name in ["positive", "negative", "neutral"]:
                c_stats = per_class.get(cls_name, {})
                class_rows.append({
                    "Lớp cảm xúc": cls_name.upper(),
                    "Precision (%)": f"{c_stats.get('precision', 0):.2f}",
                    "Recall (%)": f"{c_stats.get('recall', 0):.2f}",
                    "F1-Score (%)": f"{c_stats.get('f1', 0):.2f}",
                    "Gold": c_stats.get("n_gold", 0),
                    "Pred": c_stats.get("n_pred", 0),
                    "TP": c_stats.get("tp", 0),
                })
            st.dataframe(pd.DataFrame(class_rows), use_container_width=True)

        with col_right:
            st.markdown("#### 🏢 Hiệu năng phân rã theo miền")
            per_domain = data.get("per_domain", {})
            dom_rows = []
            for d_name, d_stats in per_domain.items():
                neu_f1 = d_stats.get("per_class", {}).get("neutral", {}).get("f1", 0)
                dom_rows.append({
                    "Miền": d_name.capitalize(),
                    "Số câu": d_stats.get("n_sentences", 0),
                    "Micro F1 (%)": f"{d_stats.get('f1', 0):.2f}",
                    "Macro F1 (%)": f"{d_stats.get('macro_f1', 0):.2f}",
                    "Neutral F1 (%)": f"{neu_f1:.2f}",
                })
            if dom_rows:
                st.dataframe(pd.DataFrame(dom_rows), use_container_width=True)

        conf_mat = data.get("polarity_confusion(gold->pred)", {})
        if conf_mat:
            st.markdown("#### 🔀 Ma trận nhầm lẫn cảm xúc (Gold ➔ Pred)")
            conf_df = pd.DataFrame(conf_mat).T
            conf_df.columns = [f"Pred: {c}" for c in conf_df.columns]
            conf_df.index = [f"Gold: {idx}" for idx in conf_df.index]
            st.dataframe(conf_df, use_container_width=True)

        tsv_path = os.path.join(res_dir, selected_file.replace(".json", "_predictions.tsv"))
        if os.path.exists(tsv_path):
            st.markdown("---")
            st.markdown("#### 🔬 Phân tích mẫu dự đoán thực tế")
            df_preds = pd.read_csv(tsv_path, sep="\t")
            pred_col = "prediction" if "prediction" in df_preds.columns else "pred"
            filter_opt = st.radio(
                "Bộ lọc:",
                ["Tất cả mẫu", "Chỉ các mẫu sai (Gold != Pred)",
                 "Các mẫu chứa Neutral trong Gold", "Các mẫu Neutral dự đoán đúng"],
                horizontal=True,
            )
            if filter_opt == "Chỉ các mẫu sai (Gold != Pred)":
                df_preds = df_preds[df_preds["gold"] != df_preds[pred_col]]
            elif filter_opt == "Các mẫu chứa Neutral trong Gold":
                df_preds = df_preds[df_preds["gold"].str.contains("neutral", na=False)]
            elif filter_opt == "Các mẫu Neutral dự đoán đúng":
                df_preds = df_preds[
                    df_preds["gold"].str.contains("neutral", na=False)
                    & df_preds[pred_col].str.contains("neutral", na=False)
                ]
            st.caption(f"Hiển thị {min(50, len(df_preds))} / {len(df_preds)} mẫu:")
            st.dataframe(df_preds.head(50), use_container_width=True)


# TAB 4: MULTI-MODEL & MULTILINGUAL COMPARISON BENCHMARK
with tab4:
    st.subheader("🏆 Bảng Tổng Hợp So Sánh Đa Mô Hình & Đa Ngôn Ngữ (Tập Test)")
    test_files = sorted(glob.glob(os.path.join("results", "*_test.json")))
    if not test_files:
        st.info("Chưa có file `*_test.json` trong thư mục `results/`.")
    else:
        rows = []
        for path in test_files:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
            name = os.path.basename(path).replace("_test.json", "")
            pc = d["per_class"]
            rows.append({
                "Thí nghiệm (Run)": name,
                "Micro-F1 (%)": d["f1"],
                "Macro-F1 (%)": d["macro_f1"],
                "Positive F1": pc["positive"]["f1"],
                "Negative F1": pc["negative"]["f1"],
                "Neutral F1": pc["neutral"]["f1"],
                "Aspect F1": d["aspect_only"]["f1"],
                "Polarity Acc (%)": d["polarity_acc_on_matched_aspects"],
            })
        df_all = pd.DataFrame(rows).sort_values("Micro-F1 (%)", ascending=False)
        st.dataframe(df_all, use_container_width=True)

        fig_cmp = px.bar(
            df_all,
            x="Thí nghiệm (Run)",
            y=["Micro-F1 (%)", "Macro-F1 (%)", "Neutral F1"],
            barmode="group",
            title="Đối sánh Micro-F1, Macro-F1 và Neutral F1 giữa tất cả các thí nghiệm",
        )
        st.plotly_chart(fig_cmp, use_container_width=True)
