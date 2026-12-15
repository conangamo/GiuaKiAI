import os
import re
import time
import json
import html
from datetime import datetime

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

# -----------------------------------------------------------------------------
# CẤU HÌNH TRANG & GIAO DIỆN
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Multi-Domain & Multilingual ABSA",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .absa-box {
        font-size: 17px;
        line-height: 1.85;
        padding: 16px 18px;
        border-left: 5px solid #1976D2;
        border-radius: 8px;
        background-color: #f8f9fa;
        color: #1f2937;
        margin-top: 8px;
        margin-bottom: 12px;
    }
    .absa-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 6px;
        font-weight: 600;
        color: #ffffff;
        font-size: 0.92em;
        margin: 0 2px;
    }
    .null-pill {
        display: inline-block;
        margin-top: 10px;
        margin-right: 6px;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 600;
        color: #ffffff;
    }
    .latency-tag {
        font-size: 12.5px;
        color: #6b7280;
        margin-top: -6px;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)

HISTORY_FILE = os.path.join("results", "demo_history.json")
POL_COLORS = {"positive": "#2E7D32", "negative": "#C62828", "neutral": "#D97706"}
POL_LABELS_VI = {"positive": "Tích cực", "negative": "Tiêu cực", "neutral": "Trung tính"}


# -----------------------------------------------------------------------------
# LƯU & ĐỌC LỊCH SỬ CÁC CÂU ĐÃ NHẬP VÀO MODEL
# -----------------------------------------------------------------------------
def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def save_history(records):
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def append_history_entry(sentence, model_label, raw_output, pairs, latency_ms):
    records = load_history()
    pos_c = sum(1 for _, p in pairs if p == "positive")
    neg_c = sum(1 for _, p in pairs if p == "negative")
    neu_c = sum(1 for _, p in pairs if p == "neutral")
    entry = {
        "id": time.time_ns(),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sentence": sentence.strip(),
        "model": model_label,
        "prediction": raw_output,
        "n_aspects": len(pairs),
        "positive": pos_c,
        "negative": neg_c,
        "neutral": neu_c,
        "latency_ms": round(latency_ms, 1),
    }
    records.insert(0, entry)  # Mới nhất lên đầu
    save_history(records)
    return entry


# -----------------------------------------------------------------------------
# QUẢN LÝ & NẠP MÔ HÌNH (CHỈ GIỮ 4 MÔ HÌNH CỐT LÕI CỦA ĐỒ ÁN)
# -----------------------------------------------------------------------------
def is_seq2seq_ckpt(path):
    return os.path.isdir(path) and (
        os.path.exists(os.path.join(path, "model.safetensors")) or
        os.path.exists(os.path.join(path, "pytorch_model.bin"))
    )


def is_xlmr_ckpt(path):
    return os.path.isdir(path) and os.path.exists(os.path.join(path, "xlmr_absa.pt"))


def get_core_models():
    candidates = [
        ("XLM-R 2-Head Multilingual (EN / VI / ZH)", "checkpoints/xlmr_multi_e8_s42/best_model", "xlmr"),
        ("mT5-small Multilingual (EN / VI / ZH)", "checkpoints/mt5_multi_wl_e6_s42/best_model", "seq2seq"),
        ("BART-base English", "checkpoints/bart_base_wl_e8_s42/best_model", "seq2seq"),
        ("Flan-T5-small English", "checkpoints/flan_t5_small_wl_e8_s42/best_model", "seq2seq"),
    ]
    models = {}
    for label, path, kind in candidates:
        if (kind == "xlmr" and is_xlmr_ckpt(path)) or (kind == "seq2seq" and is_seq2seq_ckpt(path)):
            models[label] = (path, kind)
    if not models:
        models["google/mt5-small (Pre-trained)"] = ("google/mt5-small", "seq2seq")
    return models


@st.cache_resource(show_spinner=False)
def load_seq2seq_model(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSeq2SeqLM.from_pretrained(path).to(device)
    model.eval()
    return tokenizer, model, device


@st.cache_resource(show_spinner=False)
def load_xlmr_model(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
    model = XLMRMultiTaskABSA.load_checkpoint(path, device=device)
    model.eval()
    return tokenizer, model, device


def is_ascii_english(text):
    """Kiểm tra nhanh câu thuần ASCII (tiếng Anh) để tự chuẩn hóa dấu câu cho Seq2Seq."""
    return all(ord(ch) < 128 for ch in text)


def run_inference(text, path, kind):
    if kind == "xlmr":
        tokenizer, model, device = load_xlmr_model(path)
        t0 = time.perf_counter()
        enc = tokenizer(text, max_length=128, padding="max_length", truncation=True,
                        return_offsets_mapping=True, return_tensors="pt")
        with torch.no_grad():
            out = model(input_ids=enc["input_ids"].to(device),
                        attention_mask=enc["attention_mask"].to(device))
        bio_preds = torch.argmax(out["bio_logits"], dim=-1).cpu()[0]
        sent_logits = out["sent_logits"].cpu()[0]
        null_pred = int(torch.argmax(out["null_logits"], dim=-1).cpu()[0].item())
        raw = decode_xlmr_prediction(text, enc["offset_mapping"][0], enc["attention_mask"][0],
                                     bio_preds, sent_logits, null_pred)
        latency_ms = (time.perf_counter() - t0) * 1000.0
    else:
        tokenizer, model, device = load_seq2seq_model(path)
        t0 = time.perf_counter()
        inp_text = normalize_english_spacing(text) if is_ascii_english(text) else text.strip()
        inputs = tokenizer(inp_text, max_length=128, truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model.generate(input_ids=inputs["input_ids"],
                                     attention_mask=inputs["attention_mask"],
                                     max_length=64, num_beams=1)
        raw = tokenizer.decode(outputs[0], skip_special_tokens=True)
        latency_ms = (time.perf_counter() - t0) * 1000.0
    return raw, latency_ms


# -----------------------------------------------------------------------------
# HÀM HIỂN THỊ TRỰC QUAN HÓA CÂU & THẺ CẢM XÚC
# -----------------------------------------------------------------------------
def highlight_aspects_html(sentence, pairs):
    explicit = {}
    for aspect, polarity in pairs:
        if aspect.lower() != "null" and aspect.strip():
            explicit[aspect.lower()] = polarity
    if not explicit:
        return html.escape(sentence)

    sorted_terms = sorted(explicit.keys(), key=len, reverse=True)
    pattern = re.compile(r"(?i)(" + "|".join(re.escape(t) for t in sorted_terms) + r")")
    parts, last = [], 0
    for m in pattern.finditer(sentence):
        parts.append(html.escape(sentence[last:m.start()]))
        matched = m.group(0)
        pol = explicit[matched.lower()]
        color = POL_COLORS.get(pol, "#455A64")
        parts.append(f"<span class='absa-badge' style='background-color:{color};'>{html.escape(matched)} ({pol})</span>")
        last = m.end()
    parts.append(html.escape(sentence[last:]))
    return "".join(parts)


def render_null_badges_html(pairs):
    badges = []
    for aspect, pol in pairs:
        if aspect.lower() == "null":
            color = POL_COLORS.get(pol, "#455A64")
            badges.append(
                f"<span class='null-pill' style='background-color:{color};'>"
                f"Khía cạnh ẩn (NULL): {POL_LABELS_VI.get(pol, pol)} ({pol})</span>"
            )
    return "".join(badges)


def render_prediction_panel(sentence, raw_output, pairs, latency_ms, compact=False):
    st.markdown(f"<div class='latency-tag'>Thời gian suy luận: <b>{latency_ms:.1f} ms</b> &nbsp;|&nbsp; Đầu ra: <code>{html.escape(raw_output)}</code></div>",
                unsafe_allow_html=True)

    if not pairs:
        st.info("Không phát hiện khía cạnh nào mang sắc thái cảm xúc (None).")
        return

    highlighted = highlight_aspects_html(sentence, pairs)
    null_html = render_null_badges_html(pairs)
    st.markdown(
        f"<div class='absa-box'>{highlighted}"
        f"{'<div>' + null_html + '</div>' if null_html else ''}</div>",
        unsafe_allow_html=True,
    )

    if not compact:
        cols = st.columns(min(len(pairs), 4))
        for idx, (aspect, polarity) in enumerate(pairs):
            title = "KHÍA CẠNH ẨN (NULL)" if aspect == "null" else aspect.upper()
            text = f"**{title}**\n\n{POL_LABELS_VI.get(polarity, polarity)}"
            with cols[idx % len(cols)]:
                if polarity == "positive":
                    st.success(text)
                elif polarity == "negative":
                    st.error(text)
                else:
                    st.warning(text)


# -----------------------------------------------------------------------------
# HEADER & SIDEBAR
# -----------------------------------------------------------------------------
st.title("Phân Tích Quan Điểm Theo Khía Cạnh (ABSA)")

model_dict = get_core_models()

with st.sidebar:
    st.header("Thiết Lập")

    demo_mode = st.radio(
        "Chế độ:",
        ["Chạy 1 mô hình", "So sánh song song (XLM-R vs mT5)"],
        index=0,
    )

    if demo_mode == "Chạy 1 mô hình":
        selected_label = st.selectbox("Chọn mô hình:", list(model_dict.keys()), index=0)
        model_path, model_kind = model_dict[selected_label]
    else:
        selected_label = "XLM-R 2-Head vs mT5-Multi"
        model_path, model_kind = None, None

    st.markdown("---")
    hist_count = len(load_history())
    st.metric("Tổng câu đã lưu", hist_count)


# -----------------------------------------------------------------------------
# 4 TAB CHÍNH
# -----------------------------------------------------------------------------
tab_demo, tab_history, tab_bench, tab_data = st.tabs([
    "Phân Tích",
    f"Lịch Sử ({hist_count})",
    "Đánh Giá Thực Nghiệm",
    "Dữ Liệu",
])


# =============================================================================
# TAB 1: LIVE DEMO
# =============================================================================
with tab_demo:
    samples = {
        "(Tự nhập câu đánh giá...)": "",
        "VI - Nhà hàng (Trái chiều)": "Món ăn ngon xuất sắc nhưng phục vụ quá tệ và giá hơi chát.",
        "VI - Khách sạn (Đa khía cạnh)": "Phòng khách sạn sạch sẽ và vị trí thuận tiện, tuy nhiên giá hơi đắt.",
        "VI - Laptop (3 khía cạnh)": "Bàn phím gõ sướng tay, trackpad mượt, chỉ tiếc là không có đèn nền.",
        "VI - Trung tính (Neutral)": "Cơm tấm ở đây ăn cũng tạm được, không quá ngon cũng không dở.",
        "VI - Khía cạnh ẩn (NULL)": "Không có gì để chê cả, chắc chắn sẽ quay lại!",
        "EN - Contrastive": "The steak was overcooked and dry, yet the desserts and ambiance saved the night.",
        "EN - Laptop": "Battery lasts all day, keyboard is comfortable, though the fan gets loud under load.",
        "EN - Neutral": "Rooms are on the basic side, but they have everything that you'd need.",
        "ZH - Laptop": "电池续航很棒，屏幕清晰，但键盘手感一般。",
        "ZH - Restaurant": "菜很好吃，环境也不错，就是上菜太慢了。",
    }

    # Quản lý state ô nhập liệu & kết quả gần nhất (không bị mất khi chuyển tab)
    if "demo_input" not in st.session_state:
        st.session_state["demo_input"] = "Phòng khách sạn sạch sẽ và vị trí thuận tiện, tuy nhiên giá hơi đắt."

    def _on_sample_pick():
        picked_val = samples.get(st.session_state.get("sample_picker", ""), "")
        if picked_val:
            st.session_state["demo_input"] = picked_val

    st.selectbox(
        "Chọn câu mẫu:",
        list(samples.keys()),
        key="sample_picker",
        on_change=_on_sample_pick,
    )

    user_input = st.text_area(
        "Nhập câu đánh giá:",
        key="demo_input",
        height=95,
    )

    col_btn, col_auto = st.columns([1.5, 4])
    with col_btn:
        run_clicked = st.button("Phân Tích", type="primary", width="stretch")
    with col_auto:
        save_to_hist = st.checkbox("Lưu vào lịch sử", value=True)

    if run_clicked:
        cleaned = user_input.strip()
        if not cleaned:
            st.warning("Vui lòng nhập nội dung câu đánh giá.")
        else:
            if demo_mode == "So sánh song song (XLM-R vs mT5)":
                xlmr_p = "checkpoints/xlmr_multi_e8_s42/best_model"
                mt5_p = "checkpoints/mt5_multi_wl_e6_s42/best_model"
                if not (is_xlmr_ckpt(xlmr_p) and is_seq2seq_ckpt(mt5_p)):
                    st.error("Thiếu checkpoint `xlmr_multi_e8_s42` hoặc `mt5_multi_wl_e6_s42`.")
                else:
                    with st.spinner("Đang phân tích..."):
                        raw_x, ms_x = run_inference(cleaned, xlmr_p, "xlmr")
                        raw_m, ms_m = run_inference(cleaned, mt5_p, "seq2seq")
                    pairs_x = sorted(parse_uabsa_string(raw_x))
                    pairs_m = sorted(parse_uabsa_string(raw_m))

                    if save_to_hist:
                        append_history_entry(cleaned, "XLM-R 2-Head (Multi)", raw_x, pairs_x, ms_x)
                        append_history_entry(cleaned, "mT5-small (Multi)", raw_m, pairs_m, ms_m)

                    st.session_state["last_demo_result"] = {
                        "mode": "compare",
                        "sentence": cleaned,
                        "xlmr": (raw_x, pairs_x, ms_x),
                        "mt5": (raw_m, pairs_m, ms_m),
                    }
            else:
                with st.spinner("Đang phân tích..."):
                    raw_out, ms = run_inference(cleaned, model_path, model_kind)
                pairs = sorted(parse_uabsa_string(raw_out))
                if save_to_hist:
                    append_history_entry(cleaned, selected_label, raw_out, pairs, ms)

                st.session_state["last_demo_result"] = {
                    "mode": "single",
                    "sentence": cleaned,
                    "label": selected_label,
                    "result": (raw_out, pairs, ms),
                }

    last_res = st.session_state.get("last_demo_result")
    if last_res:
        st.markdown("---")
        if last_res["mode"] == "compare":
            raw_x, pairs_x, ms_x = last_res["xlmr"]
            raw_m, pairs_m, ms_m = last_res["mt5"]
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("#### XLM-R 2-Head (Hard Parameter Sharing)")
                render_prediction_panel(last_res["sentence"], raw_x, pairs_x, ms_x, compact=True)
            with c_right:
                st.markdown("#### mT5-small Multilingual (Seq2Seq)")
                render_prediction_panel(last_res["sentence"], raw_m, pairs_m, ms_m, compact=True)
        else:
            raw_out, pairs, ms = last_res["result"]
            st.markdown(f"#### Kết Quả ({last_res['label']})")
            render_prediction_panel(last_res["sentence"], raw_out, pairs, ms, compact=False)


# =============================================================================
# TAB 2: LỊCH SỬ TẤT CẢ CÁC CÂU ĐÃ NHẬP VÀO MODEL
# =============================================================================
with tab_history:
    st.subheader("Lịch Sử Các Câu Đã Nhập")
    records = load_history()

    if not records:
        st.info("Chưa có câu nào được lưu.")
    else:
        df_hist = pd.DataFrame(records)

        h1, h2, h3, h4, h5 = st.columns(5)
        h1.metric("Tổng lượt thử", len(df_hist))
        h2.metric("Positive", int(df_hist["positive"].sum()))
        h3.metric("Negative", int(df_hist["negative"].sum()))
        h4.metric("Neutral", int(df_hist["neutral"].sum()))
        h5.metric("Tốc độ TB", f"{df_hist['latency_ms'].mean():.1f} ms")

        f1, f2 = st.columns([2, 1.5])
        with f1:
            search_q = st.text_input("Tìm kiếm:", placeholder="Nhập từ khóa...")
        with f2:
            model_list = ["Tất cả mô hình"] + sorted(df_hist["model"].unique().tolist())
            model_filter = st.selectbox("Lọc theo mô hình:", model_list)

        df_view = df_hist.copy()
        if search_q.strip():
            q = search_q.strip().lower()
            df_view = df_view[
                df_view["sentence"].str.lower().str.contains(q, na=False)
                | df_view["prediction"].str.lower().str.contains(q, na=False)
            ]
        if model_filter != "Tất cả mô hình":
            df_view = df_view[df_view["model"] == model_filter]

        display_cols = ["timestamp", "sentence", "model", "prediction", "n_aspects", "latency_ms"]
        rename_map = {
            "timestamp": "Thời gian",
            "sentence": "Câu đã nhập",
            "model": "Mô hình",
            "prediction": "Kết quả trích xuất",
            "n_aspects": "Số khía cạnh",
            "latency_ms": "Thời gian (ms)",
        }
        st.dataframe(df_view[display_cols].rename(columns=rename_map), width="stretch", height=360)

        def _load_sentence_to_demo(sent_text):
            st.session_state["demo_input"] = sent_text
            st.session_state["sample_picker"] = "(Tự nhập câu đánh giá...)"

        rec_options = [
            f"[{r['timestamp']}] {r['sentence'][:75]}{'...' if len(r['sentence']) > 75 else ''}"
            for r in records
        ]
        col_pick_h, col_reuse, col_del_one = st.columns([3, 1.2, 1.2])
        with col_pick_h:
            chosen_idx = st.selectbox(
                "Chọn câu trong lịch sử:",
                range(len(records)),
                format_func=lambda i: rec_options[i],
            )
        with col_reuse:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            if st.button(
                "Nạp vào Phân Tích",
                width="stretch",
                on_click=_load_sentence_to_demo,
                args=(records[chosen_idx]["sentence"],),
            ):
                st.toast("Đã nạp câu vào Tab Phân Tích.")
        with col_del_one:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            if st.button("Xóa câu này", width="stretch"):
                remaining = [r for i, r in enumerate(records) if i != chosen_idx]
                save_history(remaining)
                st.rerun()

        col_dl1, col_dl2, col_del = st.columns([1.2, 1.2, 2])
        with col_dl1:
            csv_bytes = df_view[display_cols].to_csv(index=False).encode("utf-8-sig")
            st.download_button("Tải CSV", data=csv_bytes, file_name="absa_demo_history.csv",
                               mime="text/csv", width="stretch")
        with col_dl2:
            json_bytes = json.dumps(records, indent=2, ensure_ascii=False).encode("utf-8")
            st.download_button("Tải JSON", data=json_bytes, file_name="absa_demo_history.json",
                               mime="application/json", width="stretch")
        with col_del:
            with st.expander("Xóa hàng loạt"):
                if st.button("Xóa bản ghi mới nhất", width="stretch"):
                    save_history(records[1:])
                    st.rerun()
                if st.button("Xóa toàn bộ lịch sử", type="secondary", width="stretch"):
                    save_history([])
                    st.rerun()


# =============================================================================
# TAB 3: SO SÁNH & ĐÁNH GIÁ THỰC NGHIỆM (3 TRỤC + CHI TIẾT)
# =============================================================================
with tab_bench:
    st.subheader("Kết Quả Thực Nghiệm")

    def _load_test_json(run_name):
        p = os.path.join("results", f"{run_name}_test.json")
        if not os.path.exists(p):
            return None
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    axis = st.radio(
        "Chọn góc nhìn so sánh:",
        [
            "Trục 1: 4 Kiến trúc trên Tiếng Anh (EN)",
            "Trục 2: Đa ngôn ngữ (EN / VI / ZH) — XLM-R vs mT5",
            "Trục 3: Chuyển giao xuyên ngôn ngữ trên Tiếng Việt (VI)",
        ],
        horizontal=True,
    )

    if axis.startswith("Trục 1"):
        spec = [
            ("mT5-small (Baseline 3ep)", "legacy_baseline"),
            ("mT5-small (WL p=0.3, 8ep)", "wl_p03_e8_s42"),
            ("Flan-T5-small (77M)", "flan_t5_small_wl_e8_s42"),
            ("BART-base (139M)", "bart_base_wl_e8_s42"),
            ("XLM-R 2-Head (Multi)", "xlmr_multi_on_en"),
        ]
    elif axis.startswith("Trục 2"):
        spec = [
            ("mT5 Multi → EN", "mt5_multi_on_en"),
            ("XLM-R 2-Head → EN", "xlmr_multi_on_en"),
            ("mT5 Multi → VI", "mt5_multi_on_vi"),
            ("XLM-R 2-Head → VI", "xlmr_multi_on_vi"),
            ("mT5 Multi → ZH", "mt5_multi_on_zh"),
            ("XLM-R 2-Head → ZH", "xlmr_multi_on_zh"),
        ]
    else:
        spec = [
            ("BART Zero-shot (en→vi)", "bart_base_zeroshot_on_vi"),
            ("mT5 Zero-shot (en→vi)", "mt5_en_zeroshot_on_vi"),
            ("mT5 Monolingual (vi)", "mt5_vi_wl_e8_s42_on_vi"),
            ("mT5 Multilingual (en+vi+zh)", "mt5_multi_on_vi"),
            ("XLM-R 2-Head (en+vi+zh)", "xlmr_multi_on_vi"),
        ]

    rows = []
    for label, rname in spec:
        d = _load_test_json(rname)
        if not d:
            continue
        pc = d["per_class"]
        rows.append({
            "Cấu hình": label,
            "Micro-F1 (%)": d["f1"],
            "Macro-F1 (%)": d["macro_f1"],
            "Positive F1": pc["positive"]["f1"],
            "Negative F1": pc["negative"]["f1"],
            "Neutral F1": pc["neutral"]["f1"],
            "Aspect F1": d["aspect_only"]["f1"],
            "Polarity Acc (%)": d["polarity_acc_on_matched_aspects"],
        })

    if rows:
        df_axis = pd.DataFrame(rows)
        fig = px.bar(
            df_axis,
            x="Cấu hình",
            y=["Micro-F1 (%)", "Macro-F1 (%)", "Neutral F1"],
            barmode="group",
            text_auto=".1f",
            color_discrete_sequence=["#1976D2", "#2E7D32", "#F59E0B"],
        )
        fig.update_layout(yaxis_title="Điểm số (%)", xaxis_title="", legend_title="Chỉ số")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(df_axis, width="stretch")

    st.markdown("---")
    with st.expander("Xem chi tiết từng mô hình"):
        res_files = sorted(
            f for f in os.listdir("results") if f.endswith("_test.json")
        ) if os.path.isdir("results") else []
        if res_files:
            def_i = res_files.index("xlmr_multi_on_vi_test.json") if "xlmr_multi_on_vi_test.json" in res_files else 0
            chosen = st.selectbox("Chọn file đánh giá:", res_files, index=def_i)
            with open(os.path.join("results", chosen), "r", encoding="utf-8") as f:
                det = json.load(f)

            cl, cr = st.columns(2)
            with cl:
                st.markdown("**Theo lớp cảm xúc:**")
                c_rows = [
                    {"Lớp": c.upper(), "P (%)": det["per_class"][c]["precision"],
                     "R (%)": det["per_class"][c]["recall"], "F1 (%)": det["per_class"][c]["f1"],
                     "Gold": det["per_class"][c]["n_gold"], "Pred": det["per_class"][c]["n_pred"]}
                    for c in ("positive", "negative", "neutral")
                ]
                st.dataframe(pd.DataFrame(c_rows), width="stretch")
            with cr:
                st.markdown("**Theo từng miền:**")
                d_rows = [
                    {"Miền": k.capitalize(), "Câu": v["n_sentences"], "Micro-F1": v["f1"],
                     "Macro-F1": v["macro_f1"], "Neutral F1": v["per_class"]["neutral"]["f1"]}
                    for k, v in det.get("per_domain", {}).items()
                ]
                if d_rows:
                    st.dataframe(pd.DataFrame(d_rows), width="stretch")

            cm = det.get("polarity_confusion(gold->pred)", {})
            if cm:
                st.markdown("**Ma trận nhầm lẫn cảm xúc (Gold → Pred):**")
                cm_df = pd.DataFrame(cm).T
                cm_df.columns = [f"Pred: {c}" for c in cm_df.columns]
                cm_df.index = [f"Gold: {i}" for i in cm_df.index]
                st.dataframe(cm_df, width="stretch")

            tsv_p = os.path.join("results", chosen.replace(".json", "_predictions.tsv"))
            if os.path.exists(tsv_p):
                df_p = pd.read_csv(tsv_p, sep="\t")
                pcol = "prediction" if "prediction" in df_p.columns else "pred"
                flt = st.radio("Lọc mẫu:", ["Tất cả", "Mẫu sai (Gold ≠ Pred)", "Mẫu Neutral đúng"], horizontal=True)
                if flt == "Mẫu sai (Gold ≠ Pred)":
                    df_p = df_p[df_p["gold"] != df_p[pcol]]
                elif flt == "Mẫu Neutral đúng":
                    df_p = df_p[df_p["gold"].str.contains("neutral", na=False) & df_p[pcol].str.contains("neutral", na=False)]
                st.dataframe(df_p.head(40), width="stretch")


# =============================================================================
# TAB 4: KHÁM PHÁ DỮ LIỆU ĐA NGÔN NGỮ
# =============================================================================
with tab_data:
    st.subheader("Tập Dữ Liệu Đa Miền & Đa Ngôn Ngữ")

    col_ds, col_sp = st.columns(2)
    with col_ds:
        ds_map = {
            "Đa ngôn ngữ (EN + VI + ZH)": "multilingual_en_vi_zh",
            "Tiếng Anh (EN)": "multi_domain",
            "Tiếng Việt (VI)": "multi_domain_vi",
            "Tiếng Trung (ZH)": "multi_domain_zh",
        }
        ds_label = st.selectbox("Chọn tập dữ liệu:", list(ds_map.keys()))
        ds_key = ds_map[ds_label]
    with col_sp:
        sp = st.selectbox("Chọn phân chia (Split):", ["train", "dev", "test"])

    try:
        fpath = resolve_data_path(ds_key, split=sp, lang="en")
        sents, labels = read_mabsa_file(fpath)

        pol_counts = {"positive": 0, "negative": 0, "neutral": 0}
        uniq_aspects = set()
        null_cnt = 0
        for lab in labels:
            for t in lab:
                if len(t) >= 3:
                    a, p = str(t[0]).strip(), str(t[2]).strip().lower()
                    uniq_aspects.add(a.lower())
                    if a.upper() == "NULL":
                        null_cnt += 1
                    if p in pol_counts:
                        pol_counts[p] += 1

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tổng số câu", f"{len(sents):,}")
        m2.metric("Tổng nhãn bộ ba", f"{sum(pol_counts.values()):,}")
        m3.metric("Khía cạnh duy nhất", f"{len(uniq_aspects):,}")
        m4.metric("Khía cạnh ẩn (NULL)", f"{null_cnt:,}")

        c_chart, c_tbl = st.columns([1.2, 2.3])
        with c_chart:
            df_p = pd.DataFrame(list(pol_counts.items()), columns=["Cảm xúc", "Số lượng"])
            fig_d = px.pie(df_p, values="Số lượng", names="Cảm xúc", hole=0.45, color="Cảm xúc",
                           color_discrete_map=POL_COLORS, title="Phân bố cảm xúc")
            st.plotly_chart(fig_d, width="stretch")
        with c_tbl:
            kw = st.text_input("Lọc mẫu câu theo từ khóa:", placeholder="vd: phòng, battery, 房间...")
            rows_s = []
            for idx, (s, l) in enumerate(zip(sents, labels), 1):
                if kw.strip() and kw.strip().lower() not in s.lower():
                    continue
                rows_s.append({"#": idx, "Câu đánh giá": s, "Nhãn (Triplets)": str(l)})
                if len(rows_s) >= 25:
                    break
            st.dataframe(pd.DataFrame(rows_s), width="stretch", height=340)
    except Exception as e:
        st.error(f"Không thể nạp dữ liệu: {e}")
