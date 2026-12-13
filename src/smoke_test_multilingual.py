"""
Kiểm thử toàn diện 2 mô hình Đa ngôn ngữ (mT5-small Seq2Seq vs XLM-RoBERTa 2-Head Hard Parameter Sharing)
trên 18 câu đánh giá thực tế phủ đều 3 ngôn ngữ (en, vi, zh) x 3 miền (hotel, laptop, restaurant)
và cả 4 loại tình huống: tích cực, tiêu cực, trung tính, khía cạnh ẩn NULL.
"""
import os
import sys
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import normalize_english_spacing  # noqa: E402
from dataset_xlmr import decode_xlmr_prediction  # noqa: E402
from model_xlmr import XLMRMultiTaskABSA  # noqa: E402
from metrics import parse_uabsa_string  # noqa: E402

TEST_CASES = [
    # --- English (en) ---
    ("en", "restaurant", "The food was absolutely amazing, but the service was terrible and slow."),
    ("en", "laptop", "Great battery life and clear screen, though the keyboard feels a bit cheap."),
    ("en", "hotel", "Rooms are on the basic side, but they have everything that you'd need."),
    ("en", "laptop", "Screen is average by 2017 standards."),
    ("en", "hotel", "I'd definitely stay there again."),
    ("en", "laptop", "No backlit keyboard."),
    # --- Vietnamese (vi) ---
    ("vi", "restaurant", "Đồ ăn ở đây rất ngon và tươi, nhưng nhân viên phục vụ quá chậm."),
    ("vi", "hotel", "Phòng khách sạn sạch sẽ và vị trí thuận tiện, tuy nhiên giá hơi đắt."),
    ("vi", "laptop", "Thời lượng pin rất trâu và màn hình sắc nét, nhưng bàn phím hơi cứng."),
    ("vi", "hotel", "Phòng ở mức cơ bản, không có gì quá nổi bật nhưng đủ dùng."),
    ("vi", "restaurant", "Chắc chắn sẽ quay lại lần sau!"),
    ("vi", "laptop", "Máy chạy mượt, quạt êm, đáng tiền."),
    # --- Chinese (zh) ---
    ("zh", "restaurant", "食物非常美味，但是服务太慢了。"),
    ("zh", "hotel", "酒店位置很方便，房间干净整洁，只是价格有点贵。"),
    ("zh", "laptop", "电池续航很棒，屏幕清晰，但键盘手感一般。"),
    ("zh", "hotel", "房间比较普通，但基本设施都有。"),
    ("zh", "restaurant", "下次一定会再来！"),
    ("zh", "laptop", "没有背光键盘。"),
]


@torch.no_grad()
def predict_mt5(model, tokenizer, device, lang, sent):
    inp = normalize_english_spacing(sent) if lang == "en" else sent.strip()
    enc = tokenizer(inp, max_length=128, truncation=True, return_tensors="pt").to(device)
    out = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                         max_length=64, num_beams=1)
    return tokenizer.decode(out[0], skip_special_tokens=True)


@torch.no_grad()
def predict_xlmr(model, tokenizer, device, sent):
    enc = tokenizer(sent, max_length=128, padding="max_length", truncation=True,
                    return_offsets_mapping=True, return_tensors="pt")
    ids = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)
    out = model(input_ids=ids, attention_mask=mask)
    bio_preds = torch.argmax(out["bio_logits"], dim=-1).cpu()[0]
    sent_logits = out["sent_logits"].cpu()[0]
    null_pred = int(torch.argmax(out["null_logits"], dim=-1).cpu()[0].item())
    offsets = enc["offset_mapping"][0]
    mask_cpu = enc["attention_mask"][0]
    return decode_xlmr_prediction(sent, offsets, mask_cpu, bio_preds, sent_logits, null_pred)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mt5_dir = "checkpoints/mt5_multi_wl_e6_s42/best_model"
    xlmr_dir = "checkpoints/xlmr_multi_e8_s42/best_model"

    print(f"=== Multilingual Smoke Test (18 sentences: en / vi / zh) | Device={device} ===\n")
    mt5_tok = AutoTokenizer.from_pretrained(mt5_dir)
    mt5_mod = AutoModelForSeq2SeqLM.from_pretrained(mt5_dir).to(device).eval()

    xlmr_tok = AutoTokenizer.from_pretrained(xlmr_dir, use_fast=True)
    xlmr_mod = XLMRMultiTaskABSA.load_checkpoint(xlmr_dir, device=device).eval()

    mt5_pol = {"positive": 0, "negative": 0, "neutral": 0}
    xlmr_pol = {"positive": 0, "negative": 0, "neutral": 0}

    for i, (lang, dom, sent) in enumerate(TEST_CASES, 1):
        p_mt5 = predict_mt5(mt5_mod, mt5_tok, device, lang, sent)
        p_xlmr = predict_xlmr(xlmr_mod, xlmr_tok, device, sent)
        for _, pol in parse_uabsa_string(p_mt5):
            if pol in mt5_pol:
                mt5_pol[pol] += 1
        for _, pol in parse_uabsa_string(p_xlmr):
            if pol in xlmr_pol:
                xlmr_pol[pol] += 1
        print(f"[{i:02d}] ({lang}/{dom:<10}) {sent}")
        print(f"     mT5-Multi  : {p_mt5}")
        print(f"     XLM-R 2Head: {p_xlmr}")

    print("\n" + "=" * 70)
    print("Phân bố nhãn trên 18 câu:")
    print(f"  mT5-Multi  : {mt5_pol}")
    print(f"  XLM-R 2Head: {xlmr_pol}")
    print("=" * 70)


if __name__ == "__main__":
    main()
