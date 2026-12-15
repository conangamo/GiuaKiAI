"""
Dataset cho kiến trúc XLM-RoBERTa 2-Head Hard Parameter Sharing (BIO + Sentiment + NULL).
Hỗ trợ đồng nhất cho tiếng Anh (en), tiếng Việt (vi) và tiếng Trung (zh, không có khoảng trắng)
nhờ căn chỉnh trực tiếp theo char-level offset_mapping của fast tokenizer.
"""
import os
import re
import sys
import torch
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import read_mabsa_file, read_domain_tags, resolve_data_path, format_target  # noqa: E402
from metrics import POLARITIES  # noqa: E402

BIO2ID = {"O": 0, "B-ASP": 1, "I-ASP": 2}
ID2BIO = {v: k for k, v in BIO2ID.items()}
POL2ID = {p: i for i, p in enumerate(POLARITIES)}  # positive=0, negative=1, neutral=2
ID2POL = {i: p for i, p in enumerate(POLARITIES)}
# NULL head: 0 = không có NULL, 1 = positive, 2 = negative, 3 = neutral
NULL_POL2ID = {"none": 0, "positive": 1, "negative": 2, "neutral": 3}
ID2NULL_POL = {v: k for k, v in NULL_POL2ID.items()}


def find_aspect_char_spans(sentence, triplets):
    """
    Tìm vị trí (char_start, char_end, polarity_id) của các khía cạnh hiện trong câu,
    và nhãn NULL cấp câu (nếu có). Tránh chồng lấp span.
    """
    sent_lower = sentence.lower()
    explicit_pairs = []
    seen_exp = set()
    null_pol_id = 0  # 0 = không có NULL

    for tri in triplets:
        if len(tri) < 3:
            continue
        asp, pol = str(tri[0]).strip(), str(tri[2]).strip().lower()
        if pol not in POL2ID:
            continue
        if asp.upper() == "NULL":
            if null_pol_id == 0:
                null_pol_id = NULL_POL2ID[pol]
            continue
        key = (asp.lower(), pol)
        if key not in seen_exp:
            seen_exp.add(key)
            explicit_pairs.append((asp, POL2ID[pol]))

    # Sắp xếp khía cạnh dài trước để ưu tiên khớp cụm từ dài chính xác
    explicit_pairs.sort(key=lambda x: len(x[0]), reverse=True)
    occupied = [False] * len(sentence)
    spans = []

    for asp, pid in explicit_pairs:
        asp_l = asp.lower()
        start_search = 0
        found = False
        while True:
            idx = sent_lower.find(asp_l, start_search)
            if idx == -1:
                break
            end = idx + len(asp_l)
            if not any(occupied[idx:end]):
                for k in range(idx, end):
                    occupied[k] = True
                spans.append((idx, end, pid))
                found = True
                break
            start_search = idx + 1
        if not found:
            # Thử khớp bỏ khoảng trắng thừa (hữu ích cho tiếng Anh tokenized hoặc tiếng Trung)
            compact = re.sub(r"\s+", r"\\s*", re.escape(asp_l))
            m = re.search(compact, sent_lower)
            if m and not any(occupied[m.start():m.end()]):
                for k in range(m.start(), m.end()):
                    occupied[k] = True
                spans.append((m.start(), m.end(), pid))

    spans.sort(key=lambda x: x[0])
    return spans, null_pol_id


class XLMRABSADataset(Dataset):
    def __init__(self, tokenizer, data_dir, split="train", lang="en", max_len=128):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.file_path = resolve_data_path(data_dir=data_dir, split=split, lang=lang)
        self.sentences, self.raw_labels = read_mabsa_file(self.file_path)
        self.domains = read_domain_tags(self.file_path, len(self.sentences))

        self.examples = []
        self.n_aligned_spans = 0
        self.n_total_explicit = 0
        self._build()

    def _build(self):
        for sent, triplets in zip(self.sentences, self.raw_labels):
            enc = self.tokenizer(
                sent,
                max_length=self.max_len,
                padding="max_length",
                truncation=True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].squeeze(0)
            attention_mask = enc["attention_mask"].squeeze(0)
            offsets = enc["offset_mapping"].squeeze(0).tolist()

            bio_labels = [-100] * self.max_len
            sent_labels = [-100] * self.max_len

            # Đánh dấu các token thực (không phải special token/pad) là O = 0
            for idx, (cs, ce) in enumerate(offsets):
                if attention_mask[idx].item() == 1 and ce > cs:
                    bio_labels[idx] = BIO2ID["O"]

            spans, null_pol_id = find_aspect_char_spans(sent, triplets)
            n_exp = len({(str(t[0]).strip().lower(), str(t[2]).strip().lower())
                         for t in triplets if len(t) >= 3 and str(t[0]).strip().upper() != "NULL"
                         and str(t[2]).strip().lower() in POL2ID})
            self.n_total_explicit += n_exp

            for cs, ce, pid in spans:
                tok_indices = [
                    idx for idx, (ts, te) in enumerate(offsets)
                    if attention_mask[idx].item() == 1 and te > ts and not (te <= cs or ts >= ce)
                ]
                if not tok_indices:
                    continue
                self.n_aligned_spans += 1
                for j, tidx in enumerate(tok_indices):
                    bio_labels[tidx] = BIO2ID["B-ASP"] if j == 0 else BIO2ID["I-ASP"]
                    sent_labels[tidx] = pid

            self.examples.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "bio_labels": torch.tensor(bio_labels, dtype=torch.long),
                "sent_labels": torch.tensor(sent_labels, dtype=torch.long),
                "null_label": torch.tensor(null_pol_id, dtype=torch.long),
                "offsets": torch.tensor(offsets, dtype=torch.long),
                "raw_sentence": sent,
                "raw_target": format_target(triplets, task="uabsa"),
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        item = dict(self.examples[index])
        item["domain"] = self.domains[index] if self.domains else "all"
        return item


def decode_xlmr_prediction(sentence, offsets, attention_mask, bio_preds, sent_logits, null_pred):
    """
    Giải mã đầu ra 2-Head (+ NULL head) thành chuỗi UABSA chuẩn: '(aspect, polarity); ...'
    để chấm điểm bằng chính src/metrics.py (so sánh công bằng 100% với mT5).

    Tích hợp 3 quy tắc hậu xử lý BIO thông minh (thay thế nhẹ cho ràng buộc chuyển trạng thái CRF):
      1. Nối cầu 1-token bị gãy (B/I -> O -> I thành B/I -> I -> I) giúp khôi phục cụm danh từ ghép
         như 'Phòng khách sạn'.
      2. Tuân thủ BIO chặt: chỉ bắt đầu span mới từ B-ASP (loại bỏ hoàn toàn I-ASP đứng lẻ).
      3. Hoàn thiện subword bị cắt dở trong cùng một từ Latin/Việt (không gộp ký tự CJK).
    """
    bio = [int(x) for x in bio_preds]
    seq_len = len(bio)

    # 1. Nối cầu 1-token O nằm giữa B/I và I trong cùng cụm từ
    for k in range(seq_len - 2):
        if bio[k] in (BIO2ID["B-ASP"], BIO2ID["I-ASP"]) and bio[k + 1] == BIO2ID["O"] and bio[k + 2] == BIO2ID["I-ASP"]:
            if int(attention_mask[k + 1]) == 1 and int(offsets[k + 1][1]) > int(offsets[k + 1][0]):
                bio[k + 1] = BIO2ID["I-ASP"]

    pairs = []
    seen = set()
    i = 0

    while i < seq_len:
        cs, ce = int(offsets[i][0]), int(offsets[i][1])
        if int(attention_mask[i]) == 0 or ce <= cs:
            i += 1
            continue
        # 2. Chỉ bắt đầu span từ B-ASP (loại bỏ I-ASP đứng lẻ sau O)
        if bio[i] == BIO2ID["B-ASP"]:
            start_char = cs
            end_char = ce
            span_logits = [sent_logits[i]]
            j = i + 1
            while j < seq_len:
                jcs, jce = int(offsets[j][0]), int(offsets[j][1])
                if int(attention_mask[j]) == 0 or jce <= jcs:
                    break
                if bio[j] == BIO2ID["I-ASP"]:
                    end_char = jce
                    span_logits.append(sent_logits[j])
                    j += 1
                elif jcs == end_char and jcs < len(sentence) and ord(sentence[jcs]) < 0x4E00 and sentence[jcs].isalnum():
                    # 3. Hoàn thiện subword bị cắt dở trong cùng 1 từ Latin/Việt
                    end_char = jce
                    span_logits.append(sent_logits[j])
                    j += 1
                else:
                    break
            aspect_text = sentence[start_char:end_char].strip()
            if aspect_text:
                avg_logits = torch.stack(span_logits, dim=0).mean(dim=0)
                pol = ID2POL[int(torch.argmax(avg_logits).item())]
                key = (aspect_text.lower(), pol)
                if key not in seen:
                    seen.add(key)
                    pairs.append(f"({aspect_text}, {pol})")
            i = j
        else:
            i += 1

    if int(null_pred) > 0:
        pol = ID2NULL_POL[int(null_pred)]
        key = ("null", pol)
        if key not in seen:
            seen.add(key)
            pairs.append(f"(NULL, {pol})")

    return "; ".join(pairs) if pairs else "None"
