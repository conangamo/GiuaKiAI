# 🎯 Phân Tích Quan Điểm Theo Khía Cạnh Đa Tác Vụ, Đa Miền & Đa Ngôn Ngữ (Multi-Task, Multi-Domain & Multilingual ABSA)

Hệ thống nghiên cứu và triển khai hoàn chỉnh bài toán **Unified Aspect-Based Sentiment Analysis (UABSA)** trên **3 miền** (`Hotel`, `Laptop`, `Restaurant`) $\times$ **3 ngôn ngữ** (`en`, `vi`, `zh`), đối sánh toàn diện giữa **Generative Seq2Seq** (`mT5-small`, `Flan-T5-small`, `BART-base`) và **Discriminative Encoder 2-Head Hard Parameter Sharing** (`xlm-roberta-base`).

---

## 🌟 Điểm Nổi Bật Của Đồ Án

1. **Đối sánh 2 trường phái kiến trúc Multi-Task ABSA:**
   - **Generative Seq2Seq (`src/train.py`):** Chia sẻ 100% tham số Encoder–Decoder (`mT5-small`, `Flan-T5-small`, `BART-base`) kèm **Token-level Weighted Cross-Entropy** khắc phục Neutral Collapse.
   - **Encoder 2-Head Hard Parameter Sharing (`src/model_xlmr.py`, `src/train_xlmr.py`):** Shared `xlm-roberta-base` + **Head 1 (BIO Aspect Extraction)** + **Head 2 (Weighted Sentiment)** + **Head phụ `NULL` (`[CLS]`)**, căn chỉnh span char-level đạt **97.46%** trên cả `en`, `vi`, `zh`.
2. **Dữ liệu Đa miền × Đa ngôn ngữ cân bằng 1 : 1 : 1:**
   - `data/multilingual_en_vi_zh`: **19,158 câu** (`11,339 train / 2,847 dev / 4,972 test`) phủ đều 9 tổ hợp (`Hotel / Laptop / Restaurant` $\times$ `en / vi / zh`).
3. **Cloud GPU Training 1-Click:**
   - [notebooks/train_final_cloud.ipynb](file:///f:/laptrinhPython/chuyenDe/github/ABSA/notebooks/train_final_cloud.ipynb) sẵn sàng chạy trên **Kaggle GPU P100 (16GB)** hoặc **Google Colab T4**.
4. **Giao diện Web UI tương tác 4 Tab ([app.py](file:///f:/laptrinhPython/chuyenDe/github/ABSA/app.py)):**
   - Live Demo 3 ngôn ngữ (`en / vi / zh`) hỗ trợ cả **XLM-R 2-Head** & **Seq2Seq**, Dataset Explorer, Phân tích chi tiết từng mô hình, và Bảng so sánh toàn bộ 16 thí nghiệm.

---

## 📊 Bảng Kết Quả Thực Nghiệm Chính (Tập Test — Đánh giá thống nhất bằng `src/metrics.py`)

### 1. So sánh 4 Kiến trúc trên Tiếng Anh Đa miền (1,660 câu — 2,185 cặp chuẩn)

| Mô hình / Cấu hình | Micro-F1 (%) | Macro-F1 (%) | Pos F1 | Neg F1 | Neutral F1 | Aspect F1 | Polarity Acc* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mT5-small` Baseline (CE chuẩn, 3 epoch) | 60.93 | 39.09 | 65.91 | 51.36 | 0.00 | 70.77 | 84.96% |
| `mT5-small` Baseline (CE chuẩn, 8 epoch) | 64.55 | 46.43 | 68.48 | 57.96 | 12.84 | 73.07 | 87.55% |
| `mT5-small` Weighted Loss `p=0.3` (8 epoch) | 64.61 | 52.23 | 68.84 | 57.35 | 30.51 | 73.05 | 87.72% |
| `Flan-T5-small` Weighted Loss `p=0.3` (8 epoch) | 68.25 | 56.23 | 72.16 | 61.81 | 34.73 | 75.32 | 89.71% |
| `BART-base` Weighted Loss `p=0.3` (8 epoch) | 72.11 | **60.59** | 75.77 | **66.47** | **39.53** | 77.99 | **91.89%** |
| **`XLM-R 2-Head` Multilingual (`en+vi+zh`)** | **72.25** | 58.61 | **76.96** | 63.79 | 35.09 | **78.02** | 91.63% |

### 2. Đối sánh Đa ngôn ngữ (`en` / `vi` / `zh`) & Chuyển giao Xuyên ngôn ngữ

| Mô hình / Chiến lược | Tập Test | Micro-F1 (%) | Macro-F1 (%) | Neutral F1 | Polarity Acc* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BART-base` Zero-shot (`en -> vi`) | `vi` (1,656) | 1.60 | 0.91 | 0.00 | 56.25% |
| `mT5-small` Zero-shot (`en -> vi`) | `vi` (1,656) | 16.56 | 12.38 | 3.48 | 75.47% |
| `mT5-small` Zero-shot (`en -> zh`) | `zh` (1,656) | 39.46 | 25.28 | 2.08 | 83.27% |
| `mT5-small` Monolingual (`train vi`) | `vi` (1,656) | 59.17 | 43.02 | 15.31 | 83.58% |
| `mT5-small` Multilingual (`en+vi+zh`) | `en` / `vi` / `zh` | 65.99 / 60.74 / 65.56 | 50.67 / 44.28 / 49.03 | 23.12 / 16.87 / 20.11 | 87.2% / 85.2% / 87.4% |
| **`XLM-R 2-Head` Multilingual (`en+vi+zh`)** | **`en` / `vi` / `zh`** | **72.25 / 66.57 / 69.28** | **58.61 / 53.59 / 54.04** | **35.09 / 32.00 / 27.71** | **91.6% / 90.3% / 91.1%** |

---

## 🚀 Hướng Dẫn Chạy Nhanh

```powershell
# 1. Cài đặt môi trường
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Chạy Giao diện Web UI 3 Ngôn ngữ (EN / VI / ZH)
.\.venv\Scripts\streamlit.exe run app.py

# 3. Kiểm thử nhanh 18 câu thực tế (EN / VI / ZH)
.\.venv\Scripts\python.exe src/smoke_test_multilingual.py

# 4. Sinh lại toàn bộ biểu đồ Cuối kỳ từ results/*.json
.\.venv\Scripts\python.exe docs/picture/generate_final_charts.py
```

### Tài liệu Báo cáo & Slide
* **Technical Report Cuối kỳ:** [docs/technical_report.md](file:///f:/laptrinhPython/chuyenDe/github/ABSA/docs/technical_report.md)
* **Slide Báo cáo Cuối kỳ:** [docs/slide_cuoi_ky.md](file:///f:/laptrinhPython/chuyenDe/github/ABSA/docs/slide_cuoi_ky.md)
* **Cloud Training Notebook (Kaggle/Colab):** [notebooks/train_final_cloud.ipynb](file:///f:/laptrinhPython/chuyenDe/github/ABSA/notebooks/train_final_cloud.ipynb)
