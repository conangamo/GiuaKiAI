# BÁO CÁO KỸ THUẬT CUỐI KỲ (TECHNICAL REPORT)
## PHÂN TÍCH QUAN ĐIỂM THEO KHÍA CẠNH ĐA TÁC VỤ, ĐA MIỀN & ĐA NGÔN NGỮ (MULTI-TASK, MULTI-DOMAIN & MULTILINGUAL ABSA)

**Bài toán:** Unified Aspect-Based Sentiment Analysis (UABSA) — Trích xuất đồng thời Khía cạnh (Aspect Extraction - AE) và Phân loại Cảm xúc (Aspect Sentiment Classification - ASC).  
**Phạm vi dữ liệu:** 3 miền (`Hotel`, `Laptop`, `Restaurant`) $\times$ 3 ngôn ngữ đại diện cho 3 hệ chữ viết (`en`, `vi`, `zh`).  
**Kiến trúc đối chuẩn:** `google/mt5-small`, `google/flan-t5-small`, `facebook/bart-base` (Generative Seq2Seq) và `xlm-roberta-base` (2-Head Hard Parameter Sharing + NULL Head).

---

## CHƯƠNG 1: ĐẶT VẤN ĐỀ & MỤC TIÊU NGHIÊN CỨU

1. **Bản chất bài toán:** Khác với phân loại cảm xúc cấp câu (Sentence-level Sentiment Analysis) vốn chỉ gán 1 nhãn chung cho cả nhận xét, bài toán **ABSA** yêu cầu mô hình đồng thời:
   * Định vị chính xác từng thực thể/khía cạnh trong câu (bao gồm cả khía cạnh ẩn `NULL` chiếm ~22.5% dữ liệu).
   * Phân loại sắc thái cảm xúc (`positive`, `negative`, `neutral`) gắn liền với chính khía cạnh đó.
2. **Bốn thách thức kỹ thuật cốt lõi được giải quyết trong đồ án:**
   * **Đa tác vụ (Multi-Task Learning):** Giải quyết đồng thời AE và ASC trong một mô hình thống nhất, tránh lan truyền lỗi (error propagation).
   * **Đa miền (Multi-Domain Adaptation):** Thích ứng đồng thời trên 3 miền có từ vựng khác biệt hoàn toàn (`Hotel`, `Laptop`, `Restaurant`).
   * **Mất cân bằng nhãn sâu sắc (Severe Class Imbalance):** Lớp `Neutral` chỉ chiếm ~4.3%–4.6%, khiến mô hình huấn luyện bằng Cross-Entropy thông thường bị hiện tượng **Neutral Collapse** (Recall Neutral = `0.00%`).
   * **Đa ngôn ngữ xuyên hệ chữ viết (Cross-script Multilingual ABSA):** Mở rộng trọn vẹn hệ thống sang 3 ngôn ngữ có cấu trúc hình thái hoàn toàn khác nhau: **Tiếng Anh (`en`)**, **Tiếng Việt (`vi` — Latin có thanh điệu, từ ghép)**, và **Tiếng Trung (`zh` — chữ tượng hình không có khoảng trắng tách từ)**.

---

## CHƯƠNG 2: DỮ LIỆU ĐA MIỀN & ĐA NGÔN NGỮ

Dữ liệu được tổng hợp từ bộ chuẩn quốc tế **M-ABSA / SemEval** thông qua script `src/build_multi_domain.py`:
* **Quy trình trộn chuẩn hóa:** Trộn riêng biệt theo từng split (`train`, `dev`, `test`) để tránh rò rỉ dữ liệu, lọc sạch nhãn `conflict`, xáo trộn ngẫu nhiên với `seed = 42`, xuất kèm siêu dữ liệu `{split}_domains.txt` và `{split}_langs.txt` để đánh giá phân rã.
* **Tỷ lệ cân bằng tuyệt đối:** $1 : 1 : 1$ giữa 3 miền (`Hotel : Laptop : Restaurant`) và $1 : 1 : 1$ giữa 3 ngôn ngữ (`en : vi : zh`).

| Tập dữ liệu | Ngôn ngữ | Train (câu) | Dev (câu) | Test (câu) | Tổng câu | Phân bố nhãn bộ ba (Pos / Neg / Neu) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `data/multi_domain` | `en` | 3,783 | 950 | 1,660 | **6,393** | 6,580 / 2,250 / 379 *(Neutral ~4.1%)* |
| `data/multi_domain_vi` | `vi` | 3,778 | 950 | 1,656 | **6,384** | 6,560 / 2,250 / 379 *(Neutral ~4.1%)* |
| `data/multi_domain_zh` | `zh` | 3,778 | 947 | 1,656 | **6,381** | 6,563 / 2,248 / 378 *(Neutral ~4.1%)* |
| **`data/multilingual_en_vi_zh`** | **`en+vi+zh`** | **11,339** | **2,847** | **4,972** | **19,158** | **19,703 / 6,748 / 1,136** *(9 tổ hợp)* |

---

## CHƯƠNG 3: PHƯƠNG PHÁP & HAI TRƯỜNG PHÁI KIẾN TRÚC

### 3.1. Trường phái 1 — Generative Seq2Seq (Full Parameter Sharing)
* **Các mô hình thử nghiệm:** `google/mt5-small` (300M, đa ngôn ngữ), `google/flan-t5-small` (77M, đơn ngữ Anh), `facebook/bart-base` (139M, đơn ngữ Anh).
* **Định dạng đầu ra thống nhất:** `(aspect_1, polarity_1); (aspect_2, polarity_2)` hoặc `(NULL, polarity)`.
* **Xử lý mất cân bằng nhãn — Token-level Weighted Cross-Entropy (`src/train.py`):**
  * Gán trọng số lớp $w_c = (N_{\max} / N_c)^{\alpha}$ ($\alpha = 0.3 \Rightarrow w_{\text{pos}} = 1.00, w_{\text{neg}} = 1.33, w_{\text{neu}} = 2.26$) **chỉ tác động lên các token đặc trưng của nhãn cảm xúc** trong từ điển (`▁positive / ▁negative / ▁neutral` hoặc `Ġpositive / Ġnegative / Ġneutral`), giữ nguyên trọng số $1.0$ cho các token văn bản khía cạnh.

### 3.2. Trường phái 2 — Discriminative Encoder 2-Head (Hard Parameter Sharing)
* **Mô hình đề xuất (`src/model_xlmr.py`, `src/dataset_xlmr.py`):** Sử dụng `xlm-roberta-base` (~278M) làm Shared Encoder duy nhất và phân nhánh 3 đầu ra song song:
  1. **Head 1 — Aspect Extraction (`bio_head`):** Phân loại token theo lược đồ **BIO** (`O`, `B-ASP`, `I-ASP`). Căn chỉnh vị trí span bằng **char-level `offset_mapping`** của fast tokenizer (đạt tỷ lệ căn chỉnh **97.46%** trên cả `en`, `vi`, và `zh` không có khoảng trắng!).
  2. **Head 2 — Aspect Sentiment Classification (`sent_head`):** Phân loại cảm xúc 3 lớp có trọng số (`[1.00, 1.36, 2.22]`) trên các token thuộc khía cạnh. Khi suy luận, trung bình hóa logits trên toàn bộ span khía cạnh vừa tách được.
  3. **Head phụ — Implicit `NULL` Aspect (`null_head`):** Phân loại 4 lớp (`none`, `positive`, `negative`, `neutral`) trên vector `[CLS]` để xử lý công bằng ~22.5% mẫu khía cạnh ẩn.
* **Hàm mất mát đa tác vụ kết hợp:**
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BIO}} + \lambda_{\text{sent}} \cdot \mathcal{L}_{\text{sent}}^{\text{weighted}} + \lambda_{\text{null}} \cdot \mathcal{L}_{\text{null}}^{\text{weighted}} \quad (\lambda_{\text{sent}} = 1.0,\; \lambda_{\text{null}} = 0.5)$$

---

## CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM & 3 TRỤC SO SÁNH TOÀN DIỆN

Toàn bộ các mô hình (cả Seq2Seq lẫn XLM-R 2-Head) đều được giải mã về cùng chuỗi chuẩn UABSA và đánh giá bằng **cùng một bộ thước đo Exact-Match (`src/metrics.py`)** trên toàn bộ tập Test của từng ngôn ngữ.

### 4.1. Trục 1 — So sánh 4 Kiến trúc trên Tiếng Anh Đa miền (Test: 1,660 câu, 2,185 cặp chuẩn)
![So sánh 4 kiến trúc trên Tiếng Anh](picture/final_1_en_models_comparison.png)

| Mô hình / Cấu hình | Micro-F1 (%) | Macro-F1 (%) | Pos F1 | Neg F1 | Neutral F1 | Aspect F1 | Polarity Acc* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mT5-small` Baseline (CE chuẩn, 3 epoch) | 60.93 | 39.09 | 65.91 | 51.36 | 0.00 | 70.77 | 84.96% |
| `mT5-small` Baseline (CE chuẩn, 8 epoch) | 64.55 | 46.43 | 68.48 | 57.96 | 12.84 | 73.07 | 87.55% |
| `mT5-small` Weighted Loss `p=0.3` (8 epoch) | 64.61 | 52.23 | 68.84 | 57.35 | 30.51 | 73.05 | 87.72% |
| `Flan-T5-small` Weighted Loss `p=0.3` (8 epoch) | 68.25 | 56.23 | 72.16 | 61.81 | 34.73 | 75.32 | 89.71% |
| `BART-base` Weighted Loss `p=0.3` (8 epoch) | 72.11 | **60.59** | 75.77 | **66.47** | **39.53** | 77.99 | **91.89%** |
| **`XLM-R 2-Head` Multilingual (`en+vi+zh`)** | **72.25** | 58.61 | **76.96** | 63.79 | 35.09 | **78.02** | 91.63% |

### 4.2. Trục 2 — Đối sánh Đa ngôn ngữ (`en` / `vi` / `zh`): `mT5-small` (Seq2Seq) vs `XLM-R 2-Head` (Hard Parameter Sharing)
![So sánh mT5 vs XLM-R trên 3 ngôn ngữ](picture/final_2_multilingual_seq2seq_vs_xlmr.png)

| Ngôn ngữ (Tập Test) | Mô hình Đa ngôn ngữ | Micro-F1 (%) | Macro-F1 (%) | Neutral F1 | Aspect F1 | Polarity Acc* | Explicit F1 | NULL F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tiếng Anh (`en`, 1,660)** | `mT5-small` Multi | 65.99 | 50.67 | 23.12 | 74.99 | 87.20% | 66.74 | 63.29 |
| **Tiếng Anh (`en`, 1,660)** | **`XLM-R 2-Head` Multi** | **72.25** *(+6.26)* | **58.61** *(+7.94)* | **35.09** | **78.02** | **91.63%** | **73.03** | **69.56** |
| **Tiếng Việt (`vi`, 1,656)** | `mT5-small` Multi | 60.74 | 44.28 | 16.87 | 70.50 | 85.19% | 61.02 | 59.87 |
| **Tiếng Việt (`vi`, 1,656)** | **`XLM-R 2-Head` Multi** | **66.57** *(+5.83)* | **53.59** *(+9.31)* | **32.00** | **72.86** | **90.25%** | **66.30** | **67.34** |
| **Tiếng Trung (`zh`, 1,656)** | `mT5-small` Multi | 65.56 | 49.03 | 20.11 | 74.51 | 87.35% | 66.53 | 61.86 |
| **Tiếng Trung (`zh`, 1,656)** | **`XLM-R 2-Head` Multi** | **69.28** *(+3.72)* | **54.04** *(+5.01)* | **27.71** | **75.29** | **91.05%** | **69.60** | **68.18** |

### 4.3. Trục 3 — Phân tích Chuyển giao Xuyên ngôn ngữ (Cross-lingual Transfer) trên Tiếng Việt (`vi`) & Tiếng Trung (`zh`)
![Chuyển giao xuyên ngôn ngữ trên Tiếng Việt](picture/final_3_crosslingual_transfer_vi.png)

| Chiến lược huấn luyện | Đánh giá trên | Micro-F1 (%) | Macro-F1 (%) | Neutral F1 | Polarity Acc* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BART-base` Zero-shot (Train `en` $\rightarrow$ Test `vi`) | `vi` | **1.60** *(Sụp đổ)* | 0.91 | 0.00 | 56.25% |
| `mT5-small` Zero-shot (Train `en` $\rightarrow$ Test `vi`) | `vi` | 16.56 | 12.38 | 3.48 | 75.47% |
| `mT5-small` Zero-shot (Train `en` $\rightarrow$ Test `zh`) | `zh` | 39.46 | 25.28 | 2.08 | 83.27% |
| `mT5-small` Monolingual (Train `vi` $\rightarrow$ Test `vi`) | `vi` | 59.17 | 43.02 | 15.31 | 83.58% |
| `mT5-small` Multilingual Joint (Train `en+vi+zh`) | `vi` | **60.74** *(+1.57)* | **44.28** *(+1.26)* | 16.87 | 85.19% |
| **`XLM-R 2-Head` Multilingual Joint (Train `en+vi+zh`)** | **`vi`** | **66.57** | **53.59** | **32.00** | **90.25%** |

### 4.4. Phân tích Chiều sâu: Khía cạnh Hiện vs Khía cạnh Ẩn (`NULL`) & Phân rã theo Miền
![Explicit vs NULL và Phân rã theo miền trên Tiếng Việt](picture/final_4_explicit_null_and_domains.png)

* **Phát hiện 1 — `XLM-R 2-Head` vượt trội toàn diện trên cả 3 ngôn ngữ và cả khía cạnh ẩn `NULL`:** Không chỉ dẫn đầu trên khía cạnh hiện nhờ gán nhãn trực tiếp trên vị trí từ (không bị lỗi sinh sai chính tả/tự bịa từ như Seq2Seq), nhánh `NULL` gắn trên vector `[CLS]` của `XLM-R` còn đạt **69.56% (EN)**, **67.34% (VI)** và **68.18% (ZH)**, vượt `mT5-small` từ **+6.3% đến +7.5%**.
* **Phát hiện 2 — Bằng chứng rõ ràng về Chuyển giao Xuyên ngôn ngữ Tích cực (Positive Cross-lingual Transfer):** Trên cùng kiến trúc `mT5-small`, huấn luyện chung 3 ngôn ngữ (`en+vi+zh`) cho kết quả **cao hơn cả huấn luyện đơn ngữ** trên cả Tiếng Anh (`65.99%` vs `64.61%`) lẫn Tiếng Việt (`60.74%` vs `59.17%`).
* **Phát hiện 3 — Giới hạn của mô hình đơn ngữ:** `facebook/bart-base` đạt 72.11% trên tiếng Anh nhưng sụp đổ hoàn toàn xuống **1.60%** khi suy luận trên tiếng Việt, khẳng định sự cần thiết tuyệt đối của mô hình đa ngôn ngữ.

---

## CHƯƠNG 5: KIỂM THỬ THỰC TẾ & ỨNG DỤNG WEB UI

* **Kiểm thử định tính 18 câu thực tế (`src/smoke_test_multilingual.py`):** Cả `mT5-Multi` và `XLM-R 2-Head` đều trích xuất chuẩn xác trên cả 3 hệ chữ viết (ví dụ: `"Đồ ăn ở đây rất ngon và tươi, nhưng nhân viên phục vụ quá chậm."` $\rightarrow$ `(Đồ ăn, positive); (nhân viên phục vụ, negative)`; `"Phòng ở mức cơ bản, không có gì quá nổi bật nhưng đủ dùng."` $\rightarrow$ `(Phòng, neutral)`; `"电池续航很棒，屏幕清晰，但键盘手感一般。"` $\rightarrow$ `(电池续航, positive); (屏幕, positive); (键盘, neutral)`).
* **Hệ thống Web UI (`app.py`):** Tích hợp 4 phân hệ hoàn chỉnh: (1) Live Demo 3 ngôn ngữ cho cả XLM-R 2-Head & Seq2Seq, (2) Dataset Explorer, (3) Phân tích chi tiết từng mô hình (Per-class, Domain, Confusion Matrix, Error Analysis TSV), và (4) Bảng & Biểu đồ tổng hợp so sánh tự động toàn bộ 16 thí nghiệm.

---

## CHƯƠNG 6: KẾT LUẬN & HƯỚNG PHÁT TRIỂN

Đồ án đã hoàn thành trọn vẹn mục tiêu xây dựng hệ thống **Multi-Task, Multi-Domain & Multilingual ABSA** trên 9 tổ hợp (3 miền $\times$ 3 ngôn ngữ), giải quyết triệt để bài toán mất cân bằng nhãn (Neutral F1 tăng từ `0.00%` lên `35.09%` trên EN và `32.00%` trên VI) và chứng minh thực nghiệm tính vượt trội của kiến trúc **XLM-RoBERTa 2-Head Hard Parameter Sharing** (`72.25% EN / 66.57% VI / 69.28% ZH`, độ chính xác cảm xúc `>90%` trên cả 3 ngôn ngữ).
