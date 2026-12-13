# BỘ SLIDE BÁO CÁO CUỐI KỲ (8 SLIDE CHUẨN HỌC THUẬT)
**ĐỒ ÁN:** Phân tích Quan điểm theo Khía cạnh Đa tác vụ, Đa miền & Đa ngôn ngữ (Multi-Task, Multi-Domain & Multilingual ABSA)

---

## 📌 TỔNG QUAN 8 SLIDE & HÌNH ẢNH MINH HỌA (`docs/picture/`)

| Slide | Chủ đề | Hình ảnh chèn vào Slide |
| :---: | :--- | :--- |
| **Slide 1** | Tiêu đề & Tổng quan Mở rộng từ Giữa kỳ lên Cuối kỳ | `slide1_absa_concept.png` |
| **Slide 2** | Tập Dữ liệu Đa miền × Đa ngôn ngữ (`en`, `vi`, `zh`) | `slide2_data_mixing_pipeline.png`, `slide2_sentiment_donut.png` |
| **Slide 3** | Hai Trường phái Kiến trúc: Seq2Seq (`mT5`) vs Encoder 2-Head (`XLM-R`) | `slide3_model_architecture.png`, `slide4_multitask_uabsa.png` |
| **Slide 4** | Cơ chế Hard Parameter Sharing (`XLM-R 2-Head + NULL Head`) & Weighted Loss | *(Sơ đồ công thức Loss + Offset Alignment 97.46%)* |
| **Slide 5** | Trục So sánh 1: 4 Kiến trúc trên Tiếng Anh Đa miền (`mT5 / Flan-T5 / BART / XLM-R`) | `final_1_en_models_comparison.png` |
| **Slide 6** | Trục So sánh 2: Đối sánh Đa ngôn ngữ (`en / vi / zh`) — `mT5` vs `XLM-R 2-Head` | `final_2_multilingual_seq2seq_vs_xlmr.png` |
| **Slide 7** | Trục So sánh 3: Chuyển giao Xuyên ngôn ngữ & Phân tích Khía cạnh Ẩn (`NULL`) | `final_3_crosslingual_transfer_vi.png`, `final_4_explicit_null_and_domains.png` |
| **Slide 8** | Demo Web UI 3 Ngôn ngữ (`app.py`) & Kết luận | *(Demo trực tiếp Streamlit UI)* |

---

# SLIDE 1: TỔNG QUAN ĐỀ TÀI & MỞ RỘNG CUỐI KỲ
* **Mục tiêu lõi:** Một mô hình thống nhất thực hiện đồng thời **Trích xuất Khía cạnh (AE)** và **Phân loại Cảm xúc (ASC)** trên dữ liệu **Đa miền** và **Đa ngôn ngữ**.
* **Bước tiến từ Giữa kỳ lên Cuối kỳ:**
  * **Giữa kỳ:** Tiếng Anh đa miền (`Hotel + Laptop + Restaurant`), `mT5-small`, giải quyết hiện tượng **Neutral Collapse** bằng Token-level Weighted Loss.
  * **Cuối kỳ:** Mở rộng sang **3 ngôn ngữ thuộc 3 hệ chữ viết khác nhau (`en` – `vi` – `zh`)**, xây dựng thêm kiến trúc **XLM-RoBERTa 2-Head Hard Parameter Sharing (+ NULL Head)**, và thực hiện **16 thí nghiệm đối chuẩn** trên Kaggle GPU P100.
* **Hình ảnh:** [slide1_absa_concept.png](file:///f:/laptrinhPython/chuyenDe/github/ABSA/docs/picture/slide1_absa_concept.png)

---

# SLIDE 2: TẬP DỮ LIỆU ĐA MIỀN × ĐA NGÔN NGỮ (`en + vi + zh`)
* **9 Tổ hợp (3 Miền × 3 Ngôn ngữ):** `Hotel`, `Laptop`, `Restaurant` $\times$ Tiếng Anh (`en`), Tiếng Việt (`vi` — thanh điệu, từ ghép), Tiếng Trung (`zh` — chữ tượng hình không có khoảng trắng).
* **Quy mô sau chuẩn hóa (`src/build_multi_domain.py`, lọc sạch nhãn `conflict`, cân bằng 1:1:1):**
  * **Train:** `11,339 câu` (3,783 EN + 3,778 VI + 3,778 ZH)
  * **Dev:** `2,847 câu` | **Test:** `4,972 câu` (1,660 EN + 1,656 VI + 1,656 ZH)
* **Thách thức kép:** Mất cân bằng nhãn nặng (`Neutral` chỉ ~4.1%) + ~22.5% khía cạnh ẩn (`NULL`).
* **Hình ảnh:** [slide2_data_mixing_pipeline.png](file:///f:/laptrinhPython/chuyenDe/github/ABSA/docs/picture/slide2_data_mixing_pipeline.png)

---

# SLIDE 3: SO SÁNH 2 TRƯỜNG PHÁI KIẾN TRÚC ĐA TÁC VỤ
* **Trường phái 1 — Generative Seq2Seq (`mT5-small`, `Flan-T5-small`, `BART-base`):**
  * Chia sẻ 100% Encoder–Decoder, sinh chuỗi `(aspect, polarity); ...`, xử lý tự nhiên khía cạnh ẩn `NULL`.
  * Cải tiến: **Token-level Weighted Cross-Entropy** ($w_{\text{pos}}=1.00, w_{\text{neg}}=1.33, w_{\text{neu}}=2.26$).
* **Trường phái 2 — Discriminative Encoder 2-Head (`xlm-roberta-base`, `src/model_xlmr.py`):**
  * **Hard Parameter Sharing chuẩn mực:** 1 Shared Encoder `xlm-roberta-base` rẽ nhánh đồng thời:
    * **Head 1 (`bio_head`):** Gán nhãn BIO (`O / B-ASP / I-ASP`) trích xuất khía cạnh.
    * **Head 2 (`sent_head`):** Phân loại cảm xúc 3 lớp có trọng số trên các token khía cạnh.
    * **Head phụ (`null_head`):** Phân loại cảm xúc khía cạnh ẩn `NULL` từ vector `[CLS]`.
* **Hình ảnh:** [slide3_model_architecture.png](file:///f:/laptrinhPython/chuyenDe/github/ABSA/docs/picture/slide3_model_architecture.png) | [slide4_multitask_uabsa.png](file:///f:/laptrinhPython/chuyenDe/github/ABSA/docs/picture/slide4_multitask_uabsa.png)

---

# SLIDE 4: KỸ THUẬT CĂN CHỈNH ĐA NGÔN NGỮ & HÀM MẤT MÁT `XLM-R 2-HEAD`
* **Giải quyết bài toán căn chỉnh span xuyên hệ chữ viết (`src/dataset_xlmr.py`):**
  * Dùng char-level `offset_mapping` của Fast Tokenizer để ánh xạ trực tiếp chuỗi khía cạnh sang nhãn BIO mà **không cần tách từ theo khoảng trắng** $\rightarrow$ hoạt động đồng nhất trên `en`, `vi`, và `zh` với tỷ lệ khớp **97.46%** trên 11,339 câu train!
* **Hàm mất mát đa tác vụ kết hợp:**
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BIO}} + 1.0 \cdot \mathcal{L}_{\text{sent}}^{\text{weighted}} + 0.5 \cdot \mathcal{L}_{\text{null}}^{\text{weighted}}$$
* **Huấn luyện tối ưu trên Cloud GPU (Kaggle P100 16GB):**
  * `XLM-R 2-Head` hỗ trợ `--fp16`, `batch_size = 16`, train 8 epoch trên 11,339 câu chỉ tốn ~25 phút.
  * Đánh giá công bằng 100% bằng cùng hàm `src/metrics.py` với `mT5-small`.

---

# SLIDE 5: TRỤC SO SÁNH 1 — 4 KIẾN TRÚC TRÊN TIẾNG ANH ĐA MIỀN
* **Hình ảnh:** [final_1_en_models_comparison.png](file:///f:/laptrinhPython/chuyenDe/github/ABSA/docs/picture/final_1_en_models_comparison.png)
* **Kết quả trên 1,660 câu Test Tiếng Anh (2,185 cặp chuẩn):**
  * `mT5-small` (300M, đa ngữ): Micro-F1 **64.61%** | Macro-F1 **52.23%** | Neutral F1 **30.51%**
  * `Flan-T5-small` (77M, đơn ngữ Anh): Micro-F1 **68.25%** | Macro-F1 **56.23%** | Neutral F1 **34.73%**
  * `BART-base` (139M, đơn ngữ Anh): Micro-F1 **72.11%** | Macro-F1 **60.59%** | Polarity Acc **91.89%**
  * **`XLM-R 2-Head` (278M, đa ngữ `en+vi+zh`):** Micro-F1 **72.25%** *(Cao nhất!)* | Macro-F1 **58.61%** | Polarity Acc **91.63%**

---

# SLIDE 6: TRỤC SO SÁNH 2 — ĐA NGÔN NGỮ (`en` / `vi` / `zh`): `mT5` vs `XLM-R 2-HEAD`
* **Hình ảnh:** [final_2_multilingual_seq2seq_vs_xlmr.png](file:///f:/laptrinhPython/chuyenDe/github/ABSA/docs/picture/final_2_multilingual_seq2seq_vs_xlmr.png)
* **XLM-R 2-Head vượt trội toàn diện trên cả 3 ngôn ngữ & 3 hệ chữ viết:**
  * **Tiếng Anh (`en`):** Micro-F1 **72.25%** vs 65.99% (**+6.26%**) | Macro-F1 **58.61%** vs 50.67% (**+7.94%**)
  * **Tiếng Việt (`vi`):** Micro-F1 **66.57%** vs 60.74% (**+5.83%**) | Macro-F1 **53.59%** vs 44.28% (**+9.31%**) | Neutral F1 **32.00%**
  * **Tiếng Trung (`zh`):** Micro-F1 **69.28%** vs 65.56% (**+3.72%**) | Macro-F1 **54.04%** vs 49.03% (**+5.01%**)
  * Độ chính xác cảm xúc khi bắt đúng khía cạnh đạt **>90% trên cả 3 ngôn ngữ** (`91.63% EN`, `90.25% VI`, `91.05% ZH`).

---

# SLIDE 7: TRỤC SO SÁNH 3 — CHUYỂN GIAO XUYÊN NGÔN NGỮ & PHÂN TÍCH `NULL`
* **Hình ảnh:** [final_3_crosslingual_transfer_vi.png](file:///f:/laptrinhPython/chuyenDe/github/ABSA/docs/picture/final_3_crosslingual_transfer_vi.png) | [final_4_explicit_null_and_domains.png](file:///f:/laptrinhPython/chuyenDe/github/ABSA/docs/picture/final_4_explicit_null_and_domains.png)
* **3 Phát hiện khoa học then chốt:**
  1. **Mô hình đơn ngữ sụp đổ xuyên ngôn ngữ:** `BART-base` (72.11% EN) tụt xuống **1.60%** khi đánh giá Zero-shot trên Tiếng Việt.
  2. **Positive Cross-lingual Transfer trên `mT5-small`:** Train chung 3 ngôn ngữ (`en+vi+zh`) **thắng cả train đơn ngữ** trên Tiếng Việt (`60.74%` vs `59.17%`) và Tiếng Anh (`65.99%` vs `64.61%`).
  3. **Xử lý hiệu quả khía cạnh ẩn `NULL`:** Nhánh `NULL` trên `[CLS]` của `XLM-R 2-Head` đạt **69.56% (EN)** và **67.34% (VI)**, vượt `mT5-small` tới **+7.5%**.

---

# SLIDE 8: DEMO WEB UI 3 NGÔN NGỮ & KẾT LUẬN
* **Demo trực tiếp Web UI (`streamlit run app.py`):**
  * **Tab 1:** Thử trực tiếp câu tiếng Việt (*"Đồ ăn rất ngon, nhưng nhân viên phục vụ quá chậm"*), tiếng Anh, và tiếng Trung bằng **XLM-R 2-Head** & **mT5-Multi**.
  * **Tab 4:** Chiếu bảng & biểu đồ tổng hợp tự động toàn bộ **16 thí nghiệm** đọc trực tiếp từ `results/*.json`.
* **Kết luận:** Hệ thống hoàn thiện đầy đủ 4 yêu cầu cốt lõi (**Multi-Task, Multi-Domain, Transfer Learning, Multilingual**), đạt hiệu năng cao và nhất quán trên cả 3 ngôn ngữ (`en / vi / zh`).
