<!-- ========================================================================= -->
<!-- TRANG BÌA (MẪU CHUẨN BÁO CÁO CHUYÊN NGÀNH ĐẠI HỌC)                         -->
<!-- ========================================================================= -->

<div align="center">

**BỘ GIÁO DỤC VÀ ĐÀO TẠO**  
**[TÊN TRƯỜNG ĐẠI HỌC CỦA BẠN]**  
**[TÊN KHOA / VIỆN — VD: KHOA CÔNG NGHỆ THÔNG TIN]**

---

<br>

# BÁO CÁO ĐỒ ÁN CHUYÊN NGÀNH

## XÂY DỰNG HỆ THỐNG PHÂN TÍCH CẢM XÚC THEO KHÍA CẠNH (ABSA) ĐA MIỀN VÀ ĐA NGÔN NGỮ SỬ DỤNG MÔ HÌNH NGÔN NGỮ TIỀN HUẤN LUYỆN

*(Multi-Domain and Multilingual Aspect-Based Sentiment Analysis Using Pre-trained Language Models)*

<br>

| Thông tin | Chi tiết |
| :--- | :--- |
| **Giảng viên hướng dẫn** | [Họ và tên Giảng viên hướng dẫn] |
| **Sinh viên thực hiện** | [Họ và tên Sinh viên] — MSSV: [Mã số sinh viên] |
| **Lớp / Chuyên ngành** | [Tên lớp / Trí tuệ nhân tạo – Khoa học dữ liệu] |
| **Học kỳ / Năm học** | [Học kỳ ... — Năm học 2025 – 2026] |

<br>

**[Địa điểm], tháng [..] năm 2026**

</div>

---

## LỜI CAM ĐOAN

Tôi xin cam đoan báo cáo đồ án chuyên ngành với đề tài **“Xây dựng hệ thống Phân tích cảm xúc theo khía cạnh (ABSA) đa miền và đa ngôn ngữ sử dụng mô hình ngôn ngữ tiền huấn luyện”** là kết quả nghiên cứu, cài đặt và thực nghiệm của cá nhân tôi dưới sự hướng dẫn của [Giảng viên hướng dẫn].

Toàn bộ mã nguồn thực nghiệm, dữ liệu đầu vào, tệp dự đoán và các số liệu đánh giá trình bày trong báo cáo đều được đo lường trung thực từ quá trình chạy mô hình thực tế của dự án. Các tài liệu tham khảo, bộ dữ liệu mở và mô hình tiền huấn luyện của các tác giả khác đều được trích dẫn đầy đủ và rõ ràng.

<div align="right">

*[Địa điểm], ngày ... tháng ... năm 2026*  
**Sinh viên thực hiện**  
*(Ký và ghi rõ họ tên)*

</div>

---

## LỜI CẢM ƠN

Trong suốt quá trình thực hiện đồ án chuyên ngành, tôi đã nhận được nhiều sự hỗ trợ, định hướng và động viên quý báu.

Trước hết, tôi xin gửi lời cảm ơn chân thành đến **[Họ và tên Giảng viên hướng dẫn]**, người đã tận tình góp ý từ khâu xác định bài toán, thiết kế quy trình thực nghiệm đến cách phân tích lỗi và hoàn thiện hệ thống. Những nhận xét thẳng thắn của thầy/cô giúp đồ án không chỉ dừng ở việc chạy mô hình mà còn chú trọng đến tính trung thực khoa học và khả năng triển khai thực tế.

Tôi cũng xin cảm ơn quý thầy cô Khoa [Tên Khoa] đã trang bị nền tảng kiến thức vững chắc về Học máy, Học sâu và Xử lý ngôn ngữ tự nhiên trong suốt quá trình học tập. Cuối cùng, tôi xin cảm ơn gia đình và bạn bè đã luôn đồng hành, tạo điều kiện thuận lợi để tôi hoàn thành đồ án đúng tiến độ.

Do thời gian và nguồn lực phần cứng còn hạn chế, báo cáo khó tránh khỏi những thiếu sót nhất định. Tôi rất mong nhận được ý kiến đóng góp từ quý thầy cô trong hội đồng để hoàn thiện hơn trong các nghiên cứu tiếp theo.

---

## TÓM TẮT ĐỒ ÁN

Trong bối cảnh thương mại điện tử và dịch vụ trực tuyến phát triển mạnh mẽ, phản hồi của khách hàng thường ngắn gọn nhưng chứa nhiều đánh giá trái chiều cho các khía cạnh khác nhau trong cùng một câu (ví dụ khen món ăn nhưng chê thái độ phục vụ). Các hệ thống phân loại cảm xúc cấp câu truyền thống chỉ gán một nhãn chung cho toàn bộ văn bản nên làm mất đi thông tin quản trị quan trọng. **Phân tích cảm xúc theo khía cạnh hợp nhất (Unified Aspect-Based Sentiment Analysis — UABSA)** giải quyết bài toán này bằng cách trích xuất đồng thời các cặp `(khía cạnh, cực tính cảm xúc)` trực tiếp từ văn bản đánh giá.

Đồ án tập trung xây dựng và đánh giá có hệ thống một giải pháp UABSA **đa miền** (ba lĩnh vực: *Hotel, Laptop, Restaurant*) và **đa ngôn ngữ** (ba ngôn ngữ: *Tiếng Anh — EN, Tiếng Việt — VI, Tiếng Trung — ZH*) dựa trên bộ dữ liệu chuẩn M-ABSA (tổng cộng **19.158 câu** sau làm sạch, **27.587 nhãn bộ ba**, tương ứng **23.526 cặp UABSA duy nhất**). Đồ án tiếp cận bài toán theo mạch tiến hóa kỹ thuật rõ ràng gồm bốn giai đoạn:

1. **Khắc phục mất cân bằng nhãn nghiêm trọng**: Dữ liệu thực tế có lớp trung tính (`neutral`) chỉ chiếm ~4,2% và khía cạnh ẩn (`NULL`) chiếm ~23,5%–26,8%. Trên mô hình cơ sở `mT5-small`, việc áp dụng **Token-level Weighted Cross-Entropy** với hệ số điều tiết `power = 0,3` trong 8 epoch giúp khôi phục `Neutral F1` từ **0,00%** (baseline 3 epoch) và **12,84%** (baseline 8 epoch) lên **30,51%**, đồng thời nâng `Macro-F1` từ **39,09%** lên **52,23%** mà không làm suy giảm `Micro-F1` (**64,61%**).
2. **Đối chứng kiến trúc trên tiếng Anh đa miền**: So sánh 4 kiến trúc thuộc hai họ mô hình (`mT5-small`, `Flan-T5-small`, `BART-base`, và `XLM-R 2-Head`) trên tập test 1.660 câu tiếng Anh. Kết quả cho thấy mô hình đơn ngữ `BART-base` đạt **72,11% Micro-F1** (60,59% Macro-F1), nhưng suy sụp hoàn toàn khi chuyển giao zero-shot sang tiếng Việt (**1,60% Micro-F1**).
3. **Đề xuất và đánh giá công bằng kiến trúc XLM-RoBERTa 2-Head Hard Parameter Sharing (+ NULL Head)**: Kiến trúc dùng chung bộ mã hóa `xlm-roberta-base` kết hợp đầu gán nhãn chuỗi BIO (trích xuất khía cạnh), đầu phân loại cảm xúc theo token và đầu phân loại `[CLS]` chuyên biệt cho khía cạnh ẩn `NULL`, cùng thuật toán căn chỉnh ký tự–token hoạt động đồng nhất cho cả tiếng Trung không có khoảng trắng (tỷ lệ căn chỉnh **96,30% – 97,96%**). Khi huấn luyện và đánh giá công bằng trên cùng tập đa ngôn ngữ EN+VI+ZH, **XLM-R 2-Head vượt trội hoàn toàn `mT5-small`** trên cả 3 ngôn ngữ: đạt **72,25%** (+6,26%) trên EN, **66,57%** (+5,83%) trên VI và **69,28%** (+3,72%) trên ZH về Micro-F1; đồng thời vượt từ **+5,01% đến +9,31%** về Macro-F1.
4. **Phân tích lỗi và triển khai ứng dụng**: Tiến hành phân tích lỗi định lượng theo 6 nhóm và xây dựng ứng dụng web trực quan bằng **Streamlit** (`app.py`), cho phép suy luận thời gian thực trên cả 3 ngôn ngữ, so sánh song song hai kiến trúc, tô màu trực tiếp khía cạnh trên câu gốc, khám phá dữ liệu và tra cứu chi tiết các mẫu dự đoán sai.

**Từ khóa**: *Aspect-Based Sentiment Analysis (ABSA), UABSA, Multi-Task Learning, Hard Parameter Sharing, XLM-RoBERTa, Seq2Seq, mT5, BART, Flan-T5, Weighted Cross-Entropy, Multilingual NLP.*

---

## ABSTRACT

Customer reviews on e-commerce and hospitality platforms frequently express conflicting opinions toward different aspects within a single sentence. Sentence-level sentiment analysis assigns only one coarse label per review and therefore loses actionable details. **Unified Aspect-Based Sentiment Analysis (UABSA)** addresses this limitation by jointly extracting `(aspect, polarity)` pairs directly from raw text.

This project designs, benchmarks, and deploys a **multi-domain** (*Hotel, Laptop, Restaurant*) and **multilingual** (*English, Vietnamese, Chinese*) UABSA system built on the M-ABSA dataset (**19,158 cleaned sentences**, **27,587 triplets**, and **23,526 deduplicated UABSA pairs**). First, to mitigate severe class imbalance (where `neutral` accounts for only ~4.2% of pairs and implicit `NULL` aspects represent 23.5%–26.8%), we apply **Token-level Weighted Cross-Entropy** (`power = 0.3`), lifting `mT5-small` English `Neutral F1` from **0.00%** (3-epoch baseline) and **12.84%** (8-epoch baseline) to **30.51%** and `Macro-F1` from **39.09%** to **52.23%** while preserving `Micro-F1` (**64.61%**). Second, we benchmark four architectures across Seq2Seq and Encoder-only paradigms on English multi-domain data, demonstrating that English-only `BART-base` reaches **72.11% Micro-F1** but collapses to **1.60%** in zero-shot Vietnamese transfer. Third, we implement a customized **XLM-RoBERTa 2-Head Hard Parameter Sharing (+ NULL Head)** architecture with character-to-token span alignment achieving **96.30%–97.96%** coverage across EN, VI, and whitespace-free ZH. Trained on the same multilingual corpus, **XLM-R 2-Head consistently outperforms multilingual `mT5-small`** across all three languages: **72.25%** (+6.26%) on EN, **66.57%** (+5.83%) on VI, and **69.28%** (+3.72%) on ZH in Micro-F1, with **+5.01% to +9.31%** gains in Macro-F1. Finally, we provide quantitative error analysis and deploy a real-time multi-tab **Streamlit** web application supporting live multilingual inference, side-by-side model comparison, and interactive error inspection.

---

## MỤC LỤC

- **LỜI CAM ĐOAN**
- **LỜI CẢM ƠN**
- **TÓM TẮT ĐỒ ÁN & ABSTRACT**
- **DANH MỤC HÌNH VẼ**
- **DANH MỤC BẢNG BIỂU**
- **DANH MỤC TỪ VIẾT TẮT**
- **CHƯƠNG 1: TỔNG QUAN BÀI TOÁN**
  - 1.1. Đặt vấn đề và bối cảnh thực tiễn
  - 1.2. Giới thiệu bài toán Phân tích cảm xúc theo khía cạnh (ABSA)
  - 1.3. Các thách thức thực tế của bài toán ABSA đa miền và đa ngôn ngữ
  - 1.4. Mục tiêu, phạm vi nghiên cứu và cấu trúc báo cáo
- **CHƯƠNG 2: CƠ SỞ LÝ THUYẾT VÀ CÔNG NGHỆ SỬ DỤNG**
  - 2.1. Kiến trúc Transformer và Mô hình ngôn ngữ tiền huấn luyện
  - 2.2. Các mô hình nền tảng được khảo sát trong đồ án
  - 2.3. Học đa tác vụ (Multi-Task Learning) và Chuyển giao tri thức (Transfer Learning)
  - 2.4. Bài toán mất cân bằng nhãn và kỹ thuật Weighted Cross-Entropy
  - 2.5. Công nghệ, thư viện và hạ tầng triển khai
- **CHƯƠNG 3: PHÂN TÍCH DỮ LIỆU VÀ THIẾT KẾ MÔ HÌNH / HỆ THỐNG**
  - 3.1. Bộ dữ liệu M-ABSA và quy trình xây dựng tập đa miền – đa ngôn ngữ
  - 3.2. Phân tích khám phá dữ liệu (EDA) toàn diện
  - 3.3. Thiết kế mô hình nhánh 1: XLM-RoBERTa 2-Head Hard Parameter Sharing (+ NULL Head)
  - 3.4. Thiết kế mô hình nhánh 2: Seq2Seq Generative (mT5, Flan-T5, BART)
  - 3.5. Bộ chỉ số đánh giá thống nhất (`src/metrics.py`)
  - 3.6. Thiết kế kiến trúc tổng thể hệ thống và ứng dụng demo (`app.py`)
- **CHƯƠNG 4: THỰC NGHIỆM, ĐÁNH GIÁ VÀ TRIỂN KHAI**
  - 4.1. Thiết lập thực nghiệm và tổng hợp siêu tham số
  - 4.2. Thực nghiệm Trục 1: Hội tụ và hiệu quả xử lý mất cân bằng lớp (Weighted Loss)
  - 4.3. Thực nghiệm Trục 2: So sánh 4 kiến trúc mô hình trên tập Test Tiếng Anh
  - 4.4. Thực nghiệm Trục 3 & 4: Đánh giá Đa ngôn ngữ (EN/VI/ZH) và Chuyển giao xuyên ngôn ngữ
  - 4.5. Phân tích lỗi định lượng và định tính (Error Analysis)
  - 4.6. Triển khai ứng dụng trực quan hóa và suy luận thời gian thực (Streamlit)
- **KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN**
- **TÀI LIỆU THAM KHẢO**

---

## DANH MỤC HÌNH VẼ

| Mã hình | Tên hình | Tệp ảnh (`docs/report_figures/...`) |
| :---: | :--- | :--- |
| **Hình 1.1** | So sánh phân loại cảm xúc cấp câu và bài toán UABSA đa ngôn ngữ | `fig1_1_absa_multilingual_concept.png` |
| **Hình 2.1** | So sánh hai nhánh kiến trúc Transformer: Encoder-only vs Encoder-Decoder | `fig2_1_encoder_vs_seq2seq.png` |
| **Hình 2.2** | Hai hướng tiếp cận Multi-Task Learning cho UABSA | `fig2_2_mtl_hard_sharing_vs_gen.png` |
| **Hình 3.1** | Quy trình xây dựng và trộn tập dữ liệu đa miền – đa ngôn ngữ | `fig3_1_data_pipeline_multilingual.png` |
| **Hình 3.2** | Phân bố câu theo 3 miền và mất cân bằng cực tính trên tập Đa ngôn ngữ | `fig3_2_eda_domain_and_polarity.png` |
| **Hình 3.3** | Kiến trúc chi tiết XLM-RoBERTa 2-Head Hard Parameter Sharing (+ NULL Head) | `fig3_3_xlmr_2head_architecture.png` |
| **Hình 3.4** | Kiến trúc tổng thể hệ thống ABSA và ứng dụng Web Streamlit | `fig3_4_system_architecture.png` |
| **Hình 4.1** | Đường cong hội tụ Val Loss, Dev Micro-F1, Macro-F1 và Neutral F1 qua 8 epoch | `fig4_1_training_convergence_8ep.png` |
| **Hình 4.2** | Hiệu quả của Weighted Loss và số epoch trên `mT5-small` (Test EN) | `fig4_2_imbalance_weighted_loss.png` |
| **Hình 4.3** | So sánh 4 kiến trúc mô hình trên tập Test Tiếng Anh đa miền (1.660 câu) | `fig4_3_en_4models_benchmark.png` |
| **Hình 4.4** | Đối đầu công bằng XLM-R 2-Head vs mT5-small trên 3 ngôn ngữ (EN / VI / ZH) | `fig4_4_multilingual_xlmr_vs_mt5.png` |
| **Hình 4.5** | Chuyển giao xuyên ngôn ngữ trên tập Test Tiếng Việt (1.656 câu) | `fig4_5_crosslingual_transfer_vi.png` |
| **Hình 4.6** | Hiệu năng Khía cạnh Hiện vs Ẩn (NULL) và phân rã theo 3 miền | `fig4_6_explicit_null_and_domains.png` |
| **Hình 4.7** | Ma trận nhầm lẫn cảm xúc và phân bố 6 nhóm lỗi trên tập Test Tiếng Việt | `fig4_7_confusion_and_error_types.png` |
| **Hình 4.8** | Giao diện ứng dụng Web Streamlit suy luận thời gian thực *(ảnh chụp màn hình)* | *(Tự chụp từ `app.py`)* |

---

## DANH MỤC BẢNG BIỂU

- **Bảng 1.1**: So sánh các tác vụ con phổ biến trong bài toán ABSA.
- **Bảng 2.1**: So sánh thông số kiến trúc của 4 mô hình nền tảng sử dụng trong đồ án.
- **Bảng 2.2**: Tổng hợp công nghệ, thư viện và hạ tầng phần cứng sử dụng.
- **Bảng 3.1**: Số dòng dữ liệu thô và dòng lỗi định dạng bị loại bỏ từ nguồn M-ABSA.
- **Bảng 3.2**: Thống kê tổng quan 4 tập dữ liệu (`en`, `vi`, `zh`, `multilingual_en_vi_zh`).
- **Bảng 3.3**: Phân bố số câu và cực tính theo 3 miền trên tập Đa ngôn ngữ (`multilingual_en_vi_zh`).
- **Bảng 3.4**: Thống kê tỷ lệ khía cạnh ẩn `NULL`, câu không nhãn và trùng lặp câu ngắn Train–Test.
- **Bảng 3.5**: Tỷ lệ căn chỉnh ký tự → token (span alignment) của XLM-R trên 3 ngôn ngữ.
- **Bảng 3.6**: So sánh thiết kế 2 nhánh mô hình: XLM-R 2-Head vs Seq2Seq Generative.
- **Bảng 4.1**: Bảng tổng hợp cấu hình siêu tham số của các đợt huấn luyện chính.
- **Bảng 4.2**: Diễn biến hội tụ theo từng epoch trên tập Dev (Baseline CE vs Weighted Loss p=0,3).
- **Bảng 4.3**: Kết quả thực nghiệm Trục 1 — Ảnh hưởng của Weighted Loss và số epoch trên `mT5-small` (Test EN).
- **Bảng 4.4**: Kết quả thực nghiệm Trục 2 — Đối sánh 4 kiến trúc trên tập Test Tiếng Anh (1.660 câu).
- **Bảng 4.5**: Kết quả thực nghiệm Trục 3 — Đối đầu công bằng XLM-R 2-Head vs mT5-small trên EN / VI / ZH.
- **Bảng 4.6**: Kết quả thực nghiệm Trục 4 — Chuyển giao xuyên ngôn ngữ trên Tiếng Việt và Tiếng Trung.
- **Bảng 4.7**: Hiệu năng phân rã theo 3 miền (Hotel, Laptop, Restaurant) của XLM-R 2-Head trên EN / VI / ZH.
- **Bảng 4.8**: Phân bố định lượng các nhóm lỗi của 6 mô hình tiêu biểu trên tập Test.
- **Bảng 4.9**: Ví dụ dự đoán thực tế tiêu biểu (đúng tuyệt đối, khôi phục Neutral và các dạng lỗi) trên EN / VI / ZH.

---

## DANH MỤC TỪ VIẾT TẮT

| Từ viết tắt | Tiếng Anh | Nghĩa tiếng Việt |
| :--- | :--- | :--- |
| **ABSA** | Aspect-Based Sentiment Analysis | Phân tích cảm xúc theo khía cạnh |
| **AE / ATE** | Aspect (Term) Extraction | Trích xuất thuật ngữ khía cạnh |
| **ASC** | Aspect Sentiment Classification | Phân loại cực tính cảm xúc theo khía cạnh |
| **UABSA** | Unified Aspect-Based Sentiment Analysis | Phân tích cảm xúc theo khía cạnh hợp nhất |
| **TASD** | Target Aspect Sentiment Detection | Phát hiện cặp mục tiêu – danh mục – cảm xúc |
| **BIO** | Beginning – Inside – Outside | Lược đồ gán nhãn chuỗi xác định ranh giới cụm từ |
| **MTL** | Multi-Task Learning | Học đa tác vụ |
| **NLP** | Natural Language Processing | Xử lý ngôn ngữ tự nhiên |
| **PLM** | Pre-trained Language Model | Mô hình ngôn ngữ tiền huấn luyện |
| **Seq2Seq** | Sequence-to-Sequence | Kiến trúc chuỗi sang chuỗi (Encoder–Decoder) |
| **CE** | Cross-Entropy | Hàm mất mát Entropy chéo |
| **WL** | Weighted Loss | Hàm mất mát có trọng số lớp |
| **EDA** | Exploratory Data Analysis | Phân tích khám phá dữ liệu |
| **F1 / P / R** | F1-Score / Precision / Recall | Chỉ số F1 / Độ chính xác / Độ phủ |
| **EN / VI / ZH** | English / Vietnamese / Chinese | Tiếng Anh / Tiếng Việt / Tiếng Trung |
| **FP16** | 16-bit Floating Point (Mixed Precision) | Tính toán độ chính xác hỗn hợp 16-bit |

---

# CHƯƠNG 1: TỔNG QUAN BÀI TOÁN

## 1.1. Đặt vấn đề và bối cảnh thực tiễn

Trong hơn một thập kỷ trở lại đây, sự bùng nổ của các nền tảng thương mại điện tử (Shopee, Amazon, Tiki), dịch vụ đặt phòng du lịch (Booking.com, Agoda, TripAdvisor) và ẩm thực trực tuyến (Google Maps, Yelp, Foody) đã tạo ra một khối lượng khổng lồ văn bản đánh giá do người dùng tự viết. Đối với doanh nghiệp, các đánh giá này là nguồn dữ liệu phản hồi trung thực và liên tục nhất để đo lường mức độ hài lòng của khách hàng, phát hiện sớm điểm yếu của sản phẩm và cải thiện chất lượng dịch vụ. Tuy nhiên, việc đọc và phân loại thủ công hàng chục nghìn bình luận mỗi ngày là bất khả thi về mặt chi phí lẫn thời gian.

Các hệ thống **Phân loại cảm xúc truyền thống (Document-level hoặc Sentence-level Sentiment Analysis)** giải quyết bước đầu bài toán tự động hóa bằng cách gán một nhãn duy nhất (`tích cực`, `tiêu cực` hoặc `trung tính`) cho toàn bộ một bình luận hay một câu. Dù đơn giản và dễ triển khai, cách tiếp cận thô này bộc lộ hạn chế rất lớn khi đối diện với ngôn ngữ tự nhiên thực tế: **khách hàng hiếm khi chỉ khen hoặc chỉ chê toàn diện**. Một câu đánh giá rất phổ biến như:

> *“Đồ ăn ở đây rất ngon và tươi, nhưng nhân viên phục vụ quá chậm.”*

Nếu đưa câu này vào mô hình phân loại cảm xúc cấp câu, hệ thống buộc phải nén toàn bộ sắc thái đối lập về một nhãn chung chung như `Negative` hoặc `Mixed`. Kết quả đó không trả lời được câu hỏi cốt lõi mà nhà quản trị nhà hàng cần biết: *khách hàng hài lòng về bộ phận bếp hay không hài lòng về đội ngũ phục vụ?* Tương tự, trong lĩnh vực công nghệ, một người dùng laptop có thể khen màn hình sắc nét và thời lượng pin tốt nhưng phàn nàn về bàn phím hoặc quạt tản nhiệt. Khi gộp chung tất cả về một điểm số duy nhất, dữ liệu mất đi giá trị hành động (actionable insight).

Hơn nữa, trong môi trường kinh doanh xuyên biên giới hiện nay, cùng một nền tảng du lịch hoặc thương mại điện tử phải tiếp nhận đánh giá bằng **nhiều ngôn ngữ khác nhau** (tiếng Anh, tiếng Việt, tiếng Trung, v.v.) và trên **nhiều lĩnh vực sản phẩm khác nhau** (khách sạn, nhà hàng, thiết bị điện tử). Nếu mỗi lĩnh vực và mỗi ngôn ngữ phải huấn luyện, lưu trữ và vận hành một mô hình riêng biệt, chi phí bảo trì hệ thống sẽ tăng theo cấp số nhân. Đây chính là động lực thực tiễn trực tiếp dẫn đến việc nghiên cứu bài toán **Phân tích cảm xúc theo khía cạnh (ABSA) đa miền và đa ngôn ngữ**.

---

## 1.2. Giới thiệu bài toán Phân tích cảm xúc theo khía cạnh (ABSA)

**Phân tích cảm xúc theo khía cạnh (Aspect-Based Sentiment Analysis — ABSA)** là một nhánh quan trọng của Xử lý ngôn ngữ tự nhiên (NLP), hướng tới việc trích xuất ý kiến ở mức độ chi tiết (fine-grained opinion mining). Thay vì chỉ kết luận cả câu là tốt hay xấu, ABSA xác định rõ **đối tượng/khía cạnh cụ thể** đang được nhắc đến và **cực tính cảm xúc** gắn liền với từng đối tượng đó.

Trong tài liệu nghiên cứu (từ chuỗi hội thảo SemEval-2014, SemEval-2015, SemEval-2016 đến các bộ dữ liệu đa ngôn ngữ gần đây như M-ABSA), bài toán ABSA được chia thành nhiều tác vụ con từ đơn giản đến phức tạp. Bảng 1.1 tóm tắt các tác vụ phổ biến và làm rõ vị trí của tác vụ trọng tâm trong đồ án.

| Tác vụ | Tên đầy đủ | Đầu ra cần dự đoán | Đặc điểm chính |
| :--- | :--- | :--- | :--- |
| **AE (ATE)** | Aspect Term Extraction | Tập các từ/cụm từ khía cạnh `a` | Chỉ tìm đối tượng được nhắc đến, chưa xác định cảm xúc. |
| **ASC** | Aspect Sentiment Classification | Cực tính `p ∈ {pos, neg, neu}` cho một khía cạnh `a` cho trước | Giả định đã biết trước khía cạnh; phụ thuộc vào bước AE trước đó. |
| **UABSA** *(Trọng tâm đồ án)* | **Unified ABSA (End-to-End ABSA)** | Tập các cặp `(a, p)` đồng thời từ câu thô | Giải quyết trọn vẹn **AE + ASC trong một hệ thống duy nhất**, tránh lan truyền lỗi giữa 2 mô hình rời. |
| **TASD** | Target Aspect Sentiment Detection | Bộ ba `(a, c, p)` gồm khía cạnh, danh mục và cực tính | Yêu cầu thêm nhãn danh mục cố định theo từng miền (khó mở rộng đa miền). |
| **ACOS / ASQP** | Aspect Sentiment Quad Prediction | Bộ bốn `(a, c, o, p)` gồm cả cụm từ biểu thị ý kiến `o` | Chi tiết nhất nhưng đòi hỏi gán nhãn rất tốn kém và ít dữ liệu đa ngôn ngữ. |

*Bảng 1.1: So sánh các tác vụ con phổ biến trong bài toán ABSA.*

Trong đồ án này, tác vụ mục tiêu được lựa chọn là **UABSA (Unified Aspect-Based Sentiment Analysis)**. Xét một câu đánh giá đầu vào $x = (w_1, w_2, \dots, w_n)$, hệ thống cần dự đoán một tập hợp các cặp:

$$Y = \{(a_1, p_1), (a_2, p_2), \dots, (a_m, p_m)\}$$

trong đó:
- $a_i$ là chuỗi con trích xuất từ câu $x$ biểu thị **khía cạnh hiện (explicit aspect)** (ví dụ `food`, `đồ ăn`, `食物`), hoặc ký hiệu đặc biệt `NULL` biểu thị **khía cạnh ẩn (implicit aspect)** khi người viết bày tỏ cảm xúc chung về sản phẩm/dịch vụ mà không nêu tên khía cạnh cụ thể (ví dụ: *“Tuyệt vời, sẽ quay lại!”* → `(NULL, positive)`).
- $p_i \in \{\text{positive}, \text{negative}, \text{neutral}\}$ là **cực tính cảm xúc** tương ứng với khía cạnh $a_i$.
- Nếu câu mang tính tường thuật thuần túy không chứa đánh giá nào, tập đầu ra là rỗng (`None`).

> **[VỊ TRÍ CHÈN ẢNH — Hình 1.1]** Tệp ảnh: `docs/report_figures/fig1_1_absa_multilingual_concept.png`

![Hình 1.1: So sánh phân loại cảm xúc cấp câu và bài toán UABSA đa ngôn ngữ](report_figures/fig1_1_absa_multilingual_concept.png)

*Hình 1.1: Minh họa sự khác biệt giữa phân loại cảm xúc cấp câu truyền thống và bài toán UABSA đa ngôn ngữ trên cùng một câu đánh giá ở 3 ngôn ngữ Anh, Việt, Trung.*

Như minh họa tại Hình 1.1, một mô hình UABSA đa ngôn ngữ hiệu quả có khả năng xử lý thống nhất đầu vào từ nhiều thứ tiếng khác nhau, bóc tách chính xác từng cặp `(khía cạnh, cảm xúc)` mà không cần tách rời thành hai đường ống (pipeline) độc lập là nhận diện thực thể rồi mới phân loại cảm xúc.

---

## 1.3. Các thách thức thực tế của bài toán ABSA đa miền và đa ngôn ngữ

Khi mở rộng UABSA từ phạm vi một lĩnh vực đơn ngữ sang bối cảnh **đa miền (Hotel, Laptop, Restaurant)** và **đa ngôn ngữ (EN, VI, ZH)**, quá trình phân tích dữ liệu và thực nghiệm cho thấy bốn thách thức kỹ thuật cốt lõi sau:

### 1.3.1. Độ lệch miền và khác biệt ngữ nghĩa (Multi-Domain Shift)
Mỗi lĩnh vực sở hữu tập từ vựng khía cạnh và cách diễn đạt cảm xúc riêng biệt. Trong miền *Restaurant*, các từ khía cạnh thường xoay quanh `food`, `service`, `menu`, `atmosphere`; trong miền *Hotel* là `room`, `location`, `staff`, `check-in`; còn trong miền *Laptop* lại là thuật ngữ kỹ thuật như `battery life`, `screen`, `keyboard`, `fan`. Thậm chí cùng một tính từ có thể mang cực tính ngược nhau tùy miền: tính từ *“nhỏ”* (`small`) là tích cực nếu khen thiết kế laptop mỏng nhẹ (*small and lightweight*), nhưng lại là tiêu cực khi nói về khẩu phần ăn (*small portion*) hay diện tích phòng khách sạn (*small room*). Do đó, mô hình đa miền cần có biểu diễn ngữ cảnh đủ sâu để hiểu cực tính phụ thuộc vào khía cạnh đi kèm.

### 1.3.2. Khác biệt cấu trúc ngôn ngữ (Multilingual & Script Diversity)
Ba ngôn ngữ trong đồ án đại diện cho ba hệ thống chữ viết và đặc điểm ngôn ngữ rất khác nhau:
- **Tiếng Anh (EN)**: Ngôn ngữ biến hình nhẹ, ranh giới từ tách biệt rõ bằng khoảng trắng, nguồn dữ liệu tiền huấn luyện dồi dào nhất.
- **Tiếng Việt (VI)**: Ngôn ngữ đơn lập có hệ thống thanh điệu phức tạp; một từ khía cạnh thường gồm nhiều âm tiết tách rời bằng khoảng trắng (ví dụ `nhân viên phục vụ`, `thời lượng pin`), dễ gây lỗi **lệch ranh giới cụm từ (span boundary mismatch)** khi trích xuất.
- **Tiếng Trung (ZH)**: Hệ chữ tượng hình **không có khoảng trắng ngăn cách giữa các từ** (ví dụ `食物非常美味，但是服务太慢了`). Các thuật toán tách từ theo khoảng trắng thông thường hoàn toàn không áp dụng được; mô hình phải dựa vào bộ tách từ con (subword tokenizer như SentencePiece) kết hợp căn chỉnh trực tiếp ở mức ký tự (character-level offset).

### 1.3.3. Mất cân bằng nhãn cảm xúc nghiêm trọng (Severe Class Imbalance)
Trên các nền tảng đánh giá thực tế, người dùng thường có xu hướng viết bình luận khi họ rất hài lòng hoặc rất thất vọng, ít khi bỏ công viết những câu nhận xét trung lập. Qua kiểm toán dữ liệu thực tế ở Chương 3, lớp **`positive`** chiếm xấp xỉ **~70%**, lớp **`negative`** chiếm **~25%**, trong khi lớp **`neutral`** chỉ chiếm khoảng **4,0% – 4,5%** tổng số cặp. Khi huấn luyện bằng hàm mất mát Cross-Entropy tiêu chuẩn, mô hình rất dễ rơi vào trạng thái “bỏ qua hoàn toàn lớp thiểu số” (`Neutral F1 = 0,00%`) để tối ưu nhanh độ chính xác tổng thể.

### 1.3.4. Khía cạnh ẩn (`NULL` Aspect) và tiêu chí chấm điểm khắt khe
Trong ngôn ngữ đánh giá tự nhiên, gần **1/4 tổng số cặp cảm xúc** (~23,5% đến 26,8% trên tập Test) không nhắc tường minh tên khía cạnh trong câu (nhãn `NULL`), ví dụ: *“Sẽ không bao giờ quay lại lần nữa!”* → `(NULL, negative)`. Đối với các mô hình sinh chuỗi (Seq2Seq), mô hình có thể tự học sinh ra chữ `NULL`, nhưng đối với các mô hình gán nhãn chuỗi token (BIO tagging như BERT/XLM-R), **không có token nào trong câu ứng với `NULL`**. Vì vậy, nếu không thiết kế một nhánh phân loại riêng cho khía cạnh ẩn, mô hình Encoder-only sẽ bỏ lỡ toàn bộ ~25% nhãn chuẩn và chịu thiệt thòi rất lớn về điểm số. Bên cạnh đó, tiêu chí **Exact Match** đòi hỏi khớp chính xác cả chuỗi khía cạnh lẫn cực tính cảm xúc khiến chỉ cần dư hoặc thiếu một từ bổ nghĩa (ví dụ `backlit keyboard` so với `keyboard`) cũng bị tính là sai hoàn toàn.

---

## 1.4. Mục tiêu, phạm vi nghiên cứu và cấu trúc báo cáo

### 1.4.1. Mục tiêu của đồ án
1. **Xây dựng pipeline dữ liệu đa miền – đa ngôn ngữ sạch và nhất quán**: Hợp nhất dữ liệu 3 miền (*Hotel, Laptop, Restaurant*) trên 3 ngôn ngữ (*EN, VI, ZH*) từ nguồn M-ABSA, loại bỏ nhiễu cú pháp và nhãn xung đột (`conflict`), đảm bảo tỷ lệ cân bằng giữa các miền và các ngôn ngữ.
2. **Giải quyết bài toán mất cân bằng nhãn**: Thiết kế và thực nghiệm cơ chế **Weighted Cross-Entropy** để khôi phục hiệu năng nhận diện lớp `neutral` mà không làm sụt giảm hiệu năng tổng thể (`Micro-F1`).
3. **Thiết kế và đối chứng có hệ thống hai hướng kiến trúc lớn**: So sánh trực tiếp giữa hướng **Seq2Seq Generative** (`mT5-small`, `Flan-T5-small`, `BART-base`) và hướng **Encoder-only Hard Parameter Sharing** do đồ án tự thiết kế (`XLM-R 2-Head + NULL Head`) trên cùng một bộ thước đo đánh giá thống nhất (`src/metrics.py`).
4. **Đánh giá khả năng chuyển giao xuyên ngôn ngữ và phân tích lỗi chuyên sâu**: Đo lường mức độ chuyển giao từ tiếng Anh sang tiếng Việt/tiếng Trung (Zero-shot, Monolingual và Joint Multilingual), đồng thời bóc tách nguyên nhân lỗi định lượng và định tính.
5. **Triển khai ứng dụng web trực quan**: Xây dựng ứng dụng demo hoàn chỉnh bằng Streamlit (`app.py`) cho phép người dùng nhập câu đánh giá tiếng Anh/Việt/Trung, so sánh trực tiếp đầu ra của các mô hình và khám phá dữ liệu/kết quả.

### 1.4.2. Phạm vi nghiên cứu
- **Tác vụ**: Tập trung vào **UABSA** (dự đoán cặp `(aspect, polarity)`), xử lý 3 cực tính `positive`, `negative`, `neutral` và khía cạnh ẩn `NULL`.
- **Dữ liệu**: Sử dụng bộ dữ liệu M-ABSA trên 3 miền (*Hotel, Laptop, Restaurant*) và 3 ngôn ngữ (*EN, VI, ZH*).
- **Phạm vi mô hình**: Tập trung vào các mô hình ngôn ngữ tiền huấn luyện kích thước vừa và nhỏ (77M – 300M tham số) có thể huấn luyện và suy luận hiệu quả trên GPU phổ thông hoặc Cloud GPU miễn phí (Kaggle P100 / Colab T4), phù hợp với điều kiện triển khai thực tế của đồ án chuyên ngành.

### 1.4.3. Cấu trúc báo cáo
Phần còn lại của báo cáo được tổ chức thành ba chương chính cùng phần Kết luận:
- **Chương 2 — Cơ sở lý thuyết và Công nghệ sử dụng**: Trình bày nền tảng kiến trúc Transformer, đặc điểm của 4 mô hình ngôn ngữ tiền huấn luyện (`XLM-R`, `mT5`, `Flan-T5`, `BART`), hai cơ chế Học đa tác vụ (Hard Parameter Sharing vs Generative), kỹ thuật Weighted Loss và các công nghệ triển khai.
- **Chương 3 — Phân tích Dữ liệu và Thiết kế Mô hình / Hệ thống**: Trình bày quy trình xây dựng và phân tích khám phá bộ dữ liệu 19.158 câu đa ngôn ngữ, thiết kế chi tiết kiến trúc `XLM-R 2-Head (+ NULL Head)`, thiết kế nhánh Seq2Seq, bộ chỉ số đánh giá và kiến trúc ứng dụng Streamlit.
- **Chương 4 — Thực nghiệm, Đánh giá và Triển khai**: Báo cáo đầy đủ kết quả 16 thực nghiệm theo 4 trục đối chứng, phân tích ma trận nhầm lẫn và 6 nhóm lỗi định lượng/định tính, cùng minh họa triển khai ứng dụng demo thực tế.
- **Kết luận và Hướng phát triển**: Tổng kết các kết quả chính, thẳng thắn nhìn nhận những hạn chế còn tồn tại và đề xuất hướng cải tiến tiếp theo.

---

# CHƯƠNG 2: CƠ SỞ LÝ THUYẾT VÀ CÔNG NGHỆ SỬ DỤNG

## 2.1. Kiến trúc Transformer và Mô hình ngôn ngữ tiền huấn luyện

### 2.1.1. Cơ chế Self-Attention và Multi-Head Attention
Trước năm 2017, các bài toán xử lý chuỗi văn bản trong NLP chủ yếu dựa vào mạng nơ-ron hồi quy (RNN, LSTM, GRU). Nhược điểm cố hữu của họ mạng này là xử lý tuần tự từng từ một nên khó song song hóa khi huấn luyện và dễ suy giảm thông tin khi câu dài (phụ thuộc xa — long-range dependency). Sự ra đời của kiến trúc **Transformer** (Vaswani và cộng sự, 2017) đã giải quyết triệt để vấn đề này nhờ cơ chế **Self-Attention** (tự chú ý).

Thay vì truyền trạng thái ẩn nối tiếp qua từng bước thời gian, Self-Attention cho phép mỗi token trong câu tính toán trực tiếp mức độ liên hệ với mọi token khác trong cùng câu. Với ma trận biểu diễn đầu vào $X$, mô hình chiếu thành ba ma trận Truy vấn ($Q$ — Query), Khóa ($K$ — Key) và Giá trị ($V$ — Value), sau đó tính trọng số chú ý theo công thức **Scaled Dot-Product Attention**:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

trong đó $d_k$ là số chiều của vector khóa, đóng vai trò chuẩn hóa để giá trị tích vô hướng không quá lớn gây bão hòa hàm softmax. Trong bài toán ABSA, cơ chế này mang lại lợi thế đặc biệt: khi mô hình xử lý từ khía cạnh `service` trong câu *“The food was amazing, but the service was terribly slow”*, các trọng số chú ý cho phép `service` liên kết trực tiếp với cụm tính từ `terribly slow` mà không bị nhiễu bởi tính từ `amazing` thuộc về `food`.

Để nắm bắt đồng thời nhiều kiểu quan hệ khác nhau (quan hệ cú pháp, quan hệ bổ nghĩa tính từ–danh từ, quan hệ phủ định như `not good`), Transformer sử dụng **Multi-Head Attention** — thực hiện song song $h$ đầu chú ý trên các không gian chiếu độc lập rồi ghép nối lại:

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W^O$$

Mỗi tầng Transformer kết hợp khối Multi-Head Attention với mạng truyền thẳng (Feed-Forward Network), kết nối tắt (Residual Connection) và chuẩn hóa tầng (Layer Normalization), tạo thành nền tảng cho toàn bộ các **Mô hình ngôn ngữ tiền huấn luyện (Pre-trained Language Models — PLMs)** hiện đại.

### 2.1.2. Hai nhánh kiến trúc: Encoder-Only và Encoder-Decoder (Seq2Seq)
Từ kiến trúc Transformer nguyên bản, các mô hình tiền huấn luyện phục vụ bài toán hiểu và trích xuất thông tin phân tách thành hai nhánh tiêu biểu được khảo sát trực tiếp trong đồ án này:

1. **Nhánh Encoder-Only (ví dụ: BERT, RoBERTa, XLM-RoBERTa)**:
   - Chỉ giữ lại phần bộ mã hóa với cơ chế **Bidirectional Self-Attention** (mỗi token quan sát đồng thời ngữ cảnh cả bên trái lẫn bên phải).
   - Được tiền huấn luyện bằng bài toán **Masked Language Modeling (MLM)** — che ngẫu nhiên một tỷ lệ token (thường 15%) và buộc mô hình dự đoán lại từ ngữ cảnh hai chiều.
   - **Điểm mạnh với ABSA**: Biểu diễn ngữ cảnh ở mức từng token cực kỳ sắc nét, phù hợp cho bài toán **gán nhãn chuỗi (Token Classification / BIO tagging)** và phân loại theo vị trí. Quá trình suy luận chỉ cần **một lượt truyền thẳng duy nhất ($O(1)$ bước giải mã)** nên tốc độ rất nhanh và không bao giờ sinh sai cú pháp đầu ra.

2. **Nhánh Encoder-Decoder / Seq2Seq (ví dụ: T5, mT5, Flan-T5, BART)**:
   - Gồm đầy đủ **Encoder** (mã hóa hai chiều câu đầu vào) và **Decoder** (sinh chuỗi đích tự hồi quy từ trái sang phải thông qua Masked Self-Attention và Cross-Attention sang đầu ra Encoder).
   - Được tiền huấn luyện bằng bài toán khôi phục văn bản bị che/nhiễu (Span Corruption trên T5/mT5 hoặc Denoising Autoencoder trên BART).
   - **Điểm mạnh với ABSA**: Cực kỳ linh hoạt — có thể quy đổi mọi bài toán trích xuất phức tạp (kể cả khía cạnh ẩn `NULL` hay đa cực tính) về bài toán sinh chuỗi văn bản dạng `(aspect, polarity); ...` mà không cần thiết kế tầng phân loại phức tạp. Tuy nhiên, nhược điểm là suy luận chậm hơn do sinh tuần tự từng token ($O(T)$ bước) và có nguy cơ sinh thừa từ không tồn tại trong câu gốc (hallucination).

> **[VỊ TRÍ CHÈN ẢNH — Hình 2.1]** Tệp ảnh: `docs/report_figures/fig2_1_encoder_vs_seq2seq.png`

![Hình 2.1: So sánh hai nhánh kiến trúc Transformer Encoder-only và Encoder-Decoder](report_figures/fig2_1_encoder_vs_seq2seq.png)

*Hình 2.1: Cấu trúc và cơ chế suy luận khác biệt giữa nhánh Encoder-only (XLM-RoBERTa) và nhánh Encoder-Decoder (mT5, Flan-T5, BART).*

---

## 2.2. Các mô hình nền tảng được khảo sát trong đồ án

Để đánh giá khách quan giữa hai nhánh kiến trúc cũng như giữa mô hình đa ngôn ngữ và mô hình chuyên biệt tiếng Anh, đồ án khảo sát bốn mô hình nền tảng phổ biến từ hệ sinh thái Hugging Face. Các thông số kỹ thuật thực tế (trích xuất trực tiếp từ tệp cấu hình checkpoint của dự án) được tổng hợp tại Bảng 2.1.

| Mô hình (Checkpoint) | Kiến trúc | Phạm vi ngôn ngữ | Số tham số | Kích thước từ vựng | Số tầng / Chiều ẩn / Heads |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`xlm-roberta-base`** | Encoder-only | Đa ngôn ngữ (100 ngôn ngữ, CC100) | ~278M | 250.002 | 12 lớp / $d=768$ / 12 heads |
| **`google/mt5-small`** | Encoder-Decoder | Đa ngôn ngữ (101 ngôn ngữ, mC4) | ~300M | 250.112 | 8 Enc + 8 Dec / $d=512$ / 6 heads |
| **`google/flan-t5-small`** | Encoder-Decoder | Chủ yếu Tiếng Anh (Instruction-tuned) | ~77M | 32.128 | 8 Enc + 8 Dec / $d=512$ / 6 heads |
| **`facebook/bart-base`** | Encoder-Decoder | Tiếng Anh (Denoising Autoencoder) | ~139M | 50.265 | 6 Enc + 6 Dec / $d=768$ / 12 heads |

*Bảng 2.1: So sánh thông số kiến trúc của 4 mô hình nền tảng sử dụng trong đồ án.*

### 2.2.1. XLM-RoBERTa (`xlm-roberta-base`)
XLM-RoBERTa (Conneau và cộng sự, 2020) là phiên bản đa ngôn ngữ của RoBERTa, được tiền huấn luyện trên tập dữ liệu khổng lồ **2,5 TB văn bản sạch từ CommonCrawl (CC100)** bao phủ 100 ngôn ngữ — trong đó tiếng Anh, tiếng Việt và tiếng Trung đều thuộc nhóm ngôn ngữ có lượng dữ liệu huấn luyện rất lớn. Mô hình sử dụng bộ tách từ **SentencePiece (Unigram)** với 250.002 token dùng chung cho tất cả ngôn ngữ mà không cần tách từ theo khoảng trắng trước. Nhờ không gian biểu diễn ngữ nghĩa được căn chỉnh xuyên ngôn ngữ (cross-lingual representation space) và kích thước chiều ẩn lớn ($d = 768$, 12 tầng), XLM-R là nền tảng lý tưởng cho kiến trúc **2-Head Hard Parameter Sharing** của đồ án.

### 2.2.2. mT5 (`google/mt5-small`)
mT5 (Xue và cộng sự, 2021) là biến thể đa ngôn ngữ của mô hình T5, được tiền huấn luyện trên kho ngữ liệu mC4 (101 ngôn ngữ) theo chiến lược Span Corruption. Điểm kỹ thuật rất đáng lưu ý ở `mT5-small` là dù tổng số tham số lên tới ~300M, nhưng do bảng từ vựng khổng lồ (**250.112 token × 512 chiều × 2 bảng embedding đầu vào/đầu ra**), phần lớn tham số (~256M) nằm ở tầng Embedding, trong khi phần thân Transformer thực tế chỉ có khoảng ~44M tham số ($d = 512$, 6 heads). Ngoài ra, `mT5` nổi tiếng dễ bị tràn số (`NaN`) khi huấn luyện với `fp16` trên một số GPU đời cũ (đã gặp thực tế trên GTX 1650 trong quá trình thử nghiệm), nên cần tắt `fp16` khi fine-tune.

### 2.2.3. Flan-T5 (`google/flan-t5-small`)
Flan-T5 (Chung và cộng sự, 2022) chia sẻ cấu trúc tương đồng với T5-small (8 lớp Encoder + 8 lớp Decoder, $d=512$) nhưng có từ vựng gọn nhẹ chuyên cho tiếng Anh (**32.128 token**, tổng chỉ ~77M tham số) và đặc biệt đã được **tinh chỉnh theo chỉ dẫn (Instruction Fine-Tuning)** trên hơn 1.800 tác vụ NLP khác nhau. Nhờ đó, dù nhỏ hơn `mT5-small` gần 4 lần, `Flan-T5-small` lại sở hữu khả năng sinh chuỗi có cấu trúc và hiểu ngữ nghĩa cảm xúc tiếng Anh rất tốt, đóng vai trò một mốc đối chứng gọn nhẹ rất thú vị ở Chương 4.

### 2.2.4. BART (`facebook/bart-base`)
BART (Lewis và cộng sự, 2020) kết hợp bộ mã hóa hai chiều giống BERT với bộ giải mã tự hồi quy giống GPT (6 lớp Encoder + 6 lớp Decoder, chiều ẩn lớn $d = 768$, 12 heads, tổng ~139M tham số). Mô hình được tiền huấn luyện bằng cách làm nhiễu văn bản đầu vào (xóa token, đảo vị trí câu, che đoạn văn bản) rồi buộc Decoder tái tạo lại câu gốc. Nhờ có chiều ẩn 768 và bộ từ vựng tiếng Anh BPE (50.265 token) sắc nét, `BART-base` thường đạt kết quả rất cao trên các bài toán trích xuất và sinh chuỗi tiếng Anh, được dùng trong đồ án làm **mốc trần đơn ngữ tiếng Anh (English upper-bound benchmark)** đồng thời làm đối chứng cho thất bại khi chuyển giao sang ngôn ngữ khác.

---

## 2.3. Học đa tác vụ (Multi-Task Learning) và Chuyển giao tri thức (Transfer Learning)

### 2.3.1. Học đa tác vụ (Multi-Task Learning — MTL) cho UABSA
Bản chất của UABSA là giải quyết đồng thời hai tác vụ có liên hệ mật thiết với nhau: **Trích xuất khía cạnh (AE)** và **Phân loại cảm xúc (ASC)**. Nếu giải quyết rời rạc bằng hai mô hình độc lập (Pipeline: Mô hình 1 tìm khía cạnh → Mô hình 2 phân loại cảm xúc), hệ thống gặp hai nhược điểm: tốn gấp đôi bộ nhớ/thời gian suy luận và sai số từ Mô hình 1 sẽ lan truyền sang Mô hình 2 mà không thể phản hồi ngược để điều chỉnh.

**Học đa tác vụ (Multi-Task Learning)** khắc phục điều này bằng cách chia sẻ biểu diễn đặc trưng giữa các tác vụ, giúp tín hiệu đạo hàm (gradient) từ tác vụ cảm xúc hỗ trợ mô hình nhận diện chính xác hơn đâu là khía cạnh mang ý kiến (và ngược lại). Trong đồ án này, hai cơ chế MTL đại diện cho hai trường phái hiện đại được hiện thực hóa và so sánh trực diện (minh họa tại Hình 2.2):

1. **Hard Parameter Sharing (Chia sẻ tham số cứng — áp dụng cho XLM-R 2-Head)**:
   - Toàn bộ các tầng của bộ mã hóa `xlm-roberta-base` được chia sẻ chung giữa các tác vụ.
   - Phía trên bộ mã hóa gắn các tầng tuyến tính nhẹ chuyên biệt cho từng nhiệm vụ: **Head 1** gán nhãn ranh giới `O / B-ASP / I-ASP`, **Head 2** phân loại cảm xúc `pos / neg / neu` trên các token khía cạnh, và **Head phụ NULL** trên vector `[CLS]` dự đoán khía cạnh ẩn cấp câu.
   - Hàm mất mát tổng là tổ hợp tuyến tính của các thành phần, cập nhật đồng thời bộ mã hóa dùng chung trong mỗi bước lan truyền ngược.

2. **Unified Generative Text-to-Text (Sinh chuỗi hợp nhất — áp dụng cho mT5 / Flan-T5 / BART)**:
   - Không tách riêng các đầu phân loại, mà gộp cả hai tác vụ AE và ASC vào một chuỗi văn bản đích có định dạng chuẩn: `(aspect_1, polarity_1); (aspect_2, polarity_2)`.
   - Toàn bộ Encoder và Decoder cùng tối ưu một hàm mất mát Cross-Entropy trên chuỗi token đích (với kỹ thuật *Teacher Forcing* khi huấn luyện).

> **[VỊ TRÍ CHÈN ẢNH — Hình 2.2]** Tệp ảnh: `docs/report_figures/fig2_2_mtl_hard_sharing_vs_gen.png`

![Hình 2.2: Hai hướng tiếp cận Multi-Task Learning cho UABSA](report_figures/fig2_2_mtl_hard_sharing_vs_gen.png)

*Hình 2.2: So sánh cơ chế Học đa tác vụ theo hướng Hard Parameter Sharing (XLM-R 2-Head + NULL Head) và hướng Unified Generative Text-to-Text (mT5 / Flan-T5 / BART).*

### 2.3.2. Học chuyển giao (Transfer Learning) và Chuyển giao xuyên ngôn ngữ
Toàn bộ các mô hình trong đồ án đều áp dụng quy trình **Fine-tuning toàn bộ tham số (Full Fine-tuning)** từ trọng số tiền huấn luyện sang bài toán UABSA. Ở góc độ đa ngôn ngữ, đồ án khảo sát ba kịch bản chuyển giao thực tế:
- **Zero-shot Cross-lingual Transfer (`EN → VI`, `EN → ZH`)**: Mô hình chỉ được fine-tune trên dữ liệu tiếng Anh, sau đó mang đi dự đoán trực tiếp trên tập test tiếng Việt và tiếng Trung mà không hề thấy mẫu gán nhãn nào của hai ngôn ngữ này. Kịch bản này kiểm tra năng lực biểu diễn xuyên ngôn ngữ nội tại của mô hình tiền huấn luyện.
- **Monolingual Fine-tuning (`VI → VI`)**: Mô hình chỉ học trên dữ liệu đơn ngữ tiếng Việt.
- **Joint Multilingual Fine-tuning (`EN + VI + ZH → EN / VI / ZH`)**: Huấn luyện một mô hình duy nhất trên dữ liệu gộp của cả ba ngôn ngữ, cho phép tri thức ngữ nghĩa và cấu trúc đánh giá từ tiếng Anh, tiếng Việt và tiếng Trung hỗ trợ lẫn nhau (positive cross-lingual transfer).

---

## 2.4. Bài toán mất cân bằng nhãn và kỹ thuật Weighted Cross-Entropy

Trong bài toán phân loại nhiều lớp có sự chênh lệch lớn về tần suất (như lớp `neutral` chỉ chiếm ~4,2% so với ~70% của `positive`), hàm mất mát Cross-Entropy chuẩn:

$$\mathcal{L}_{\text{CE}} = -\frac{1}{N} \sum_{i=1}^{N} \log P(y_i \mid x_i)$$

đối xử công bằng với mọi mẫu dữ liệu, dẫn đến tổng đóng góp đạo hàm của lớp đa số (`positive`) lấn át hoàn toàn lớp thiểu số (`neutral`). Hệ quả là mô hình hội tụ vào chiến lược “an toàn” là chỉ dự đoán `positive` và `negative`.

Để khắc phục mà không cần nhân bản dữ liệu gây quá khớp (overfitting) hoặc kéo dài thời gian huấn luyện, đồ án áp dụng **Hàm mất mát Cross-Entropy có trọng số điều tiết (Smoothed Weighted Cross-Entropy)**:

$$\mathcal{L}_{\text{WCE}} = -\frac{1}{N} \sum_{i=1}^{N} w_{y_i} \log P(y_i \mid x_i)$$

trong đó trọng số của lớp $c \in \{\text{positive}, \text{negative}, \text{neutral}\}$ được tính theo công thức lũy thừa điều tiết với siêu tham số `power` ($\alpha \in [0, 1]$):

$$w_c = \left(\frac{\max_{k} N_k}{N_c}\right)^{\alpha}$$

Ý nghĩa trực quan của siêu tham số $\alpha$ (`power`):
- Khi $\alpha = 0$: $w_c = 1$ với mọi lớp (quay về Cross-Entropy chuẩn).
- Khi $\alpha = 1$: Trọng số nghịch đảo tuyến tính với tần suất (trên tập EN, `neutral` bị nhân tới ~15 lần → dễ gây quá phạt, dự đoán thừa `neutral` và làm sụt giảm mạnh `Micro-F1`).
- Khi $\alpha = 0,3$ (giá trị tối ưu tìm được qua thực nghiệm trong đồ án): Trọng số được làm mượt đáng kể — trên tập train EN (`positive=3.145`, `negative=1.229`, `neutral=208`), trọng số thực tế là $w_{\text{pos}} = 1,00$, $w_{\text{neg}} = 1,33$, $w_{\text{neu}} = 2,26$. Mức phạt vừa đủ để kéo mô hình chú ý đến lớp `neutral` mà không phá vỡ ranh giới quyết định của hai lớp chính.

Kỹ thuật này được cài đặt thống nhất cho cả hai nhánh kiến trúc:
- Với **XLM-R 2-Head** (`src/train_xlmr.py`): Truyền trực tiếp vector trọng số 3 lớp `sent_class_weights` vào `F.cross_entropy` của Sentiment Head và vector 4 lớp `null_class_weights` vào NULL Head.
- Với **Seq2Seq** (`src/train.py`): Xây dựng vector trọng số có kích thước bằng toàn bộ từ vựng (`vocab_size`), mặc định bằng `1,0` cho mọi token thông thường và **chỉ gán trọng số $w_c$ đúng vào token đặc trưng của từ cảm xúc** (`positive`, `negative`, `neutral`), tránh ảnh hưởng đến xác suất sinh các từ khía cạnh hay dấu câu.

---

## 2.5. Công nghệ, thư viện và hạ tầng triển khai

Toàn bộ hệ thống được xây dựng bằng ngôn ngữ **Python 3.11** trên kiến trúc mô-đun hóa rõ ràng giữa tiền xử lý dữ liệu (`src/build_multi_domain.py`), nạp dữ liệu (`src/dataset.py`, `src/dataset_xlmr.py`), huấn luyện (`src/train.py`, `src/train_xlmr.py`), đánh giá thống nhất (`src/metrics.py`, `src/evaluate_*.py`) và ứng dụng web (`app.py`). Bảng 2.2 tóm tắt các công nghệ và hạ tầng sử dụng thực tế.

| Nhóm công nghệ | Công cụ / Thư viện | Vai trò trong dự án |
| :--- | :--- | :--- |
| **Framework Học sâu** | PyTorch (`torch`), CUDA | Xây dựng kiến trúc `XLMRMultiTaskABSA`, vòng lặp huấn luyện, AMP (`fp16`), Gradient Accumulation và Gradient Clipping. |
| **Mô hình ngôn ngữ** | Hugging Face `transformers`, `sentencepiece` | Nạp checkpoint tiền huấn luyện (`xlm-roberta-base`, `mt5-small`, `flan-t5-small`, `bart-base`), Fast Tokenizer với `offset_mapping`, bộ lập lịch tốc độ học `get_linear_schedule_with_warmup`. |
| **Đánh giá & Xử lý dữ liệu** | `editdistance`, `numpy`, `pandas` | Tính toán độ đo UABSA (Exact Match, Micro/Macro-F1, Per-domain, Confusion Matrix), hỗ trợ fuzzy matching nhãn cảm xúc và kiểm toán số liệu. |
| **Trực quan hóa & Web Demo** | `streamlit`, `plotly`, `matplotlib` | Xây dựng ứng dụng web 4 tab (`app.py`), tô màu khía cạnh HTML trực quan trên EN/VI/ZH và sinh bộ biểu đồ báo cáo 300 DPI. |
| **Hạ tầng huấn luyện** | GPU cục bộ (GTX 1650) & Cloud GPU (Kaggle P100 / Colab T4) | GPU cục bộ phục vụ kiểm thử, chạy các đợt `mT5-small` đơn ngữ EN (`baseline_e8_s42`, `weighted_loss_s42`, `wl_p03_e8_s42`); Cloud GPU P100 (16GB VRAM) qua `notebooks/train_final_cloud.ipynb` phục vụ huấn luyện các mô hình đa ngôn ngữ (`XLM-R 2-Head`, `mT5-multi`) và đối chứng (`BART-base`, `Flan-T5-small`). |

*Bảng 2.2: Tổng hợp công nghệ, thư viện và hạ tầng phần cứng sử dụng trong đồ án.*

---

# CHƯƠNG 3: PHÂN TÍCH DỮ LIỆU VÀ THIẾT KẾ MÔ HÌNH / HỆ THỐNG

## 3.1. Bộ dữ liệu M-ABSA và quy trình xây dựng tập đa miền – đa ngôn ngữ

### 3.1.1. Nguồn dữ liệu M-ABSA và đặc điểm dịch song ngữ
Đồ án sử dụng bộ dữ liệu chuẩn **M-ABSA** (Multilingual Aspect-Based Sentiment Analysis) đặt tại thư mục `M-ABSA/data/`. Mỗi dòng dữ liệu gốc có định dạng chuẩn ngăn cách bằng chuỗi `####`:

```text
<câu đánh giá>####[('<khía cạnh>', '<danh mục>', '<cực tính>'), ...]
```

Từ 7 lĩnh vực có trong M-ABSA, đồ án lựa chọn **ba miền phổ biến và có cấu trúc nhãn đồng nhất nhất** là **Hotel (Khách sạn)**, **Laptop (Máy tính xách tay)** và **Restaurant (Nhà hàng)** trên **ba ngôn ngữ** gồm **Tiếng Anh (EN)**, **Tiếng Việt (VI)** và **Tiếng Trung (ZH)**.

Một đặc điểm rất quan trọng cần lưu ý là **dữ liệu tiếng Việt (VI) và tiếng Trung (ZH) trong bộ M-ABSA được xây dựng bằng phương pháp dịch và chiếu nhãn (translation & label projection) từ bộ dữ liệu gốc tiếng Anh (SemEval)**. Đặc điểm này giúp số lượng mẫu và phân bố miền giữa ba ngôn ngữ gần như song song hoàn toàn, thuận lợi cho các thí nghiệm đối chứng đa ngôn ngữ; đồng thời cũng giải thích một cách tự nhiên vì sao kết quả thực nghiệm trên tiếng Việt thường thấp hơn tiếng Anh một chút: quá trình dịch máy đôi khi làm thay đổi cấu trúc cụm danh từ, gây lệch ranh giới khía cạnh hoặc khiến một số khía cạnh tường minh ở tiếng Anh bị biến mất và chuyển sang nhãn ẩn `NULL` trong bản tiếng Việt.

### 3.1.2. Quy trình tiền xử lý và trộn tập dữ liệu (`src/build_multi_domain.py`)
Để đảm bảo tính tái lập (reproducibility) và tránh thiên lệch miền (domain bias), toàn bộ quy trình xây dựng 4 tập dữ liệu thực nghiệm (`data/multi_domain`, `data/multi_domain_vi`, `data/multi_domain_zh` và `data/multilingual_en_vi_zh`) được tự động hóa hoàn toàn trong tệp `src/build_multi_domain.py` qua 4 bước:

1. **Đọc và kiểm tra cú pháp từng dòng**: Tách câu và danh sách nhãn bộ ba bằng `split("####", 1)` và phân tích cấu trúc Python bằng `ast.literal_eval`. Những dòng bị lỗi cú pháp do quá trình dịch/chiếu nhãn trong bản gốc (thiếu dấu ngoặc hoặc lỗi ký tự thoát) được ghi cảnh báo và loại bỏ an toàn.
2. **Loại bỏ nhãn xung đột (`conflict`)**: Trong dữ liệu SemEval/M-ABSA gốc đôi khi xuất hiện cực tính `conflict` với số lượng rất nhỏ (ví dụ 1 triplet trong tập tiếng Anh). Hàm `parse_mabsa_file(..., drop_conflict=True)` lọc bỏ các bộ ba mang nhãn `conflict` để giữ sạch không gian 3 lớp chuẩn `{positive, negative, neutral}`.
3. **Ghép theo từng phân vùng và xáo trộn cố định (`seed=42`)**: Ghép riêng từng phân vùng `train`, `dev`, `test` của 3 miền (tuyệt đối không gộp chung rồi chia lại để tránh rò rỉ dữ liệu giữa `train` và `test`), sau đó xáo trộn ngẫu nhiên với `random.seed(42)`.
4. **Lưu kèm thẻ truy vết miền và ngôn ngữ**: Song song với `{split}.txt`, script sinh thêm hai tệp `{split}_domains.txt` và `{split}_langs.txt` có cùng số dòng, cho phép hệ thống đánh giá (`src/metrics.py`) bóc tách chính xác hiệu năng theo từng miền và từng ngôn ngữ sau khi suy luận.

Bảng 3.1 thống kê kết quả lọc dòng lỗi định dạng từ dữ liệu thô M-ABSA của ba ngôn ngữ.

| Ngôn ngữ | Tổng dòng thô (3 miền × 3 split) | Dòng lỗi cú pháp bị loại | Số câu sạch còn lại |
| :---: | :---: | :---: | :---: |
| **Tiếng Anh (EN)** | 6.393 | 0 | **6.393** |
| **Tiếng Việt (VI)** | 6.393 | 9 | **6.384** |
| **Tiếng Trung (ZH)** | 6.393 | 12 | **6.381** |
| **Tổng (EN + VI + ZH)** | **19.179** | **21** | **19.158** |

*Bảng 3.1: Thống kê số dòng lỗi định dạng bị loại bỏ trong quá trình làm sạch dữ liệu nguồn M-ABSA.*

> **[VỊ TRÍ CHÈN ẢNH — Hình 3.1]** Tệp ảnh: `docs/report_figures/fig3_1_data_pipeline_multilingual.png`

![Hình 3.1: Quy trình xây dựng và trộn tập dữ liệu đa miền – đa ngôn ngữ](report_figures/fig3_1_data_pipeline_multilingual.png)

*Hình 3.1: Quy trình 4 bước từ nguồn M-ABSA thô đến bộ dữ liệu đa miền – đa ngôn ngữ sạch gồm 19.158 câu và 23.526 cặp UABSA chuẩn hóa.*

---

## 3.2. Phân tích khám phá dữ liệu (EDA) toàn diện

Toàn bộ số liệu thống kê trong mục này được trích xuất trực tiếp từ các tệp dữ liệu thực tế qua script kiểm toán `scripts/audit_report_data.py` (lưu tại `results/verified/data_stats.json`). Cần phân biệt rõ hai đơn vị đếm quan trọng trong bài toán UABSA:
- **Triplets gốc**: Số bộ ba `(aspect, category, polarity)` trong tệp dữ liệu. Một câu có thể chứa hai bộ ba có cùng `aspect` và `polarity` nhưng khác `category` (ví dụ `(food, FOOD#QUALITY, positive)` và `(food, FOOD#STYLE_OPTIONS, positive)`).
- **Cặp UABSA duy nhất (Unique Pairs)**: Khi chuyển sang tác vụ UABSA `(aspect, polarity)` theo từng câu, các cặp trùng lặp trong cùng một câu được gộp thành tập hợp (`set`). Do đó, tổng số cặp UABSA luôn nhỏ hơn tổng số triplets gốc (ví dụ trên tập Test EN: **2.531 triplets → 2.185 cặp UABSA**).

### 3.2.1. Thống kê tổng quan 4 tập dữ liệu thực nghiệm
Bảng 3.2 trình bày đầy đủ quy mô của 3 tập đơn ngữ (`en`, `vi`, `zh`) và tập trộn đa ngôn ngữ (`multilingual_en_vi_zh`).

| Tập dữ liệu | Split | Số câu | Triplets gốc | Cặp UABSA | Pos (cặp) | Neg (cặp) | Neu (cặp) | Độ dài TB (ký tự) | Khía cạnh duy nhất |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EN** (`multi_domain`) | Train | 3.783 | 5.377 | 4.582 | 3.145 | 1.229 | 208 | 74,3 | 1.156 |
| | Dev | 950 | 1.301 | 1.115 | 743 | 310 | 62 | 74,4 | 404 |
| | Test | 1.660 | 2.531 | 2.185 | 1.579 | 511 | 95 | 73,6 | 614 |
| **VI** (`multi_domain_vi`) | Train | 3.778 | 5.362 | 4.514 | 3.084 | 1.222 | 208 | 77,1 | 1.101 |
| | Dev | 950 | 1.301 | 1.084 | 714 | 308 | 62 | 77,8 | 382 |
| | Test | 1.656 | 2.526 | 2.176 | 1.571 | 510 | 95 | 76,1 | 586 |
| **ZH** (`multi_domain_zh`) | Train | 3.778 | 5.366 | 4.576 | 3.142 | 1.226 | 208 | 25,1 | 1.097 |
| | Dev | 947 | 1.297 | 1.113 | 741 | 310 | 62 | 25,4 | 400 |
| | Test | 1.656 | 2.526 | 2.181 | 1.576 | 511 | 94 | 24,8 | 585 |
| **Multilingual** (`en+vi+zh`) | **Train** | **11.339** | **16.105** | **13.672** | **9.371** | **3.677** | **624** | **58,8** | **2.952** |
| | **Dev** | **2.847** | **3.899** | **3.312** | **2.198** | **928** | **186** | **59,2** | **1.088** |
| | **Test** | **4.972** | **7.583** | **6.542** | **4.726** | **1.532** | **284** | **58,2** | **1.602** |
| **Tổng Multilingual** | **All** | **19.158** | **27.587** | **23.526** | **16.295** | **6.137** | **1.094** | — | — |

*Bảng 3.2: Thống kê chi tiết 4 tập dữ liệu thực nghiệm (trích từ `results/verified/data_stats.json`).*

Từ Bảng 3.2, ta rút ra ba nhận xét quan trọng ảnh hưởng trực tiếp đến thiết kế mô hình:
1. **Độ dài câu và tham số `max_seq_len = 128`**: Độ dài trung bình của câu tiếng Anh là ~74 ký tự, tiếng Việt là ~77 ký tự và tiếng Trung chỉ ~25 ký tự (do mỗi Hán tự mang nghĩa của cả một từ/âm tiết). Thiết lập `max_seq_len = 128` token cho đầu vào và `max_target_len = 64` token cho đầu ra Seq2Seq bao phủ gần như trọn vẹn toàn bộ tập dữ liệu mà vẫn tiết kiệm VRAM.
2. **Độ cân bằng tuyệt đối theo ngôn ngữ và miền**: Ba ngôn ngữ EN, VI, ZH đóng góp xấp xỉ nhau (~33,3% mỗi ngôn ngữ). Tương tự, Bảng 3.3 cho thấy ba miền Hotel, Laptop, Restaurant cũng đạt tỷ lệ cân bằng gần **1 : 1 : 1** ở cả Train, Dev và Test.
3. **Mất cân bằng cực tính rất nghiêm trọng**: Trên toàn bộ 23.526 cặp UABSA của tập Đa ngôn ngữ, `positive` chiếm **69,26%** (16.295 cặp), `negative` chiếm **26,09%** (6.137 cặp), còn `neutral` chỉ chiếm vỏn vẹn **4,65%** (1.094 cặp; riêng trên tập Test chỉ chiếm **4,34%** với 284 cặp). Tỷ lệ chênh lệch giữa `positive` và `neutral` lên tới khoảng **15 : 1**.

### 3.2.2. Phân bố theo miền và các đặc thù dữ liệu quan trọng
Bảng 3.3 phân rã số lượng câu và phân bố cực tính (tính theo triplets) của từng miền trong tập Đa ngôn ngữ.

| Miền | Train (câu) | Dev (câu) | Test (câu) | Tổng câu | Pos (Train / Test) | Neg (Train / Test) | Neu (Train / Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hotel** | 3.763 | 924 | 1.751 | 6.438 (33,6%) | 3.990 / 2.470 | 758 / 396 | 126 / 57 |
| **Laptop** | 3.790 | 978 | 1.596 | 6.364 (33,2%) | 3.322 / 1.410 | 1.617 / 735 | 333 / 126 |
| **Restaurant** | 3.786 | 945 | 1.625 | 6.356 (33,2%) | 4.100 / 1.742 | 1.673 / 528 | 186 / 119 |
| **Tổng cộng** | **11.339** | **2.847** | **4.972** | **19.158 (100%)** | **11.412 / 5.622** | **4.048 / 1.659** | **645 / 302** |

*Bảng 3.3: Phân bố số câu và cực tính theo 3 miền trên tập Đa ngôn ngữ (`multilingual_en_vi_zh`).*

Đáng chú ý, miền **Hotel** có mức độ lệch cảm xúc cực đoan nhất: số nhãn `positive` gấp hơn **6 lần** `negative` và gấp hơn **43 lần** `neutral` trên tập Test (2.470 vs 57). Ngược lại, miền **Laptop** có tỷ lệ `negative` và `neutral` cao hơn rõ rệt do người dùng đánh giá thiết bị công nghệ thường mô tả thông số kỹ thuật khách quan hoặc phàn nàn lỗi phần cứng.

> **[VỊ TRÍ CHÈN ẢNH — Hình 3.2]** Tệp ảnh: `docs/report_figures/fig3_2_eda_domain_and_polarity.png`

![Hình 3.2: Phân bố câu theo 3 miền và mất cân bằng cực tính trên tập Đa ngôn ngữ](report_figures/fig3_2_eda_domain_and_polarity.png)

*Hình 3.2: Biểu đồ phân bố cân bằng 1:1:1 theo 3 miền (trái) và biểu đồ mất cân bằng nghiêm trọng theo 3 lớp cảm xúc cùng tỷ lệ khía cạnh ẩn NULL (phải) trên tập Đa ngôn ngữ 19.158 câu.*

Ngoài mất cân bằng cảm xúc, quá trình kiểm toán dữ liệu còn phát hiện ba đặc thù quan trọng cần báo cáo minh bạch (Bảng 3.4):

| Tập dữ liệu | Tỷ lệ cặp `NULL` (Train / Test) | Câu không có nhãn (Train / Dev / Test) | Câu trùng nguyên văn với Train (Dev / Test) |
| :--- | :---: | :---: | :---: |
| **Tiếng Anh (EN)** | 22,89% / **23,52%** (514 cặp) | 298 / 120 / **0** | 3 / 6 (0,36%) |
| **Tiếng Việt (VI)** | 26,30% / **26,79%** (583 cặp) | 298 / 120 / **0** | 13 / 15 (0,91%) |
| **Tiếng Trung (ZH)** | 23,01% / **23,57%** (514 cặp) | 298 / 120 / **0** | 16 / 17 (1,03%) |
| **Multilingual** | 24,06% / **24,63%** (1.611 cặp) | 894 / 360 / **0** | 32 / 38 (0,76%) |

*Bảng 3.4: Thống kê khía cạnh ẩn `NULL`, câu không có nhãn và tỷ lệ câu ngắn trùng lặp nguyên văn giữa Train và Test.*

- **Khía cạnh ẩn `NULL` chiếm gần 1/4 tập Test**: Tỷ lệ cặp `NULL` trên tập Test là **23,52%** ở EN (514 cặp), **23,57%** ở ZH (514 cặp) và tăng lên **26,79%** ở VI (583 cặp — tăng thêm 69 cặp `NULL` so với EN do hiện tượng dịch sang tiếng Việt đôi khi làm khía cạnh tường minh trở nên ẩn). Điều này khẳng định việc bổ sung **NULL Head** trong kiến trúc XLM-R là quyết định thiết kế sống còn.
- **Câu không có nhãn (empty-label sentences)**: Trong tập Train và Dev có một lượng câu không chứa nhãn (298 câu Train, 120 câu Dev mỗi ngôn ngữ — chủ yếu thuộc miền Hotel), trong khi tập Test có **0 câu rỗng**. Việc giữ lại các câu này giúp mô hình học cách không sinh bừa cảm xúc khi câu chỉ mang tính tường thuật.
- **Trùng lặp câu ngắn giữa Train và Test**: Có một tỷ lệ rất nhỏ (<1,1%) các câu đánh giá siêu ngắn lặp lại nguyên văn (như *“Great location!”*, *“Rất tốt!”*) vốn có sẵn trong phân chia gốc của SemEval/M-ABSA. Đồ án giữ nguyên phân chia chuẩn của bộ dữ liệu để đảm bảo khả năng đối chiếu.

---

## 3.3. Thiết kế mô hình nhánh 1: XLM-RoBERTa 2-Head Hard Parameter Sharing (+ NULL Head)

Đây là kiến trúc trọng tâm do đồ án tự thiết kế và cài đặt trong hai tệp `src/model_xlmr.py` và `src/dataset_xlmr.py`, nhằm khắc phục đồng thời ba nhược điểm của hướng Seq2Seq trên dữ liệu đa ngôn ngữ: tốc độ sinh chậm, lỗi sinh thừa khía cạnh (hallucination) và dung lượng thân mạng nhỏ của `mT5-small`.

### 3.3.1. Kiến trúc mạng và các đầu phân loại (`src/model_xlmr.py`)
Cho một câu đầu vào đã được tách token bằng Fast Tokenizer của `xlm-roberta-base` với độ dài tối đa $L = 128$, đầu vào qua bộ mã hóa chia sẻ (Shared Encoder, 12 lớp Transformer, $H = 768$) và tầng Dropout ($p = 0,1$) thu được ma trận biểu diễn ngữ cảnh chuỗi $\mathbf{H} \in \mathbb{R}^{B \times L \times 768}$ và vector đại diện câu tại vị trí token đầu câu `<s>` (`[CLS]`): $\mathbf{h}_{\text{CLS}} = \mathbf{H}[:, 0, :] \in \mathbb{R}^{B \times 768}$.

Từ biểu diễn dùng chung này, mô hình phân nhánh ra ba tầng tuyến tính (Linear Projection) hoạt động song song:
1. **Head 1 — BIO Token Classification Head (Tác vụ AE)**: $\text{Linear}(768 \rightarrow 3)$ áp dụng lên từng token trong $\mathbf{H}$ để phân loại vào 3 nhãn `O` (0), `B-ASP` (1 — token bắt đầu khía cạnh) và `I-ASP` (2 — token tiếp theo của khía cạnh). Các token đặc biệt và padding được gán nhãn `-100` để bỏ qua khi tính loss.
2. **Head 2 — Aspect-Token Sentiment Head (Tác vụ ASC)**: $\text{Linear}(768 \rightarrow 3)$ áp dụng lên $\mathbf{H}$ để dự đoán cực tính `positive` (0), `negative` (1) hoặc `neutral` (2). Điểm thiết kế quan trọng là **chỉ các token thuộc về khía cạnh (`B-ASP`, `I-ASP`) mới mang nhãn cảm xúc hợp lệ**; toàn bộ các token nền `O` đều được gán `-100`. Nhờ đó, Head 2 tập trung 100% năng lực vào việc phân biệt sắc thái cảm xúc của đúng khía cạnh mà không bị loãng bởi các từ nền.
3. **Head phụ — Sentence-level NULL Head (Xử lý khía cạnh ẩn)**: $\text{Linear}(768 \rightarrow 4)$ áp dụng lên vector $\mathbf{h}_{\text{CLS}}$ để phân loại xem câu có chứa khía cạnh ẩn hay không và cực tính là gì: `none` (0), `positive` (1), `negative` (2), `neutral` (3).

> **[VỊ TRÍ CHÈN ẢNH — Hình 3.3]** Tệp ảnh: `docs/report_figures/fig3_3_xlmr_2head_architecture.png`

![Hình 3.3: Kiến trúc chi tiết XLM-RoBERTa 2-Head Hard Parameter Sharing (+ NULL Head)](report_figures/fig3_3_xlmr_2head_architecture.png)

*Hình 3.3: Sơ đồ chi tiết kiến trúc `XLMRMultiTaskABSA` gồm bộ mã hóa `xlm-roberta-base` dùng chung và 3 đầu phân loại song song (BIO Head, Sentiment Head và NULL Head).*

### 3.3.2. Hàm mất mát đa tác vụ tổng hợp (Joint Multi-Task Loss)
Trong quá trình huấn luyện (`src/model_xlmr.py`), ba đầu phân loại được tối ưu đồng thời qua hàm mất mát tổng hợp:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BIO}} + \lambda_{\text{sent}} \cdot \mathcal{L}_{\text{sent}}(\mathbf{w}_{\text{sent}}) + \lambda_{\text{null}} \cdot \mathcal{L}_{\text{null}}(\mathbf{w}_{\text{null}})$$

Trong cấu hình thực nghiệm chuẩn của đồ án:
- $\lambda_{\text{sent}} = 1,0$ và $\lambda_{\text{null}} = 0,5$ (giữ cân bằng giữa trích xuất khía cạnh hiện, phân loại cảm xúc và nhận diện khía cạnh ẩn).
- $\mathbf{w}_{\text{sent}}$ và $\mathbf{w}_{\text{null}}$ là vector trọng số lớp tính theo công thức điều tiết $w_c = (\max_k N_k / N_c)^{0,3}$ (`power = 0,3`) trực tiếp trên tập huấn luyện để khắc phục mất cân bằng lớp `neutral` và cân bằng lớp `none` của NULL Head.
- Riêng trong những mini-batch hiếm gặp không có bất kỳ token khía cạnh hiện nào (toàn bộ `sent_labels == -100`), thành phần $\mathcal{L}_{\text{sent}}$ được đặt an toàn về `0,0` để tránh lỗi chia cho 0 (`NaN`).

### 3.3.3. Thuật toán căn chỉnh ký tự → token đa ngôn ngữ (`src/dataset_xlmr.py`)
Một bài toán kỹ thuật khó khi huấn luyện mô hình BIO đa ngôn ngữ là **chuyển đổi từ chuỗi khía cạnh dạng văn bản sang chỉ số token** sao cho chạy mượt trên cả tiếng Anh, tiếng Việt (có dấu, nhiều âm tiết) và tiếng Trung (không có khoảng trắng). Nếu tách từ thủ công bằng `split(" ")`, tiếng Trung sẽ hỏng hoàn toàn.

Đồ án giải quyết bài toán này trong hàm `find_aspect_char_spans` kết hợp `return_offsets_mapping=True` của Fast Tokenizer qua 3 bước:
1. **Sắp xếp khía cạnh theo độ dài giảm dần**: Ưu tiên khớp các cụm khía cạnh dài trước (ví dụ `backlit keyboard` trước `keyboard`) và dùng mảng đánh dấu `occupied` theo vị trí ký tự để tránh chồng lấp span.
2. **Khớp vị trí ký tự linh hoạt**: Tìm vị trí chính xác `(char_start, char_end)` không phân biệt hoa/thường trong câu gốc; nếu chưa khớp do chênh lệch khoảng trắng (ví dụ dấu câu đã tách trong SemEval hoặc cụm từ tiếng Trung), chuyển sang khớp biểu thức chính quy bỏ khoảng trắng thừa (`re.sub(r"\s+", r"\s*", ...)`).
3. **Ánh xạ ký tự sang chỉ số token**: Mọi token có khoảng `[ts, te)` giao với `[char_start, char_end)` đều được gán nhãn: token đầu tiên là `B-ASP`, các token tiếp theo là `I-ASP`, và tất cả các token thuộc span đó đều nhận cùng nhãn cực tính `pid` ở `sent_labels`.

Kiểm toán thực tế từ `results/verified/span_alignment.json` (Bảng 3.5) chứng minh thuật toán căn chỉnh đạt độ bao phủ rất cao và đồng đều trên cả 3 ngôn ngữ:

| Tập dữ liệu | Khía cạnh hiện (Gold) | Tìm thấy trong câu | Căn chỉnh thành công sang Token | Tỷ lệ căn chỉnh (%) |
| :--- | :---: | :---: | :---: | :---: |
| **EN / Train** | 3.533 | 3.461 | 3.461 | **97,96%** |
| **EN / Test** | 1.671 | 1.634 | 1.634 | **97,79%** |
| **VI / Train** | 3.327 | 3.221 | 3.221 | **96,81%** |
| **VI / Test** | 1.593 | 1.535 | 1.534 | **96,30%** |
| **ZH / Train** | 3.523 | 3.437 | 3.437 | **97,56%** |
| **ZH / Test** | 1.667 | 1.632 | 1.632 | **97,90%** |

*Bảng 3.5: Tỷ lệ căn chỉnh span ký tự → token của kiến trúc XLM-R 2-Head trên 3 ngôn ngữ (trích từ `results/verified/span_alignment.json`).*

Khoảng 2%–3,7% khía cạnh không căn chỉnh được chủ yếu bắt nguồn từ lỗi gán nhãn/chính tả trong dữ liệu gốc M-ABSA (từ khía cạnh không xuất hiện nguyên dạng trong câu) hoặc trường hợp câu quá dài bị cắt nhẹ ở ngưỡng `max_len = 128` (chỉ xảy ra 1 trường hợp duy nhất trên tập `VI/Test`).

### 3.3.4. Thuật toán giải mã ngược ra chuỗi UABSA (`decode_xlmr_prediction`)
Tại thời điểm suy luận, mô hình duyệt tuần tự chuỗi dự đoán `bio_preds`: khi gặp nhãn `B-ASP` (hoặc `I-ASP` lẻ), hệ thống gom liên tiếp các token `I-ASP` kế tiếp, dùng bảng `offset_mapping` để cắt **nguyên văn chuỗi con từ câu gốc** `sentence[start_char:end_char].strip()` (đảm bảo không bao giờ bị lỗi ghép sai dấu tiếng Việt hay lỗi mất khoảng trắng). Cực tính cảm xúc của cả cụm khía cạnh được quyết định bằng **trung bình cộng vector logits (`mean`) của các token trong span** rồi lấy `argmax`. Cuối cùng, nếu `null_pred > 0`, hệ thống bổ sung cặp `(NULL, polarity)` và ghép tất cả thành chuỗi chuẩn `(aspect, polarity); ...` để chấm điểm công bằng 100% bằng chính `src/metrics.py` như các mô hình Seq2Seq.

---

## 3.4. Thiết kế mô hình nhánh 2: Seq2Seq Generative (mT5, Flan-T5, BART)

Nhánh thứ hai hiện thực hóa hướng **Unified Generative UABSA** trong `src/dataset.py` và `src/train.py`, áp dụng thống nhất cho ba kiến trúc `google/mt5-small`, `google/flan-t5-small` và `facebook/bart-base`.

### 3.4.1. Biểu diễn đầu vào – đầu ra và tiền xử lý
- **Đầu vào (Source)**: Câu đánh giá nguyên bản được mã hóa với `max_seq_len = 128`. Để hỗ trợ người dùng nhập câu tự nhiên trên ứng dụng web, hệ thống còn tích hợp tùy chọn chuẩn hóa dấu câu tiếng Anh (`normalize_english_spacing`).
- **Đầu ra đích (Target)**: Các nhãn bộ ba trong một câu được khử trùng lặp và định dạng thành chuỗi văn bản chuẩn:
  - Có đánh giá: `(food, positive); (service, negative)`
  - Khía cạnh ẩn: `(NULL, positive)`
  - Không có đánh giá: `None`
- **Tối ưu bộ nhớ khi huấn luyện**: Hàm `trim_batch` trong `src/engine.py` cắt động phần padding dư thừa theo câu dài nhất trong từng mini-batch thay vì giữ cố định độ dài 128/64, giúp tăng đáng kể tốc độ huấn luyện.

### 3.4.2. Token-level Weighted Cross-Entropy cho Seq2Seq
Điểm sáng tạo kỹ thuật ở nhánh Seq2Seq là hàm `polarity_token_weight_vector` trong `src/train.py`. Trong một chuỗi đích như `(Rooms, neutral)`, nếu nhân trọng số cho cả câu thì các token dấu ngoặc `(`, `,`, `)` và tên khía cạnh `Rooms` cũng bị khuếch đại loss một cách không cần thiết. Thay vào đó, đồ án kiểm tra cách bộ tokenizer tách cụm `"(x, " + polarity + ")"`, xác định đúng **ID của token đặc trưng mang nghĩa cảm xúc** (ví dụ `▁positive`, `negative`, `▁neutral`) và **chỉ gán trọng số $w_c$ lên đúng các token ID đó** trong vector trọng số `vocab_size` truyền vào `F.cross_entropy`.

Bảng 3.6 so sánh tổng hợp những điểm khác biệt cốt lõi trong thiết kế giữa hai nhánh mô hình.

| Tiêu chí thiết kế | Nhánh 1: XLM-R 2-Head (+ NULL Head) | Nhánh 2: Seq2Seq (mT5 / Flan-T5 / BART) |
| :--- | :--- | :--- |
| **Cơ chế trích xuất khía cạnh** | Gán nhãn chuỗi BIO + cắt chuỗi nguyên văn từ câu gốc | Sinh tự hồi quy từng token văn bản |
| **Xử lý khía cạnh ẩn `NULL`** | Đầu phân loại `[CLS]` 4 lớp riêng biệt | Tự học sinh chuỗi ký tự `"NULL"` |
| **Xử lý mất cân bằng `neutral`** | Weighted CE trên Sentiment Head & NULL Head (`p=0,3`) | Token-level Weighted CE đúng token cực tính (`p=0,3`) |
| **Độ phức tạp suy luận** | 1 lượt forward pass ($O(1)$ bước) — rất nhanh | Sinh tuần tự từng token ($O(T)$ bước) — chậm hơn |
| **Rủi ro sinh sai cú pháp / bịa từ** | Không có (khía cạnh luôn là chuỗi con của câu gốc) | Có thể sinh thừa hoặc biến đổi từ (ví dụ `television` → `TV`) |
| **Hạn chế thiết kế** | Mỗi câu chỉ gán tối đa 1 cực tính `NULL`; 1 span chỉ nhận 1 cực tính | Dễ bị nhiễu khi dữ liệu đa ngôn ngữ trên mô hình nhỏ |

*Bảng 3.6: So sánh chi tiết thiết kế kỹ thuật giữa hai nhánh kiến trúc trong đồ án.*

---

## 3.5. Bộ chỉ số đánh giá thống nhất (`src/metrics.py`)

Để đảm bảo mọi phép so sánh giữa 4 kiến trúc và 3 ngôn ngữ là **công bằng tuyệt đối**, toàn bộ dự đoán của cả nhánh XLM-R lẫn nhánh Seq2Seq đều được đưa về cùng định dạng chuỗi UABSA và chấm điểm bởi duy nhất mô-đun `src/metrics.py`.

1. **Bộ phân tích chuỗi (Parser)**: Sử dụng biểu thức chính quy `\((.*?)\)(?=\s*;\s*\(|\s*$)` kết hợp `rsplit(",", 1)` để xử lý an toàn cả những khía cạnh chứa dấu phẩy bên trong; chuẩn hóa chữ thường và khử trùng lặp thành tập hợp (`set`). Nếu mô hình Seq2Seq lỡ sinh sai chính tả nhẹ ở từ cảm xúc (khoảng cách chỉnh sửa Levenshtein $\le 2$ qua thư viện `editdistance`), hàm `fuzzy_match_polarity` tự động ánh xạ về nhãn hợp lệ gần nhất.
2. **Tiêu chí Exact Match và các chỉ số chính**: Một cặp dự đoán `(a, p)` chỉ được tính là đúng (True Positive) khi khớp chính xác tuyệt đối cả chuỗi khía cạnh `a` lẫn cực tính `p` trong tập nhãn chuẩn của câu đó. Từ tổng $TP$, tổng số cặp dự đoán $N_{\text{pred}}$ và tổng số cặp chuẩn $N_{\text{gold}}$, hệ thống tính:
   - **Micro Precision, Recall, F1 (Overall Micro-F1)**: Phản ánh hiệu năng tổng thể trên toàn bộ các cặp.
   - **Macro-F1 (3 lớp cảm xúc)**: Trung bình cộng F1 của `positive`, `negative` và `neutral`. Đây là chỉ số **then chốt** để kiểm chứng mô hình có thực sự nhận diện được lớp thiểu số `neutral` hay không, và được dùng làm tiêu chí chọn checkpoint tốt nhất (`--select_metric macro_f1`).
3. **Các chỉ số chẩn đoán chuyên sâu**:
   - **Aspect-only F1**: Đánh giá riêng khả năng trích xuất khía cạnh (bỏ qua cực tính).
   - **Polarity Accuracy on Matched Aspects**: Độ chính xác phân loại cảm xúc tính riêng trên những khía cạnh đã trích xuất đúng.
   - **Explicit-only F1 vs NULL-only F1**: Tách biệt rõ hiệu năng trên khía cạnh hiện và khía cạnh ẩn.
   - **Per-Domain Breakdown & Polarity Confusion Matrix**: Phân rã toàn bộ chỉ số theo 3 miền (*Hotel, Laptop, Restaurant*) và lập ma trận nhầm lẫn $3 \times 3$ giữa các cực tính.

---

## 3.6. Thiết kế kiến trúc tổng thể hệ thống và ứng dụng demo (`app.py`)

Nhằm chuyển hóa các mô hình nghiên cứu thành một sản phẩm trực quan, dễ kiểm chứng và có giá trị thực tiễn, đồ án xây dựng ứng dụng web bằng **Streamlit** (`app.py`, 445 dòng mã) kết nối chặt chẽ với toàn bộ mã nguồn `src/`, thư mục `checkpoints/` và `results/`.

> **[VỊ TRÍ CHÈN ẢNH — Hình 3.4]** Tệp ảnh: `docs/report_figures/fig3_4_system_architecture.png`

![Hình 3.4: Kiến trúc tổng thể hệ thống ABSA và ứng dụng Web Streamlit](report_figures/fig3_4_system_architecture.png)

*Hình 3.4: Kiến trúc 4 tầng của hệ thống ABSA đa miền – đa ngôn ngữ từ lớp dữ liệu, lớp huấn luyện đến ứng dụng web suy luận thời gian thực.*

Các điểm nổi bật trong thiết kế phần mềm của `app.py`:
- **Tự động phát hiện và phân loại checkpoint (`discover_models`)**: Ứng dụng tự động quét thư mục `checkpoints/`, phân biệt checkpoint của XLM-R 2-Head (chứa `xlmr_absa.pt`) với checkpoint Seq2Seq (chứa `model.safetensors` / `pytorch_model.bin`) và sắp xếp theo thứ tự ưu tiên từ mô hình tốt nhất trở xuống.
- **Tối ưu tài nguyên bộ nhớ (`@st.cache_resource`)**: Mỗi mô hình chỉ được nạp một lần vào GPU/CPU và lưu trong bộ nhớ đệm của phiên chạy, giúp các lượt suy luận tiếp theo phản hồi gần như tức thời.
- **Tô màu khía cạnh an toàn (`highlight_aspects_html`)**: Sử dụng biểu thức chính quy không phân biệt hoa/thường sắp theo độ dài cụm từ giảm dần kết hợp `html.escape` để tô nổi trực tiếp từng khía cạnh trên câu gốc theo 3 màu trực quan (Xanh lá = *Positive*, Đỏ = *Negative*, Vàng cam = *Neutral*), hoạt động mượt trên cả tiếng Anh, tiếng Việt có dấu và tiếng Trung.
- **Cấu trúc 4 phân hệ (Tabs) rõ ràng**:
  1. *Tab 1 — Trực quan hóa dự đoán (EN / VI / ZH)*: Nhập câu tự do hoặc chọn 10 câu mẫu 3 ngôn ngữ; hỗ trợ chế độ **so sánh song song XLM-R 2-Head vs mT5-Multi** ngay trên cùng câu nhập.
  2. *Tab 2 — Khám phá dữ liệu đa miền*: Xem thống kê, biểu đồ tròn phân bố cảm xúc Plotly và mẫu câu thực tế của mọi tập dữ liệu.
  3. *Tab 3 — Chi tiết từng mô hình*: Đọc trực tiếp các tệp `results/*.json` và `*_predictions.tsv`, hiển thị hiệu năng theo lớp, theo miền, ma trận nhầm lẫn và bộ lọc tương tác để soi các mẫu dự đoán sai hoặc các mẫu chứa `neutral`.
  4. *Tab 4 — Bảng so sánh đa mô hình & đa ngôn ngữ*: Tự động tổng hợp toàn bộ 16 tệp `results/*_test.json` thành bảng xếp hạng và biểu đồ cột nhóm tương tác.

---

# CHƯƠNG 4: THỰC NGHIỆM, ĐÁNH GIÁ VÀ TRIỂN KHAI

## 4.1. Thiết lập thực nghiệm và tổng hợp siêu tham số

Toàn bộ 16 cấu hình thực nghiệm trong đồ án đều được đánh giá trên các tập kiểm thử sạch, không chồng lấn (`data/multi_domain/test.txt` gồm 1.660 câu EN; `data/multi_domain_vi/test.txt` gồm 1.656 câu VI; `data/multi_domain_zh/test.txt` gồm 1.656 câu ZH) bằng cùng một mô-đun `src/metrics.py` và cùng `seed = 42`. Quy trình tối ưu sử dụng **AdamW** (`weight_decay = 0,01`, không áp dụng weight decay cho bias và LayerNorm), lịch tốc độ học tuyến tính với **10% bước khởi động (Linear Warmup)** và cắt chuẩn đạo hàm (**Gradient Clipping = 1,0**).

Bảng 4.1 tổng hợp cấu hình siêu tham số thực tế của các đợt huấn luyện chính (trích từ `checkpoints/*/run_config.json` và `notebooks/train_final_cloud.ipynb`).

| Đợt huấn luyện (Run) | Mô hình nền | Tập huấn luyện | Epochs | Batch × Accum (Eff.) | Learning Rate | Xử lý mất cân bằng | Chọn Checkpoint | Môi trường |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| `legacy_baseline` | `google/mt5-small` | EN (3.783 câu) | 3 | 4 × 4 (16) | `3e-4` | Không (CE chuẩn) | `dev_f1` | Local GPU |
| `baseline_e8_s42` | `google/mt5-small` | EN (3.783 câu) | 8 | 4 × 4 (16) | `3e-4` | Không (CE chuẩn) | `dev_f1` | Local GPU (98,3p) |
| `weighted_loss_s42` | `google/mt5-small` | EN (3.783 câu) | 3 | 4 × 4 (16) | `3e-4` | WL `power = 0,5` | `dev_macro_f1` | Local GPU (32,9p) |
| `wl_p03_e8_s42` | `google/mt5-small` | EN (3.783 câu) | 8 | 4 × 4 (16) | `3e-4` | WL `power = 0,3` | `dev_macro_f1` | Local GPU (91,5p) |
| `flan_t5_small_wl_e8` | `google/flan-t5-small` | EN (3.783 câu) | 8 | 8 × 2 (16) | `3e-4` | WL `power = 0,3` | `dev_macro_f1` | Cloud GPU |
| `bart_base_wl_e8` | `facebook/bart-base` | EN (3.783 câu) | 8 | 8 × 2 (16) | `5e-5` | WL `power = 0,3` | `dev_macro_f1` | Cloud GPU |
| `mt5_vi_wl_e8_s42` | `google/mt5-small` | VI (3.778 câu) | 8 | 8 × 2 (16) | `3e-4` | WL `power = 0,3` | `dev_macro_f1` | Cloud P100 |
| `mt5_multi_wl_e6_s42` | `google/mt5-small` | EN+VI+ZH (11.339) | 6 | 8 × 2 (16) | `3e-4` | WL `power = 0,3` | `dev_macro_f1` | Cloud P100 |
| **`xlmr_multi_e8_s42`** | **`xlm-roberta-base`** | **EN+VI+ZH (11.339)** | **8** | **16 × 1 (16)** | **`3e-5`** | **WL `p=0,3`, `fp16`** | **`dev_macro_f1`** | **Cloud P100** |

*Bảng 4.1: Tổng hợp siêu tham số của các đợt huấn luyện chính trong đồ án. Các đợt trên Cloud áp dụng `early_stopping_patience = 3`.*

Để trả lời có hệ thống các câu hỏi nghiên cứu và kỹ thuật đặt ra ở Chương 1, chuỗi thực nghiệm được tổ chức theo **4 trục đối chứng rõ ràng**:
- **Trục 1 (Mục 4.2)**: Khảo sát sự hội tụ và hiệu quả của **Weighted Cross-Entropy** trong việc khôi phục lớp thiểu số `neutral`.
- **Trục 2 (Mục 4.3)**: Đối sánh hiệu năng của **4 kiến trúc mô hình** (`mT5-small`, `Flan-T5-small`, `BART-base`, `XLM-R 2-Head`) trên tập Test Tiếng Anh đa miền.
- **Trục 3 (Mục 4.4.1)**: Đối đầu **công bằng trên cùng dữ liệu đa ngôn ngữ** giữa kiến trúc đề xuất **XLM-R 2-Head** và **mT5-small** trên cả 3 ngôn ngữ EN / VI / ZH.
- **Trục 4 (Mục 4.4.2 – 4.4.3)**: Đánh giá khả năng **chuyển giao xuyên ngôn ngữ** (Zero-shot, Monolingual, Multilingual) trên tiếng Việt và tiếng Trung, kết hợp phân rã **Explicit vs NULL** và theo **3 miền**.

---

## 4.2. Thực nghiệm Trục 1: Hội tụ và hiệu quả xử lý mất cân bằng lớp (Weighted Loss)

### 4.2.1. Phân tích tiến trình hội tụ qua 8 epoch trên tập Dev
Bảng 4.2 và Hình 4.1 trình bày diễn biến huấn luyện thực tế theo từng epoch (trích trực tiếp từ `checkpoints/baseline_e8_s42/history.json` và `checkpoints/wl_p03_e8_s42/history.json`) trên cùng mô hình `mT5-small` và tập Dev 950 câu tiếng Anh.

| Epoch | Baseline CE: Val Loss | Baseline CE: Dev Micro / Macro / Neu F1 (%) | WL (`p=0,3`): Val Loss | WL (`p=0,3`): Dev Micro / Macro / Neu F1 (%) |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 0,6576 | 43,35 / 24,87 / 0,00 | 0,6885 | 40,19 / 19,27 / 0,00 |
| 2 | 0,4865 | 56,68 / 38,21 / 0,00 | 0,4821 | 57,12 / 41,72 / **10,39** |
| 3 | 0,4559 | 58,00 / 39,07 / 0,00 | 0,4584 | 56,78 / 42,70 / **12,05** |
| 4 | 0,4161 | 60,25 / 40,42 / 0,00 | 0,4056 | 60,51 / 47,18 / **20,69** |
| 5 | 0,4073 | 62,49 / 42,26 / 3,08 | 0,4203 | 62,19 / 51,83 / **32,26** |
| 6 | 0,3781 | 63,81 / 43,63 / 3,17 | 0,3810 | 62,94 / 49,24 / 21,95 |
| 7 | 0,3742 | 64,12 / 46,49 / 11,76 | 0,3801 | 63,69 / 54,12 / **35,40** |
| **8** | **0,3817** | **64,24 / 47,52 / 13,89** | **0,3898** | **64,41 / 54,56 / 36,04** |

*Bảng 4.2: Diễn biến hội tụ qua 8 epoch trên tập Dev (950 câu EN) giữa Baseline CE và Weighted Loss `p=0,3`.*

> **[VỊ TRÍ CHÈN ẢNH — Hình 4.1]** Tệp ảnh: `docs/report_figures/fig4_1_training_convergence_8ep.png`

![Hình 4.1: Đường cong hội tụ Val Loss, Dev Micro-F1, Macro-F1 và Neutral F1 qua 8 epoch](report_figures/fig4_1_training_convergence_8ep.png)

*Hình 4.1: Quá trình hội tụ thực tế qua 8 epoch trên tập Dev (950 câu EN) của `mT5-small`: Val Loss và Dev Micro-F1 (trái); sự bứt phá của Dev Macro-F1 và Neutral F1 nhờ Weighted Loss `p=0,3` (phải).*

Quan sát Hình 4.1 và Bảng 4.2 cho thấy hai quy luật rất rõ ràng:
1. **3 epoch là chưa đủ để `mT5-small` hội tụ**: Ở cả hai cấu hình, `Val Loss` tiếp tục giảm sâu từ epoch 3 (`~0,46`) xuống epoch 7 (`~0,38`) và `Dev Micro-F1` tăng thêm hơn **+6 điểm** từ epoch 3 lên epoch 8. Đặc biệt với Baseline CE chuẩn, suốt **4 epoch đầu tiên**, mô hình không dự đoán đúng nổi một trường hợp `neutral` nào (`0,00%`).
2. **Weighted Loss `p=0,3` đánh thức lớp `neutral` ngay từ epoch 2**: Với trọng số điều tiết ($w_{\text{pos}}=1,00$, $w_{\text{neg}}=1,33$, $w_{\text{neu}}=2,26$), `Dev Neutral F1` đã nhảy vọt lên `10,39%` ở epoch 2 và đạt tới `36,04%` ở epoch 8 (cao gấp **2,6 lần** Baseline CE ở cùng epoch 8), trong khi đường cong `Val Loss` và `Dev Micro-F1` bám sát nhau hoàn toàn.

### 4.2.2. Kết quả đối chứng trên tập Test Tiếng Anh (1.660 câu)
Bảng 4.3 và Hình 4.2 trình bày kết quả đánh giá 4 cấu hình trên tập Test Tiếng Anh (1.660 câu, 2.185 cặp chuẩn).

| Cấu hình (`mT5-small`, EN) | Micro-F1 (%) | Macro-F1 (%) | Pos F1 (%) | Neg F1 (%) | Neutral F1 (%) | Aspect F1 (%) | Pol. Acc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Baseline CE (3 epoch) | 60,93 | 39,09 | 65,91 | 51,36 | **0,00** | 70,77 | 84,96 |
| 2. Weighted Loss `p=0,5` (3 epoch) | 55,41 | 40,02 | 61,97 | 41,27 | 16,83 | 67,89 | 80,54 |
| 3. Baseline CE (8 epoch) | 64,55 | 46,43 | 68,48 | 57,96 | 12,84 | 73,07 | 87,55 |
| **4. Weighted Loss `p=0,3` (8 epoch)** | **64,61** | **52,23** | **68,84** | **57,35** | **30,51** | **73,05** | **87,72** |

*Bảng 4.3: Kết quả thực nghiệm Trục 1 — Hiệu quả của Weighted Loss và thời gian huấn luyện trên `mT5-small` (Test EN).*

> **[VỊ TRÍ CHÈN ẢNH — Hình 4.2]** Tệp ảnh: `docs/report_figures/fig4_2_imbalance_weighted_loss.png`

![Hình 4.2: Hiệu quả của Weighted Loss và số epoch trên mT5-small (Test EN)](report_figures/fig4_2_imbalance_weighted_loss.png)

*Hình 4.2: Đối sánh Micro-F1, Macro-F1 và Neutral F1 giữa 4 cấu hình của `mT5-small` trên tập Test Tiếng Anh (1.660 câu).*

**Phân tích rút ra từ Trục 1**:
- Khi dùng trọng số quá mạnh (`power = 0,5`, đẩy trọng số `neutral` lên `3,89` lần) và dừng sớm ở 3 epoch, mô hình bị quá phạt khiến `Micro-F1` tụt mạnh xuống `55,41%` (-5,52% so với Baseline 3ep) và `Neg F1` giảm sâu (`41,27%`).
- Khi giảm nhẹ hệ số về **`power = 0,3`** (trọng số `neutral = 2,26`) và huấn luyện đủ **8 epoch**, hiệu quả đạt mức tối ưu: so với Baseline CE 8 epoch, `Micro-F1` giữ nguyên ở mức cao nhất (**64,61%** vs 64,55%), nhưng **`Neutral F1` tăng gần 2,4 lần** (từ **12,84%** lên **30,51%**) và **`Macro-F1` tăng mạnh +5,80 điểm** (từ **46,43%** lên **52,23%**, vượt hoàn toàn khoảng dao động ngẫu nhiên). Chính vì vậy, siêu tham số **`power = 0,3`** được giữ cố định cho toàn bộ các mô hình ở các trục tiếp theo.

---

## 4.3. Thực nghiệm Trục 2: So sánh 4 kiến trúc mô hình trên tập Test Tiếng Anh

Sau khi giải quyết nút thắt mất cân bằng nhãn nhưng nhận thấy `mT5-small` chỉ chạm trần ~64,61% Micro-F1 trên tiếng Anh, đồ án tiến hành đối sánh rộng hơn trên 4 kiến trúc thuộc cả hai họ Seq2Seq và Encoder-only (Bảng 4.4 và Hình 4.3).

> **Lưu ý về tính công bằng dữ liệu ở bảng đối chứng này**: Trong Bảng 4.4, ba mô hình Seq2Seq (`mT5-small`, `Flan-T5-small`, `BART-base`) được huấn luyện trên tập đơn ngữ tiếng Anh (`3.783` câu), trong khi **`XLM-R 2-Head` được huấn luyện trên tập đa ngôn ngữ (`en+vi+zh`, `11.339` câu)**. Phép so sánh tại đây nhằm đánh giá vị thế của mô hình đa ngôn ngữ đề xuất khi đặt cạnh các mốc đối chứng chuyên biệt tiếng Anh; còn phép **đấu công bằng tuyệt đối trên cùng tập dữ liệu đa ngôn ngữ** giữa `XLM-R 2-Head` và `mT5-small` được trình bày trực tiếp ở **Mục 4.4**.

| Kiến trúc mô hình | Số tham số | Dữ liệu train | Precision (%) | Recall (%) | Micro-F1 (%) | Macro-F1 (%) | Pos / Neg / Neu F1 (%) | Aspect F1 (%) | Pol. Acc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mT5-small` (Seq2Seq) | ~300M | EN (3.783) | 66,54 | 62,79 | 64,61 | 52,23 | 68,84 / 57,35 / 30,51 | 73,05 | 87,72 |
| `Flan-T5-small` (Seq2Seq) | ~77M | EN (3.783) | 69,55 | 67,00 | 68,25 | 56,23 | 72,16 / 61,81 / 34,73 | 75,32 | 89,71 |
| `BART-base` (Seq2Seq) | ~139M | EN (3.783) | 72,70 | **71,53** | 72,11 | **60,59** | 75,77 / **66,47** / **39,53** | 77,99 | **91,89** |
| **`XLM-R 2-Head` (Encoder)** | **~278M** | **EN+VI+ZH (11.339)** | **73,41** | 71,12 | **72,25** | 58,61 | **76,96** / 63,79 / 35,09 | **78,02** | 91,63 |

*Bảng 4.4: Kết quả thực nghiệm Trục 2 — Đối sánh 4 kiến trúc mô hình trên tập Test Tiếng Anh đa miền (1.660 câu, 2.185 cặp chuẩn).*

> **[VỊ TRÍ CHÈN ẢNH — Hình 4.3]** Tệp ảnh: `docs/report_figures/fig4_3_en_4models_benchmark.png`

![Hình 4.3: So sánh 4 kiến trúc mô hình trên tập Test Tiếng Anh đa miền (1.660 câu)](report_figures/fig4_3_en_4models_benchmark.png)

*Hình 4.3: So sánh Micro-F1, Macro-F1, Neutral F1 và Polarity Accuracy (trên các khía cạnh tìm đúng) của 4 kiến trúc trên tập Test Tiếng Anh.*

**Những phát hiện kỹ thuật quan trọng từ Trục 2**:
1. **Nghịch lý kích thước `Flan-T5-small` (77M) vượt `mT5-small` (300M) tới +3,64% Micro-F1**: Dù nhỏ hơn gần 4 lần về tổng tham số, `Flan-T5-small` vượt xa `mT5-small` trên mọi chỉ số (Micro-F1 `68,25%` vs `64,61%`; Macro-F1 `56,23%` vs `52,23%`). Nguyên nhân trực tiếp là phần lớn tham số của `mT5-small` bị tiêu tốn vào bảng embedding 250.112 token cho 101 ngôn ngữ, trong khi `Flan-T5-small` tập trung toàn bộ dung lượng cho tiếng Anh và đã được tinh chỉnh theo chỉ dẫn (instruction-tuned).
2. **`BART-base` là mốc trần rất mạnh trên tiếng Anh đơn ngữ**: Nhờ chiều ẩn lớn ($d=768$) và mục tiêu tiền huấn luyện khử nhiễu (denoising), `BART-base` vượt `Flan-T5-small` thêm **+3,86% Micro-F1** (đạt **72,11%**) và đạt **Macro-F1 cao nhất (60,59%)**, **Neutral F1 cao nhất (39,53%)**.
3. **`XLM-R 2-Head` đa ngôn ngữ đạt hiệu năng ngang ngửa mốc trần `BART-base` trên tiếng Anh**: Dù phải đồng thời phục vụ cả 3 ngôn ngữ EN, VI, ZH trong cùng một bộ trọng số, `XLM-R 2-Head` vẫn đạt **Micro-F1 cao nhất (72,25%)** và **Aspect-only F1 cao nhất (78,02%)**, đồng thời đạt độ chính xác cảm xúc `91,63%` khi đã tìm đúng khía cạnh. Mức chênh lệch giữa `XLM-R 2-Head` và `BART-base` trên tiếng Anh (+0,14% Micro-F1, -1,98% Macro-F1) nằm trong khoảng biến thiên ngẫu nhiên (không có sự vượt trội tuyệt đối về mặt thống kê), cho thấy **kiến trúc Encoder 2-Head đa ngôn ngữ hoàn toàn không bị đánh đổi hiệu năng tiếng Anh so với Seq2Seq chuyên biệt tiếng Anh**, đồng thời mở ra năng lực đa ngôn ngữ vượt trội ở Mục 4.4.

---

## 4.4. Thực nghiệm Trục 3 & 4: Đánh giá Đa ngôn ngữ (EN/VI/ZH) và Chuyển giao xuyên ngôn ngữ

### 4.4.1. Trục 3: Đấu công bằng XLM-R 2-Head vs mT5-small trên cùng tập đa ngôn ngữ (EN / VI / ZH)
Khi cùng huấn luyện trên đúng một tập dữ liệu đa ngôn ngữ `data/multilingual_en_vi_zh` (11.339 câu Train, 2.847 câu Dev) và cùng chấm điểm trên từng ngôn ngữ kiểm thử riêng biệt, sự vượt trội của kiến trúc **XLM-R 2-Head Hard Parameter Sharing (+ NULL Head)** so với **mT5-small Seq2Seq** thể hiện hoàn toàn áp đảo trên cả 3 ngôn ngữ (Bảng 4.5 và Hình 4.4).

| Ngôn ngữ (Test) | Mô hình (Cùng train EN+VI+ZH) | Precision (%) | Recall (%) | Micro-F1 (%) | Macro-F1 (%) | Pos / Neg / Neu F1 (%) | Aspect F1 (%) | Pol. Acc (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EN** (1.660 câu) | `mT5-small` (Seq2Seq) | 66,18 | 65,81 | 65,99 | 50,66 | 70,95 / 57,93 / 23,12 | 74,99 | 87,20 |
| | **`XLM-R 2-Head` (Encoder)** | **73,41** | **71,12** | **72,25** *(+6,26)* | **58,61** *(+7,95)* | **76,96 / 63,79 / 35,09** | **78,02** | **91,63** |
| **VI** (1.656 câu) | `mT5-small` (Seq2Seq) | 61,49 | 60,02 | 60,74 | 44,28 | 66,62 / 49,34 / 16,87 | 70,50 | 85,19 |
| | **`XLM-R 2-Head` (Encoder)** | **70,11** | **63,37** | **66,57** *(+5,83)* | **53,59** *(+9,31)* | **71,53 / 57,23 / 32,00** | **72,86** | **90,25** |
| **ZH** (1.656 câu) | `mT5-small` (Seq2Seq) | 65,88 | 65,25 | 65,56 | 49,03 | 71,22 / 55,77 / 20,11 | 74,51 | 87,35 |
| | **`XLM-R 2-Head` (Encoder)** | **71,02** | **67,63** | **69,28** *(+3,72)* | **54,04** *(+5,01)* | **74,42 / 60,00 / 27,71** | **75,29** | **91,05** |

*Bảng 4.5: Kết quả thực nghiệm Trục 3 — Đối đầu công bằng trên cùng tập đa ngôn ngữ giữa `XLM-R 2-Head` và `mT5-small`.*

> **[VỊ TRÍ CHÈN ẢNH — Hình 4.4]** Tệp ảnh: `docs/report_figures/fig4_4_multilingual_xlmr_vs_mt5.png`

![Hình 4.4: Đối đầu công bằng XLM-R 2-Head vs mT5-small trên 3 ngôn ngữ EN/VI/ZH](report_figures/fig4_4_multilingual_xlmr_vs_mt5.png)

*Hình 4.4: So sánh trực tiếp Micro-F1 (trái) và Macro-F1 (phải) giữa `XLM-R 2-Head` và `mT5-small` khi cùng huấn luyện trên tập đa ngôn ngữ EN+VI+ZH.*

**Lý giải nguyên nhân XLM-R 2-Head thắng áp đảo trên cả 3 ngôn ngữ**:
1. **Biểu diễn ngữ cảnh sâu hơn ($d=768$, 12 tầng)**: Trong khi `mT5-small` bị chia sẻ phần lớn dung lượng cho bảng embedding và chỉ còn thân Transformer mỏng ($d=512$), `xlm-roberta-base` cung cấp không gian biểu diễn hai chiều rất mạnh cho cả EN, VI và ZH.
2. **Độ chính xác trích xuất (Precision) vượt trội (+5,1% đến +8,6%)**: Nhờ cơ chế gán nhãn BIO cắt trực tiếp từ câu gốc, XLM-R loại bỏ hoàn toàn hiện tượng sinh từ không có trong câu và giảm mạnh lỗi sinh thừa khía cạnh (trên tiếng Việt, `Precision` tăng vọt từ `61,49%` lên **`70,11%`**).
3. **Phân loại cảm xúc chính xác trên 90% ở mọi ngôn ngữ**: Khi đã tìm đúng khía cạnh, `Polarity Accuracy` của XLM-R đạt **91,63% (EN)**, **90,25% (VI)** và **91,05% (ZH)**, đặc biệt đẩy **`Neutral F1` trên tiếng Việt tăng gần gấp đôi** từ `16,87%` lên **`32,00%`**.
4. **Hiệu năng tiếng Việt thấp hơn nhẹ so với tiếng Anh và tiếng Trung**: `XLM-R 2-Head` đạt `66,57%` trên VI so với `69,28%` trên ZH và `72,25%` trên EN — phù hợp chặt chẽ với đặc điểm dữ liệu đã phân tích ở Chương 3 (tập VI có tỷ lệ khía cạnh ẩn `NULL` cao nhất `26,79%`, tỷ lệ căn chỉnh span thấp hơn nhẹ `96,30%` và chịu ảnh hưởng từ độ dài cụm từ nhiều âm tiết sau khi dịch từ EN).

### 4.4.2. Trục 4: Khảo sát chuyển giao xuyên ngôn ngữ trên Tiếng Việt và Tiếng Trung
Để đánh giá mức độ cần thiết của dữ liệu đa ngôn ngữ và so sánh năng lực chuyển giao giữa các mô hình, Bảng 4.6 và Hình 4.5 tổng hợp 5 cấp độ cấu hình trên tập Test Tiếng Việt (1.656 câu) cùng đối chứng Zero-shot trên Tiếng Trung.

| Cấu hình thí nghiệm | Kịch bản chuyển giao | Tập Test | Micro-F1 (%) | Macro-F1 (%) | Neutral F1 (%) | Explicit F1 (%) | NULL F1 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bart_base_wl_e8` | Zero-shot (EN → VI) | VI | **1,60** | 0,91 | 0,00 | 0,12 | 5,44 |
| `mt5_wl8` | Zero-shot (EN → VI) | VI | **16,56** | 12,38 | 3,48 | 15,88 | 18,29 |
| `mt5_vi_wl_e8` | Đơn ngữ (VI → VI) | VI | **59,17** | 43,02 | 15,31 | 59,18 | 59,11 |
| `mt5_multi_wl_e6` | Đa ngôn ngữ (EN+VI+ZH) | VI | **60,74** | 44,28 | 16,87 | 61,02 | 59,87 |
| **`xlmr_multi_e8`** | **Đa ngôn ngữ (EN+VI+ZH)** | **VI** | **66,57** | **53,59** | **32,00** | **66,30** | **67,34** |
| *Đối chứng:* `mt5_wl8` | Zero-shot (EN → ZH) | ZH | **39,46** | 25,28 | 2,08 | 41,11 | 33,75 |

*Bảng 4.6: Kết quả thực nghiệm Trục 4 — Chuyển giao xuyên ngôn ngữ từ Zero-shot đến Đa ngôn ngữ trên Tiếng Việt và đối chứng Tiếng Trung.*

> **[VỊ TRÍ CHÈN ẢNH — Hình 4.5]** Tệp ảnh: `docs/report_figures/fig4_5_crosslingual_transfer_vi.png`

![Hình 4.5: Chuyển giao xuyên ngôn ngữ trên tập Test Tiếng Việt (1.656 câu)](report_figures/fig4_5_crosslingual_transfer_vi.png)

*Hình 4.5: So sánh 5 cấp độ chuyển giao xuyên ngôn ngữ trên tập Test Tiếng Việt (1.656 câu).*

Các kết quả ở Bảng 4.6 mang lại ba bài học thực tiễn có giá trị cao:
- **Mô hình đơn ngữ hoàn toàn thất bại ngoài ngôn ngữ gốc**: `BART-base` tuy đạt `72,11%` trên EN nhưng khi đưa câu tiếng Việt vào chỉ đạt **`1,60% Micro-F1`** (`0,12%` ở khía cạnh hiện — gần như không trích xuất được bất kỳ từ tiếng Việt có dấu nào).
- **Zero-shot trên mô hình đa ngôn ngữ có tín hiệu nhưng chưa đủ dùng thực tế**: `mT5-small` học trên EN chuyển sang VI đạt `16,56%` (và chuyển sang ZH đạt `39,46%` — cao hơn VI do ngữ liệu tiếng Trung trong mC4 lớn hơn và cấu trúc danh từ ghép Hán tự ngắn gọn hơn). Mức này khẳng định có chuyển giao ngữ nghĩa xuyên ngôn ngữ, nhưng vẫn còn cách rất xa yêu cầu triển khai.
- **Lợi ích rõ rệt của huấn luyện gộp đa ngôn ngữ (Positive Cross-lingual Transfer)**: Cùng một kiến trúc `mT5-small`, bản đa ngôn ngữ (`60,74%` trên VI, `65,99%` trên EN) cải thiện nhất quán khoảng **+1,4% đến +1,6% Micro-F1** so với bản huấn luyện đơn ngữ tương ứng (`59,17%` trên VI, `64,61%` trên EN). Khi kết hợp huấn luyện gộp đa ngôn ngữ với kiến trúc **XLM-R 2-Head**, hiệu năng tiếng Việt bứt phá lên **`66,57% Micro-F1`** và **`53,59% Macro-F1`**.

### 4.4.3. Phân tích sâu: Khía cạnh Hiện vs Ẩn (`NULL`) và Hiệu năng theo 3 Miền
Hình 4.6 và Bảng 4.7 bóc tách hiệu năng của hệ thống theo hai chiều quan trọng: khả năng xử lý khía cạnh ẩn `NULL` và mức độ ổn định trên 3 miền *Hotel, Laptop, Restaurant*.

> **[VỊ TRÍ CHÈN ẢNH — Hình 4.6]** Tệp ảnh: `docs/report_figures/fig4_6_explicit_null_and_domains.png`

![Hình 4.6: Hiệu năng Khía cạnh Hiện vs Ẩn (NULL) và phân rã theo 3 miền](report_figures/fig4_6_explicit_null_and_domains.png)

*Hình 4.6: So sánh F1 giữa Khía cạnh Hiện (Explicit) và Khía cạnh Ẩn (NULL) của `XLM-R 2-Head` vs `mT5-small` (trái); và Micro-F1 của `XLM-R 2-Head` phân rã theo 3 miền × 3 ngôn ngữ (phải).*

1. **Hiệu quả nổi bật của `NULL Head` trong XLM-R 2-Head**: Dù kiến trúc BIO thuần túy không thể gán nhãn cho khía cạnh ẩn, việc bổ sung đầu phân loại `[CLS]` 4 lớp với $\lambda_{\text{null}} = 0,5$ đã giúp **XLM-R 2-Head đạt `NULL F1` cao hơn hẳn `mT5-small` trên cả 3 ngôn ngữ**: **69,56%** vs 63,29% (EN), **67,34%** vs 59,87% (VI) và **68,18%** vs 61,86% (ZH). Thậm chí trên tiếng Việt, `NULL F1` (`67,34%`) còn cao hơn nhẹ so với `Explicit F1` (`66,30%`).
2. **Độ ổn định cao và đồng đều trên cả 3 miền** (Bảng 4.7):

| Miền | EN: Micro / Macro / Neu F1 (%) | VI: Micro / Macro / Neu F1 (%) | ZH: Micro / Macro / Neu F1 (%) |
| :--- | :---: | :---: | :---: |
| **Hotel** | 70,94 / 52,31 / 31,25 *(584 câu)* | 65,13 / 47,28 / 29,41 *(583 câu)* | 68,55 / 46,42 / 21,62 *(584 câu)* |
| **Laptop** | 71,74 / 59,30 / 31,88 *(532 câu)* | 63,61 / 52,45 / 27,50 *(532 câu)* | 68,56 / 55,09 / 25,71 *(532 câu)* |
| **Restaurant** | **74,06 / 61,22 / 40,00** *(544 câu)* | **70,75 / 58,93 / 39,34** *(541 câu)* | **70,71 / 57,40 / 33,90** *(540 câu)* |

*Bảng 4.7: Hiệu năng phân rã theo 3 miền của mô hình tốt nhất `XLM-R 2-Head` trên cả 3 ngôn ngữ.*

Nhìn vào Bảng 4.7, **Restaurant** là miền đạt kết quả cao nhất và ổn định nhất trên cả 3 ngôn ngữ (Micro-F1 đều vượt mốc **70,7% – 74,1%**, Neutral F1 đạt **33,9% – 40,0%**), do các khía cạnh nhà hàng (`food`, `service`, `menu`, `atmosphere`) có ranh giới ngắn gọn và lặp lại rõ nét. Ngược lại, **Hotel** có `Macro-F1` thấp hơn do độ mất cân bằng lớp `neutral` cực đoan nhất (chỉ có 19 nhãn `neutral` trên toàn bộ tập Test mỗi ngôn ngữ), còn **Laptop** trên tiếng Việt (`63,61%`) chịu thách thức lớn hơn do nhiều cụm danh từ kỹ thuật dài dễ bị lệch ranh giới khi dịch.

---

## 4.5. Phân tích lỗi định lượng và định tính (Error Analysis)

Để hiểu rõ phần hiệu năng còn lại (~28% – 33% chưa đạt) đang rơi vào đâu, đồ án chạy phân loại lỗi tự động trên toàn bộ tệp dự đoán kiểm thử (`results/verified/error_analysis.json`) chia thành 6 nhóm lỗi trực quan: (1) **Bỏ sót khía cạnh hiện (`missed_aspect`)**, (2) **Sinh thừa khía cạnh hiện (`spurious_aspect`)**, (3) **Lệch ranh giới cụm từ (`boundary_error`)**, (4) **Sai cực tính cảm xúc (`wrong_polarity`)**, (5) **Bỏ sót `NULL` (`missed_NULL`)**, và (6) **Sinh thừa `NULL` (`spurious_NULL`)**.

### 4.5.1. Phân tích lỗi định lượng và Ma trận nhầm lẫn cảm xúc
Bảng 4.8 tổng hợp số lượng từng loại lỗi của 6 cấu hình tiêu biểu, và Hình 4.7 trực quan hóa Ma trận nhầm lẫn cảm xúc cùng biểu đồ so sánh lỗi giữa `XLM-R 2-Head` và `mT5-small Multi` trên tập Test Tiếng Việt.

| Mô hình (Tập Test) | Gold / Pred | Đúng tuyệt đối | Bỏ sót khía cạnh | Sinh thừa khía cạnh | Lệch ranh giới | Sai cực tính (gồm Neu) | Bỏ sót `NULL` | Sinh thừa `NULL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mT5-WL8` (EN) | 2.185 / 2.062 | 1.372 | 290 | 329 | 130 | 192 *(46)* | 201 | 63 |
| `BART-WL8` (EN) | 2.185 / 2.150 | 1.563 | 230 | 271 | 119 | 138 *(37)* | 135 | 77 |
| `XLM-R 2-Head` (EN) | 2.185 / 2.117 | 1.554 | 241 | **253** | **105** | 142 *(38)* | 143 | 90 |
| `mT5-Multi` (VI) | 2.176 / 2.124 | 1.306 | 302 | **400** | 136 | 227 *(49)* | 205 | 85 |
| **`XLM-R 2-Head` (VI)** | **2.176 / 1.967** | **1.379** | **345** | **244** | **124** | **149** *(34)* | **179** | **104** |
| `XLM-R 2-Head` (ZH) | 2.181 / 2.077 | 1.475 | 263 | 249 | 148 | 145 *(42)* | 150 | 96 |

*Bảng 4.8: Thống kê định lượng 6 nhóm lỗi của 6 cấu hình tiêu biểu (trích từ `results/verified/error_analysis.json`).*

> **[VỊ TRÍ CHÈN ẢNH — Hình 4.7]** Tệp ảnh: `docs/report_figures/fig4_7_confusion_and_error_types.png`

![Hình 4.7: Ma trận nhầm lẫn cảm xúc và phân bố 6 nhóm lỗi trên tập Test Tiếng Việt](report_figures/fig4_7_confusion_and_error_types.png)

*Hình 4.7: Ma trận nhầm lẫn cảm xúc trên các khía cạnh tìm đúng của `XLM-R 2-Head` trên Test VI (trái) và đối sánh số lượng lỗi theo 6 nhóm giữa `mT5-small Multi` và `XLM-R 2-Head` trên Test VI (phải).*

Từ Bảng 4.8 và Hình 4.7, ta rút ra **ba chẩn đoán cực kỳ hữu ích**:
1. **Nút thắt lớn nhất nằm ở khâu Trích xuất khía cạnh (AE), không phải Phân loại cảm xúc (ASC)**: Trên `XLM-R 2-Head (VI)`, khi đã tìm đúng khía cạnh, mô hình đoán đúng tới **95,2%** nhãn `positive` (1.078/1.132) và **81,7%** nhãn `negative` (273/334). Tổng số lỗi sai cực tính chỉ là 149, trong khi tổng lỗi liên quan đến ranh giới/trích xuất khía cạnh (`bỏ sót` 345 + `sinh thừa` 244 + `lệch ranh giới` 124) lớn hơn gấp nhiều lần.
2. **`XLM-R 2-Head` cắt giảm mạnh lỗi sinh thừa và sai cực tính so với `mT5-small`**: Trên cùng tập Test Tiếng Việt, `XLM-R` giảm tới **39% số lỗi sinh thừa khía cạnh** (từ 400 xuống 244) và giảm **34% số lỗi sai cực tính** (từ 227 xuống 149). Đổi lại, XLM-R có xu hướng dự đoán thận trọng hơn một chút nên số ca bỏ sót khía cạnh (345) cao hơn nhẹ so với mT5 (302).
3. **Lớp `neutral` vẫn có độ mơ hồ ranh giới cao**: Trên ma trận nhầm lẫn Test VI, dù đã khôi phục đáng kể nhờ Weighted Loss, trong 62 khía cạnh `neutral` tìm đúng, XLM-R đoán đúng 28 (45,2%), còn 16 bị nhầm sang `positive` và 18 bị nhầm sang `negative`. Điều này phản ánh bản chất ranh giới mờ giữa “khen nhẹ / chê nhẹ” và “trung tính” trong ngôn ngữ tự nhiên.

### 4.5.2. Phân tích lỗi định tính qua các ví dụ thực tế (EN / VI / ZH)
Bảng 4.9 trích xuất nguyên văn các mẫu dự đoán tiêu biểu từ tệp `results/*_predictions.tsv` của `XLM-R 2-Head` để minh họa cả những ca thành công ấn tượng lẫn 5 dạng lỗi điển hình.

| Phân loại | Ngôn ngữ / Miền | Câu đánh giá thực tế | Nhãn chuẩn (Gold) | Dự đoán (`XLM-R 2-Head`) | Nhận xét nguyên nhân |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Khôi phục Neutral đúng** | VI / Restaurant | *“Tuy nhiên, khẩu phần ăn khá lớn nên bạn đừng gọi quá nhiều.”* | `(khẩu phần ăn, neutral)` | `(khẩu phần ăn, neutral)` | Nắm bắt chính xác sắc thái nhận xét khách quan không khen/chê cực đoan. |
| **Khôi phục Neutral đúng** | ZH / Hotel | *“房间比较简朴，但是里面有你需要的一切。”* | `(房间, neutral)` | `(房间, neutral)` | Căn chỉnh đúng Hán tự không khoảng trắng và nhận diện chuẩn cực tính trung tính. |
| **Lệch ranh giới (Boundary)** | EN / Laptop | *“no backlit keyboard .”* | `(keyboard, negative)` | `(backlit keyboard, negative)` | Dự đoán thực tế còn cụ thể hơn nhãn gốc nhưng bị tiêu chí Exact Match tính sai. |
| **Đa cực tính cùng 1 span** | ZH / Restaurant | *“它不是最便宜的寿司但每次都是值得的。”* | `(寿司, neutral); (寿司, positive)` | `(寿司, positive)` | Giới hạn kiến trúc BIO: mỗi span chỉ lấy `argmax` cho ra 1 cực tính duy nhất. |
| **Sinh thừa `NULL` / khía cạnh** | VI / Restaurant | *“Thật là một món ăn ngon và giòn tan!”* | `(NULL, positive)` | `(tan, positive); (NULL, positive)` | Cụm tính từ *“giòn tan”* bị cắt nhầm từ *“tan”* thành khía cạnh hiện. |
| **Ngữ cảnh ẩn / Mơ hồ nhãn** | VI / Laptop | *“Tôi mới sử dụng sản phẩm này được 3 tháng.”* | `(NULL, negative)` | `(NULL, neutral)` | Câu đơn lẻ mang nghĩa tường thuật trung tính; nhãn gốc tiêu cực phụ thuộc ngữ cảnh đoạn văn gốc. |

*Bảng 4.9: Phân tích định tính các trường hợp thành công và lỗi điển hình trích trực tiếp từ tập dự đoán thực tế.*

---

## 4.6. Triển khai ứng dụng trực quan hóa và suy luận thời gian thực (Streamlit)

Để đưa mô hình nghiên cứu vào sử dụng trực quan, đồ án đã hoàn thiện ứng dụng web bằng **Streamlit** trong tệp `app.py` và kiểm thử vận hành trên cả GPU CUDA lẫn CPU. Người dùng có thể khởi chạy ứng dụng bằng một lệnh duy nhất:

```bash
.\.venv\Scripts\streamlit.exe run app.py
```

### 4.6.1. Các chức năng đã triển khai trong `app.py`
1. **Thanh cấu hình bên trái (Sidebar)**:
   - Tự động hiển thị thiết bị đang chạy (`CUDA GPU` hoặc `CPU`).
   - Tự động quét thư mục `checkpoints/` và cho phép chọn nhanh giữa toàn bộ các mô hình đã huấn luyện (mặc định ưu tiên **🏆 XLM-R 2-Head Multilingual** ở vị trí đầu tiên).
   - Cung cấp tùy chọn cấu hình suy luận cho nhánh Seq2Seq (`num_beams = 1 / 2 / 4` và bật/tắt chuẩn hóa dấu câu tiếng Anh); tự động ẩn các tùy chọn không cần thiết khi chọn nhánh XLM-R 2-Head.
2. **Tab 1 — Trực quan hóa Dự đoán (EN / VI / ZH)**:
   - Cho phép chọn nhanh từ **10 câu đánh giá mẫu** đa ngôn ngữ (4 câu VI, 3 câu EN, 3 câu ZH) bao phủ đủ 3 miền và cả lớp `neutral`, hoặc tự gõ bất kỳ câu đánh giá mới nào.
   - Hỗ trợ chế độ **⚔️ So sánh song song (XLM-R 2-Head vs mT5-Multi)**: chạy đồng thời cả hai kiến trúc trên cùng một câu nhập để quan sát trực tiếp sự khác biệt về độ chính xác và khả năng bắt khía cạnh.
   - Hiển thị kết quả ở 3 dạng đồng bộ: chuỗi UABSA chuẩn hóa, các thẻ màu phân loại theo từng khía cạnh (hiển thị rõ `KHÍA CẠNH ẨN (NULL)` khi có), và **đoạn văn gốc được tô sáng trực tiếp từng từ khía cạnh bằng HTML** (Xanh lá = *Tích cực*, Đỏ = *Tiêu cực*, Vàng cam = *Trung tính*).
3. **Tab 2 — Khám phá Dữ liệu Đa miền**:
   - Cho phép chọn xem bất kỳ tập dữ liệu nào (`multilingual_en_vi_zh`, `multi_domain`, `multi_domain_vi`, `multi_domain_zh` hoặc từng miền đơn lẻ trong `M-ABSA`) theo `train / dev / test`.
   - Hiển thị 4 thẻ chỉ số tổng quan, biểu đồ tròn tương tác Plotly và bảng 10 mẫu câu đầu tiên kèm nhãn gốc.
4. **Tab 3 — Chi tiết Từng Mô hình**:
   - Đọc trực tiếp toàn bộ tệp `results/*.json` và `*_predictions.tsv`, hiển thị bảng hiệu năng theo lớp cảm xúc, theo miền, ma trận nhầm lẫn $3 \times 3$ và **bộ lọc tương tác** (xem tất cả, chỉ mẫu sai, mẫu chứa `neutral` trong Gold, hoặc mẫu `neutral` đoán đúng).
5. **Tab 4 — Bảng So sánh Đa mô hình & Đa ngôn ngữ**:
   - Tự động tổng hợp toàn bộ 16 tệp `results/*_test.json`, sắp xếp giảm dần theo Micro-F1 và vẽ biểu đồ cột nhóm Plotly tương tác.

### 4.6.2. Minh họa giao diện ứng dụng thực tế

> **[VỊ TRÍ CHÈN ẢNH — Hình 4.8 (TỰ CHỤP MÀN HÌNH)]**  
> *Hướng dẫn*: Chạy lệnh `.\.venv\Scripts\streamlit.exe run app.py`, mở trình duyệt tại `http://localhost:8501`. Tại **Tab 1**, chọn một câu tiếng Việt có cả khen và chê (ví dụ: *“Đồ ăn ở đây rất ngon và tươi, nhưng nhân viên phục vụ quá chậm.”*), tick chọn **“So sánh song song 2 kiến trúc đa ngôn ngữ”**, bấm **Phân Tích Quan Điểm** rồi chụp màn hình lưu vào `docs/report_figures/fig4_8_streamlit_demo_ui.png` (hoặc dán trực tiếp vào vị trí này khi xuất báo cáo Word/PDF).

`<!-- Chèn ảnh chụp màn hình giao diện app.py tại đây: ![Hình 4.8: Giao diện ứng dụng Web Streamlit suy luận thời gian thực](report_figures/fig4_8_streamlit_demo_ui.png) -->`

*Hình 4.8: Giao diện ứng dụng Web Streamlit (`app.py`) thực hiện suy luận thời gian thực và so sánh song song giữa XLM-R 2-Head và mT5-small Multilingual trên câu đánh giá tiếng Việt.*

---

# KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 1. Kết luận

Đồ án đã hoàn thành toàn bộ các mục tiêu đặt ra ban đầu, xây dựng trọn vẹn một hệ thống **Phân tích cảm xúc theo khía cạnh (UABSA) đa miền (*Hotel, Laptop, Restaurant*) và đa ngôn ngữ (*Anh, Việt, Trung*)** từ khâu chuẩn hóa dữ liệu, thiết kế mô hình, thực nghiệm đối chứng đến triển khai ứng dụng web trực quan. Những đóng góp chính của đồ án gồm:

1. **Xây dựng bộ dữ liệu đa miền – đa ngôn ngữ sạch và nhất quán**: Hợp nhất 19.158 câu (27.587 triplets → 23.526 cặp UABSA) từ M-ABSA với tỷ lệ cân bằng 1:1:1 giữa 3 miền và 3 ngôn ngữ, lọc sạch 21 dòng lỗi cú pháp và nhãn `conflict`, đồng thời kiểm toán minh bạch các đặc thù mất cân bằng lớp (`neutral` ~4,2%) và khía cạnh ẩn (`NULL` ~23,5%–26,8%).
2. **Giải quyết hiệu quả bài toán mất cân bằng nhãn**: Chứng minh qua thực nghiệm rằng **Weighted Cross-Entropy với hệ số làm mượt `power = 0,3`** là điểm cân bằng tối ưu, giúp khôi phục `Neutral F1` trên `mT5-small` từ **0,00%** (baseline 3ep) và **12,84%** (baseline 8ep) lên **30,51%** (+5,80% Macro-F1) mà không làm suy giảm Micro-F1 (**64,61%**).
3. **Thiết kế thành công kiến trúc XLM-RoBERTa 2-Head Hard Parameter Sharing (+ NULL Head)**: Kết hợp bộ mã hóa đa ngôn ngữ dùng chung với BIO Head, Sentiment Head, NULL Head trên `[CLS]` và thuật toán căn chỉnh ký tự–token đạt **96,30% – 97,96%** trên cả EN, VI và tiếng Trung không khoảng trắng. Khi đấu công bằng cùng dữ liệu với `mT5-small`, kiến trúc đề xuất **thắng áp đảo trên cả 3 ngôn ngữ**: **72,25%** (+6,26%) trên EN, **66,57%** (+5,83%) trên VI và **69,28%** (+3,72%) trên ZH về Micro-F1; đồng thời đạt hiệu năng ngang ngửa mốc trần đơn ngữ `BART-base` (72,11%) trên tiếng Anh.
4. **Phân tích lỗi bài bản và triển khai ứng dụng thực tế**: Chỉ ra rõ nút thắt chính nằm ở khâu trích xuất khía cạnh (AE) và ranh giới cụm từ, đồng thời đóng gói hoàn chỉnh ứng dụng web **Streamlit** (`app.py`) 4 tab hỗ trợ suy luận thời gian thực, so sánh song song và trực quan hóa dữ liệu/lỗi.

## 2. Những hạn chế còn tồn tại

Nhìn nhận một cách thẳng thắn và khách quan, hệ thống hiện vẫn còn bốn giới hạn chính:
- **Giới hạn thiết kế của `NULL Head` và BIO Head**: Trong kiến trúc XLM-R hiện tại, `NULL Head` phân loại 4 lớp ở cấp câu nên chỉ dự đoán tối đa **1 cực tính `NULL` mỗi câu**; tương tự, mỗi span khía cạnh hiện chỉ gán được **1 cực tính duy nhất** (không biểu diễn được trường hợp hiếm cùng một khía cạnh vừa `neutral` vừa `positive` trong cùng một câu).
- **Hiệu năng lớp `neutral` vẫn còn dư địa cải thiện**: Dù đã cải thiện rất mạnh so với baseline, `Neutral F1` của mô hình tốt nhất vẫn ở mức **27,7% – 39,5%** do số lượng mẫu huấn luyện rất ít và ranh giới ngữ nghĩa mờ.
- **Đặc thù dữ liệu dịch máy ở tiếng Việt và tiếng Trung**: Tập VI và ZH trong M-ABSA được dịch từ tiếng Anh nên chưa phản ánh đầy đủ tiếng lóng, từ viết tắt, lỗi chính tả và cách diễn đạt tự nhiên của người dùng Việt Nam trên các sàn thương mại điện tử thực tế (như Shopee, Tiki).
- **Phạm vi thực nghiệm phần cứng**: Do giới hạn GPU, các đợt chạy thực hiện trên 1 hạt giống cố định (`seed = 42`) và chưa lưu đầy đủ log hội tụ từng epoch cho các đợt huấn luyện trên Cloud GPU.

## 3. Hướng phát triển tiếp theo

Từ các phân tích trên, đề tài có thể mở rộng theo bốn hướng thiết thực:
1. **Nâng cấp `NULL Head` sang phân loại đa nhãn (Multi-label Binary Classification)**: Thay vì 1 tầng Softmax 4 lớp, sử dụng 3 đầu Sigmoid độc lập cho `(NULL, positive)`, `(NULL, negative)` và `(NULL, neutral)` để xử lý câu chứa nhiều đánh giá ẩn trái chiều.
2. **Bổ sung tầng CRF (Conditional Random Fields) trên BIO Head**: Giúp ràng buộc hợp lệ chuỗi nhãn `B-ASP` / `I-ASP` và giảm thiểu lỗi lệch ranh giới cụm từ (`boundary_error`), đặc biệt trên cụm danh từ nhiều âm tiết của tiếng Việt.
3. **Thu thập và tinh chỉnh trên dữ liệu tiếng Việt bản địa**: Kết hợp dữ liệu M-ABSA với các bộ dữ liệu ABSA tiếng Việt thực tế (như VLSP-ABSA hoặc UIT-ViSFD) để nâng cao độ phủ với ngôn ngữ mạng và từ viết tắt tiếng Việt.
4. **Thử nghiệm các mô hình ngôn ngữ lớn (LLM) kết hợp LoRA / QLoRA**: So sánh chi phí – hiệu năng giữa `XLM-R 2-Head` gọn nhẹ (278M) với các mô hình mã nguồn mở lớn hơn (như Qwen2.5-7B hoặc Llama-3-8B tinh chỉnh bằng QLoRA) cho bài toán ABSA đa ngôn ngữ và trích xuất bộ bốn ACOS.

---

# TÀI LIỆU THAM KHẢO

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems (NeurIPS 2017), 30.
2. Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzmán, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020). *Unsupervised Cross-lingual Representation Learning at Scale* (XLM-RoBERTa). Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL 2020), pp. 8440–8451.
3. Xue, L., Constant, N., Roberts, A., Kale, M., Al-Rfou, R., Siddhant, A., Barua, A., & Raffel, C. (2021). *mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer*. Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics (NAACL-HLT 2021), pp. 483–498.
4. Lewis, M., Liu, Y., Goyal, N., Ghazvininejad, M., Mohamed, A., Levy, O., Stoyanov, V., & Zettlemoyer, L. (2020). *BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension*. Proceedings of ACL 2020, pp. 7871–7880.
5. Chung, H. W., Hou, L., Longpre, S., Zoph, B., Tay, Y., Fedus, W., ... & Wei, J. (2022). *Scaling Instruction-Finetuned Language Models* (Flan-T5). Journal of Machine Learning Research (JMLR), 25(70), 1–53.
6. Pontiki, M., Galanis, D., Pavlopoulos, J., Papageorgiou, H., Androutsopoulos, I., & Manandhar, S. (2014). *SemEval-2014 Task 4: Aspect Based Sentiment Analysis*. Proceedings of the 8th International Workshop on Semantic Evaluation (SemEval 2014), pp. 27–35.
7. Pontiki, M., Galanis, D., Papageorgiou, H., Androutsopoulos, I., Manandhar, S., AL-Smadi, M., ... & Eryiğit, G. (2016). *SemEval-2016 Task 5: Aspect Based Sentiment Analysis*. Proceedings of SemEval 2016, pp. 19–30.
8. Zhang, W., Li, X., Deng, Y., Bing, L., & Lam, W. (2021). *Towards Generative Aspect-Based Sentiment Analysis*. Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics (ACL-IJCNLP 2021), pp. 504–510.
9. Wu, C., Xiong, Q., Yi, H., Yu, Y., Zhu, Q., Gao, M., & Chen, J. (2025). *M-ABSA: A Multilingual Dataset for Aspect-Based Sentiment Analysis*. (Nguồn bộ dữ liệu đa miền – đa ngôn ngữ sử dụng trong đồ án, thư mục `M-ABSA/`).
10. Caruana, R. (1997). *Multitask Learning*. Machine Learning, 28(1), 41–75.
11. Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., ... & Chintala, S. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library*. Advances in Neural Information Processing Systems (NeurIPS 2019), 32.
12. Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., ... & Rush, A. M. (2020). *Transformers: State-of-the-Art Natural Language Processing*. Proceedings of EMNLP 2020: System Demonstrations, pp. 38–45.
