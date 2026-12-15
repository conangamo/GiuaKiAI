# BÁO CÁO CHUYÊN NGÀNH

## PHÂN TÍCH QUAN ĐIỂM THEO KHÍA CẠNH ĐA TÁC VỤ, ĐA MIỀN VÀ ĐA NGÔN NGỮ (ASPECT-BASED SENTIMENT ANALYSIS)

> **[CHÈN THÔNG TIN TRANG BÌA]** Tên trường · Khoa · Tên học phần · Họ tên và MSSV thành viên · Giảng viên hướng dẫn · Tháng/năm.

---

## Hướng dẫn chèn ảnh (xóa phần này trước khi nộp)

- **Ảnh có sẵn** (đã sinh tự động từ số liệu đã kiểm toán) nằm trong thư mục [`docs/report_figures/`](report_figures/). Trong báo cáo, các ảnh này đã được nhúng bằng đường dẫn tương đối `report_figures/...`. Nếu chuyển sang Word, chỉ cần kéo thả đúng file đó vào đúng chỗ.
- **Ảnh bạn tự chụp** được đánh dấu bằng khối `> 📷 [BẠN CHÈN ẢNH]`. Có 4 ảnh: giao diện Web UI (Tab 1 nhập câu tiếng Anh, tiếng Việt, tiếng Trung và Tab 3 xem chi tiết mô hình), cùng ảnh minh họa ví dụ ABSA (nếu muốn).
- Mọi **số liệu** trong báo cáo đã được tính lại từ `results/*_predictions.tsv` và `data/` bằng [`scripts/audit_report_data.py`](../scripts/audit_report_data.py) (kết quả lưu ở `results/verified/`). Hình được sinh lại bằng [`docs/report_figures/make_figures.py`](report_figures/make_figures.py). Không dùng số liệu từ các file slide/README cũ.

---

## LỜI CẢM ƠN

> **[VIẾT LỜI CẢM ƠN]** Cảm ơn giảng viên hướng dẫn, các thành viên trong nhóm và nguồn dữ liệu M-ABSA.

## TÓM TẮT

Phân tích quan điểm theo khía cạnh (ABSA) không chỉ cho biết một bài đánh giá "tốt" hay "xấu", mà còn chỉ ra khách hàng khen hay chê **điều gì** (ví dụ: "đồ ăn ngon nhưng phục vụ chậm"). Trong đồ án này, nhóm giải quyết bài toán trích xuất đồng thời *khía cạnh* và *cảm xúc* trên ba miền (Hotel, Laptop, Restaurant) và ba ngôn ngữ (Anh, Việt, Trung) từ bộ dữ liệu M-ABSA, với tổng cộng 19.158 câu.

Nhóm xây dựng và so sánh hai hướng tiếp cận: (1) **sinh văn bản** với mT5-small, Flan-T5-small, BART-base; (2) **gán nhãn** với một bộ mã hóa XLM-RoBERTa dùng chung và **hai đầu ra** (một đầu trích xuất khía cạnh theo lược đồ BIO, một đầu phân loại cảm xúc), cộng thêm một đầu phụ cho khía cạnh ẩn (`NULL`). Để xử lý mất cân bằng nhãn (lớp Neutral chỉ chiếm khoảng 4,6%), nhóm dùng hàm mất mát có trọng số theo lớp.

Kết quả trên tập test (đánh giá khớp tuyệt đối cặp khía cạnh–cảm xúc): XLM-R 2-Head đạt micro-F1 **72,25 / 66,57 / 69,28** trên tiếng Anh / Việt / Trung, cao hơn có ý nghĩa thống kê so với mT5-small huấn luyện cùng dữ liệu (kém 3,7–6,3 điểm). Trên tiếng Anh, BART-base (72,11) và XLM-R **không khác biệt có ý nghĩa**. Hàm mất mát có trọng số giúp F1 lớp Neutral của mT5-small tăng từ 12,84 lên 30,51 mà không làm giảm micro-F1. Phân tích lỗi cho thấy nút thắt chính là bước **trích xuất khía cạnh**, không phải phân loại cảm xúc (độ chính xác cảm xúc trên khía cạnh đã tìm đúng đạt trên 90%).

**Từ khóa:** ABSA, học đa tác vụ, đa miền, đa ngôn ngữ, XLM-RoBERTa, mT5, mất cân bằng nhãn.

---

## MỤC LỤC

- Chương 1. Tổng quan bài toán
- Chương 2. Cơ sở lý thuyết và công nghệ sử dụng
- Chương 3. Phân tích dữ liệu và thiết kế mô hình / hệ thống
- Chương 4. Thực nghiệm, đánh giá và triển khai
- Kết luận và hướng phát triển
- Tài liệu tham khảo
- Phụ lục

> *Khi chuyển sang Word, dùng chức năng tạo mục lục tự động từ các tiêu đề.*

**Danh mục từ viết tắt**

| Viết tắt | Ý nghĩa |
| :--- | :--- |
| ABSA | Aspect-Based Sentiment Analysis, phân tích quan điểm theo khía cạnh |
| UABSA | Unified ABSA, trích xuất khía cạnh và cảm xúc trong một bước |
| AE / ASC | Aspect Extraction (trích xuất khía cạnh) / Aspect Sentiment Classification (phân loại cảm xúc) |
| BIO | Lược đồ gán nhãn B (bắt đầu), I (bên trong), O (ngoài khía cạnh) |
| MTL | Multi-Task Learning, học đa tác vụ |
| CE | Cross-Entropy |
| CI | Confidence Interval, khoảng tin cậy |

---

# CHƯƠNG 1. TỔNG QUAN BÀI TOÁN

## 1.1. Đặt vấn đề

Các nền tảng đặt phòng, thương mại điện tử hay bản đồ ẩm thực mỗi ngày nhận hàng triệu bình luận. Nếu chỉ phân loại cả bình luận là "tích cực" hoặc "tiêu cực" thì sẽ mất thông tin quan trọng. Ví dụ:

> *"Đồ ăn ở đây rất ngon và tươi, nhưng nhân viên phục vụ quá chậm."*

Câu này vừa khen **đồ ăn** vừa chê **nhân viên phục vụ**. Phân loại cảm xúc cấp câu không thể diễn tả được điều đó. Bài toán **phân tích quan điểm theo khía cạnh (ABSA)** giải quyết vấn đề này bằng cách tìm ra từng khía cạnh được nhắc đến và cảm xúc đi kèm với nó, nhờ đó doanh nghiệp biết cần cải thiện điều gì.

> 📷 **[BẠN CHÈN ẢNH – tùy chọn]** *Hình 1.1. Ví dụ minh họa ABSA: một câu đánh giá với hai khía cạnh có cảm xúc trái ngược.*  
> Gợi ý: tự vẽ một sơ đồ đơn giản gồm câu mẫu ở trên, hai mũi tên đến "đồ ăn → tích cực" và "nhân viên phục vụ → tiêu cực". Có thể bỏ nếu không cần.

## 1.2. Phát biểu bài toán

Đồ án giải bài toán **UABSA** ( ): với mỗi câu đầu vào, mô hình phải đưa ra **tập các cặp** `(khía cạnh, cảm xúc)`.

- **Khía cạnh** là một cụm từ xuất hiện trong câu (ví dụ "nhân viên phục vụ"), hoặc `NULL` khi người viết có đánh giá nhưng không nêu rõ đối tượng (ví dụ "Tôi mới dùng sản phẩm này được 3 tháng" không có cụm từ chỉ khía cạnh cụ thể).
- **Cảm xúc** thuộc một trong ba nhãn: `positive`, `negative`, `neutral`.

| Đầu vào | Đầu ra mong muốn |
| :--- | :--- |
| `Service was slow, but the people were friendly.` | `(Service, negative); (people, positive)` |
| `Phòng ở mức cơ bản, đủ dùng.` | `(Phòng, neutral)` |

Mô hình phải làm **hai việc cùng lúc**: trích xuất khía cạnh (AE) và phân loại cảm xúc cho chính khía cạnh đó (ASC). Đây là yêu cầu *đa tác vụ* của đề bài.

**Quy ước đánh giá của đồ án.** Bộ dữ liệu gốc M-ABSA có gắn thêm *loại khía cạnh* (category) cho từng khía cạnh. Đồ án **bỏ qua category**, chỉ xét cặp (khía cạnh, cảm xúc). Mỗi câu được coi là một *tập* cặp, các cặp trùng nhau trong cùng câu được gộp lại (nên tập test tiếng Anh có 2.531 bộ ba gốc nhưng chỉ còn **2.185 cặp** để chấm điểm). Một dự đoán chỉ được tính đúng khi **cả cụm khía cạnh lẫn nhãn cảm xúc đều khớp hoàn toàn** (không phân biệt hoa thường). Đây là cách chấm nghiêm ngặt, nên điểm số tuyệt đối thấp hơn so với các cách chấm nới lỏng.

## 1.3. Các thách thức chính

1. **Đa tác vụ:** phải giải AE và ASC trong cùng một mô hình, tránh để lỗi của bước trước lan sang bước sau.
2. **Đa miền:** từ vựng ở khách sạn, laptop và nhà hàng rất khác nhau ("lễ tân" so với "bàn phím" so với "món khai vị").
3. **Mất cân bằng nhãn:** nhãn `neutral` chỉ chiếm khoảng 4,6% số cặp trong tập huấn luyện. Mô hình huấn luyện theo cách thông thường rất dễ "bỏ quên" lớp này.
4. **Khía cạnh ẩn (`NULL`):** chiếm khoảng 23–27% số cặp trong tập test, không có vị trí trong câu để gán nhãn.
5. **Đa ngôn ngữ:** tiếng Việt có dấu và từ ghép, tiếng Trung không có khoảng trắng giữa các từ, nên không thể tách khía cạnh bằng cách tách theo dấu cách.

## 1.4. Mục tiêu và câu hỏi nghiên cứu

Mục tiêu: xây dựng hệ thống ABSA đa tác vụ, đa miền, đa ngôn ngữ và đánh giá một cách trung thực. Nhóm đặt ra bốn câu hỏi:

| Mã | Câu hỏi |
| :--- | :--- |
| **RQ1** | Hàm mất mát có trọng số có cải thiện việc nhận diện lớp Neutral không, và có đánh đổi gì? |
| **RQ2** | Hướng sinh văn bản (mT5, Flan-T5, BART) và hướng gán nhãn (XLM-R 2-Head) khác nhau thế nào trên tiếng Anh? |
| **RQ3** | Với dữ liệu ba ngôn ngữ, mô hình nào tốt hơn, và huấn luyện chung có tốt hơn huấn luyện riêng không? |
| **RQ4** | Mô hình sai ở đâu nhiều nhất? |

## 1.5. Phạm vi và đóng góp

- **Phạm vi:** 3 miền × 3 ngôn ngữ, 4 mô hình, một hạt giống ngẫu nhiên (seed = 42), huấn luyện trên GPU phổ thông (GTX 1650 4GB) và GPU đám mây (Kaggle).
- **Đóng góp:** (i) bộ dữ liệu đa miền, đa ngôn ngữ đã làm sạch và được phân tích kỹ; (ii) kiến trúc XLM-R 2-Head kèm đầu phụ `NULL`; (iii) so sánh hai hướng tiếp cận bằng **cùng một thước đo**, có khoảng tin cậy; (iv) giao diện Web minh họa; (v) ghi nhận đầy đủ các hạn chế của dữ liệu và thực nghiệm (mục 4.9).

## 1.6. Bố cục báo cáo

Chương 2 trình bày lý thuyết và công nghệ. Chương 3 phân tích dữ liệu và thiết kế mô hình. Chương 4 là thực nghiệm, đánh giá và triển khai. Cuối cùng là kết luận.

---

# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ CÔNG NGHỆ SỬ DỤNG

## 2.1. Học chuyển giao và tinh chỉnh (Transfer learning, Fine-tuning)

Thay vì huấn luyện mô hình từ đầu, ta bắt đầu từ một mô hình ngôn ngữ **đã được tiền huấn luyện** trên lượng văn bản rất lớn, rồi **tinh chỉnh** (fine-tune) toàn bộ tham số trên dữ liệu của bài toán. Mô hình mang theo hiểu biết ngôn ngữ chung nên cần ít dữ liệu hơn. Đồ án dùng cách này cho tất cả mô hình, và chọn tinh chỉnh (fine-tuning) thay vì chỉ dùng đặc trưng cố định (feature-based).

## 2.2. Kiến trúc Transformer

Các mô hình trong đồ án đều dựa trên Transformer [1], với cơ chế *tự chú ý* (self-attention) giúp mỗi từ "nhìn" được các từ còn lại trong câu. Có hai dạng:

- **Chỉ bộ mã hóa (encoder-only)**, như BERT [2] và XLM-RoBERTa [3]: đọc cả câu và tạo vector biểu diễn cho từng token. Phù hợp với bài toán gán nhãn.
- **Mã hóa – giải mã (encoder–decoder)**, như T5/mT5 [4][5], Flan-T5 [6] và BART [7]: đọc câu rồi **sinh** ra chuỗi văn bản đầu ra.

| Mô hình | Loại | Ngôn ngữ tiền huấn luyện | Số tham số (xấp xỉ) |
| :--- | :--- | :--- | :---: |
| `google/mt5-small` | Encoder–Decoder | Đa ngôn ngữ (101) | 300 triệu |
| `google/flan-t5-small` | Encoder–Decoder | Chủ yếu tiếng Anh | 77 triệu |
| `facebook/bart-base` | Encoder–Decoder | Tiếng Anh | 139 triệu |
| `xlm-roberta-base` | Encoder | Đa ngôn ngữ (100) | 278 triệu |

## 2.3. Học đa tác vụ và chia sẻ tham số

**Học đa tác vụ (Multi-Task Learning)** huấn luyện một mô hình cho nhiều tác vụ liên quan cùng lúc để chúng hỗ trợ nhau [8]. Có hai cách chia sẻ tham số:

- **Hard parameter sharing:** các tác vụ dùng chung phần lõi (ở đây là bộ mã hóa), chỉ khác phần đầu ra riêng của từng tác vụ.
- **Soft parameter sharing:** mỗi tác vụ có mô hình riêng, nhưng tham số được ràng buộc gần nhau.

Đồ án dùng *hard parameter sharing* ở cả hai hướng: hướng sinh văn bản chia sẻ toàn bộ tham số (một chuỗi đầu ra chứa cả khía cạnh lẫn cảm xúc), còn XLM-R 2-Head chia sẻ bộ mã hóa và tách thành hai đầu ra riêng.

## 2.4. Hai hướng tiếp cận cho ABSA

**(a) Gán nhãn chuỗi (discriminative).** Mỗi token được gán nhãn theo lược đồ **BIO**: `B-ASP` (bắt đầu khía cạnh), `I-ASP` (bên trong), `O` (không thuộc khía cạnh). Một đầu ra thứ hai phân loại cảm xúc cho các token thuộc khía cạnh.

| Câu | Service | was | slow | , | but | the | people | were | friendly |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BIO | B-ASP | O | O | O | O | O | B-ASP | O | O |
| Cảm xúc | negative | – | – | – | – | – | positive | – | – |

**(b) Sinh văn bản (generative).** Coi bài toán là dịch từ câu sang chuỗi `(khía cạnh, cảm xúc); ...` [9]. Ưu điểm là đơn giản và không cần biết vị trí khía cạnh. Nhược điểm là mô hình có thể sinh ra cụm từ không có trong câu.

## 2.5. Xử lý mất cân bằng nhãn

Khi lớp `neutral` quá ít, hàm mất mát Cross-Entropy thông thường khiến mô hình ưu tiên đoán `positive`/`negative`. Nhóm dùng **trọng số theo lớp**:

$$w_c = \left(\frac{N_{\max}}{N_c}\right)^{p}, \qquad p = 0{,}3$$

trong đó $N_c$ là số mẫu của lớp $c$ và $N_{\max}$ là số mẫu của lớp nhiều nhất. Lớp càng hiếm, trọng số càng lớn. Với $p=0{,}3$ trên tập huấn luyện tiếng Anh: positive = 1,00; negative = 1,33; neutral = 2,26. Trong hướng sinh văn bản, trọng số chỉ áp dụng lên các **token chỉ nhãn cảm xúc** (`positive`, `negative`, `neutral`), còn các token khác giữ trọng số 1.

## 2.6. Học đa ngôn ngữ và chuyển giao xuyên ngôn ngữ

Mô hình đa ngôn ngữ (mT5, XLM-R) học biểu diễn dùng chung cho nhiều ngôn ngữ. Nhờ đó có thể **zero-shot**: huấn luyện trên ngôn ngữ A rồi dùng cho ngôn ngữ B chưa từng thấy nhãn. Có thể huấn luyện chung nhiều ngôn ngữ hoặc riêng từng ngôn ngữ để so sánh.

## 2.7. Thước đo đánh giá

Gọi TP là số cặp dự đoán đúng, FP là số cặp dự đoán sai (thừa), FN là số cặp gold bị bỏ sót.

$$P=\frac{TP}{TP+FP},\quad R=\frac{TP}{TP+FN},\quad F1=\frac{2PR}{P+R}$$

- **Micro-F1:** gộp mọi cặp rồi tính một lần. Phản ánh chất lượng chung, bị lớp `positive` (đa số) chi phối.
- **Macro-F1:** tính F1 riêng cho ba lớp cảm xúc rồi lấy trung bình. Phản ánh việc mô hình có xử lý tốt lớp hiếm hay không.
- **Aspect F1:** chỉ xét khía cạnh, bỏ qua cảm xúc.
- **Polarity accuracy:** trong số khía cạnh đã tìm đúng, tỉ lệ gán đúng cảm xúc.
- **Khoảng tin cậy 95% (bootstrap):** lấy mẫu có hoàn lại các **câu** của tập test 2.000 lần, tính lại điểm mỗi lần, rồi lấy khoảng 2,5%–97,5%. Khoảng tin cậy rộng nghĩa là kết quả chưa chắc chắn. Với so sánh giữa hai mô hình, nhóm bootstrap ghép cặp trên hiệu số điểm, và coi là *có ý nghĩa* khi khoảng tin cậy của hiệu **không chứa 0**.

## 2.8. Công nghệ sử dụng

| Thành phần | Công cụ |
| :--- | :--- |
| Ngôn ngữ, framework | Python 3.11, PyTorch, HuggingFace Transformers |
| Tối ưu | AdamW (weight decay 0,01), lịch học tuyến tính có khởi động 10% |
| Thước đo | `editdistance` (khớp mờ nhãn cảm xúc), tự cài đặt trong `src/metrics.py` |
| Giao diện | Streamlit |
| Phần cứng | GPU GTX 1650 (4GB) cục bộ; GPU Kaggle P100 (16GB) |

---

# CHƯƠNG 3. PHÂN TÍCH DỮ LIỆU VÀ THIẾT KẾ MÔ HÌNH / HỆ THỐNG

## 3.1. Nguồn dữ liệu

Nhóm dùng bộ **M-ABSA** [10], một bộ dữ liệu ABSA song song gồm 21 ngôn ngữ và 7 miền, được tạo bằng cách dịch tự động kết hợp kiểm tra của con người. Đồ án lấy **3 miền** (Hotel, Laptop, Restaurant) và **3 ngôn ngữ** (en, vi, zh). Mỗi dòng có dạng:

```
câu####[['khía cạnh', 'loại khía cạnh', 'cảm xúc'], ...]
```

> **Lưu ý quan trọng:** dữ liệu tiếng Việt và tiếng Trung là **bản dịch** của tiếng Anh, không phải bình luận gốc của người dùng bản ngữ. Điều này ảnh hưởng đến cách diễn giải kết quả đa ngôn ngữ (mục 4.9).

## 3.2. Quy trình xây dựng tập dữ liệu

> **Hình 3.1. Quy trình xử lý dữ liệu, huấn luyện và đánh giá**
>
> ![Hình 3.1](report_figures/hinh_3_4_pipeline.png)

Script `src/build_multi_domain.py` thực hiện:

1. Đọc `train/dev/test` của từng cặp (miền, ngôn ngữ) từ M-ABSA.
2. **Bỏ nhãn `conflict`** (cảm xúc mâu thuẫn, rất hiếm).
3. **Bỏ các dòng có nhãn bị hỏng định dạng.** Trong dữ liệu gốc có 9 dòng tiếng Việt và 12 dòng tiếng Trung bị hỏng (trên tổng 6.393 dòng mỗi ngôn ngữ), nên số câu vi/zh ít hơn en một chút.
4. Trộn các miền *riêng trong từng tập* (train với train, test với test) rồi xáo trộn với `seed = 42`. Nhờ đó không có câu nào đi từ tập train sang tập test.
5. Ghi thêm file nhãn miền và ngôn ngữ của từng câu để đánh giá theo nhóm.

Kết quả là bốn bộ dữ liệu:

| Bộ dữ liệu | Ngôn ngữ | Train | Dev | Test | Tổng câu |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `multi_domain` | en | 3.783 | 950 | 1.660 | 6.393 |
| `multi_domain_vi` | vi | 3.778 | 950 | 1.656 | 6.384 |
| `multi_domain_zh` | zh | 3.778 | 947 | 1.656 | 6.381 |
| `multilingual_en_vi_zh` | en+vi+zh | 11.339 | 2.847 | 4.972 | **19.158** |

Ba miền có số lượng **gần bằng nhau nhưng không tuyệt đối**: tập train tiếng Anh gồm Hotel 1.255, Laptop 1.264, Restaurant 1.264 câu. Tập test là Hotel 584, Laptop 532, Restaurant 544.

## 3.3. Phân tích dữ liệu

> **Hình 3.2. Tổng quan dữ liệu**
>
> ![Hình 3.2](report_figures/hinh_3_1_tong_quan_du_lieu.png)

**Thống kê chính** (đơn vị: cặp khía cạnh–cảm xúc sau khi gộp trùng trong câu):

| Tập | Câu | Cặp | Positive | Negative | Neutral | NULL (% cặp) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| en – train | 3.783 | 4.582 | 3.145 | 1.229 | 208 | 22,9% |
| en – test | 1.660 | 2.185 | 1.579 | 511 | 95 | 23,5% |
| vi – test | 1.656 | 2.176 | 1.571 | 510 | 95 | 26,8% |
| zh – test | 1.656 | 2.181 | 1.576 | 511 | 94 | 23,6% |
| đa ngôn ngữ – train | 11.339 | 13.672 | 9.371 | 3.677 | 624 | 24,1% |
| đa ngôn ngữ – test | 4.972 | 6.542 | 4.726 | 1.532 | 284 | 24,6% |

**Nhận xét:**

1. **Mất cân bằng nhãn nặng:** `neutral` chỉ chiếm 4,6% cặp trong tập huấn luyện đa ngôn ngữ (positive 68,5%, negative 26,9%). Tập test tiếng Anh chỉ có **95** cặp neutral, nên điểm F1 của lớp Neutral dao động mạnh (xem khoảng tin cậy ở chương 4).
2. **Khía cạnh ẩn `NULL`:** chiếm khoảng một phần tư số cặp. Tiếng Việt có tỉ lệ cao nhất (26,8% so với 23,5% của tiếng Anh). Nhiều khả năng khi dịch, khía cạnh tiếng Anh không còn khớp nguyên văn trong câu tiếng Việt nên bị chuyển thành `NULL` (đây là nhận định của nhóm, chưa kiểm chứng trực tiếp).
3. **Độ dài câu:** trung bình 74 ký tự (en), 77 ký tự (vi), chỉ 25 ký tự (zh vì mỗi chữ Hán là một ký tự).

### 3.3.1. Hai điểm bất thường của dữ liệu cần lưu ý

> **Hình 3.3. Tỉ lệ câu không có nhãn khía cạnh trong từng tập (tiếng Anh)**
>
> ![Hình 3.3](report_figures/hinh_3_2_cau_khong_nhan.png)

- **Tập train/dev có câu không có nhãn, tập test thì không.** Với tiếng Anh, 298/3.783 câu train (7,9%) và 120/950 câu dev (12,6%) không có khía cạnh nào, trong khi tập test là 0/1.660. Mô hình vì thế được dạy rằng "có những câu không có khía cạnh", nhưng khi test lại không gặp loại câu này. Đây là sự **lệch phân phối** giữa train và test. Nhóm giữ nguyên các câu này (không loại) và ghi nhận như một hạn chế.
- **Trùng câu giữa train và test:** có 6 câu (en), 15 (vi), 17 (zh) và 38 câu (đa ngôn ngữ) của tập test trùng nguyên văn với một câu trong tập train. Con số rất nhỏ (dưới 1%) nên ít ảnh hưởng đến kết luận.

## 3.4. Thiết kế mô hình

### 3.4.1. Hướng 1 – Sinh văn bản (mT5, Flan-T5, BART)

> **Hình 3.4. Hướng sinh văn bản**
>
> ![Hình 3.4](report_figures/hinh_3_5_seq2seq.png)

- **Đầu vào:** câu đánh giá. **Đầu ra:** chuỗi `(khía cạnh_1, cảm xúc_1); (khía cạnh_2, cảm xúc_2)`; câu không có khía cạnh có đầu ra `None`.
- Toàn bộ tham số encoder–decoder được chia sẻ. Một chuỗi đầu ra chứa đồng thời cả hai tác vụ.
- Dùng hàm mất mát có trọng số (mục 2.5) khi huấn luyện; khi suy luận dùng giải mã tham lam (greedy, `num_beams = 1`).

### 3.4.2. Hướng 2 – XLM-RoBERTa 2-Head

> **Hình 3.5. Kiến trúc XLM-RoBERTa 2-Head + NULL Head**
>
> ![Hình 3.5](report_figures/hinh_3_3_kien_truc_xlmr_2head.png)

Một bộ mã hóa `xlm-roberta-base` **dùng chung** (hard parameter sharing) với ba đầu ra là các lớp tuyến tính:

| Đầu ra | Đầu vào | Nhãn | Nhiệm vụ |
| :--- | :--- | :--- | :--- |
| **Head 1 – BIO** | vector từng token | O, B-ASP, I-ASP | Trích xuất khía cạnh |
| **Head 2 – Cảm xúc** | vector từng token | positive, negative, neutral | Phân loại cảm xúc (tính trên token thuộc khía cạnh) |
| **Head phụ – NULL** | vector `[CLS]` của cả câu | none, positive, negative, neutral | Phát hiện khía cạnh ẩn |

**Hàm mất mát tổng:**

$$\mathcal{L}=\mathcal{L}_{\text{BIO}}+\lambda_{\text{sent}}\,\mathcal{L}_{\text{sent}}+\lambda_{\text{null}}\,\mathcal{L}_{\text{null}},\qquad \lambda_{\text{sent}}=1{,}0,\ \lambda_{\text{null}}=0{,}5$$

Hai thành phần sau dùng Cross-Entropy có trọng số lớp (mục 2.5).

**Tạo nhãn BIO từ dữ liệu.** Dữ liệu chỉ cho biết *chuỗi* khía cạnh, không cho biết *vị trí*. Nhóm tự tìm vị trí bằng cách tìm chuỗi khía cạnh (không phân biệt hoa thường) trong câu, ưu tiên cụm dài trước để tránh chồng lấp, rồi ánh xạ sang token qua `offset_mapping` của tokenizer. Cách này hoạt động trên cả tiếng Trung (không có khoảng trắng). Nhóm đo lại tỉ lệ khía cạnh gán được nhãn BIO:

| Ngôn ngữ | Tập train | Tập test |
| :--- | :---: | :---: |
| en | 97,96% | 97,79% |
| vi | 96,81% | 96,30% |
| zh | 97,56% | 97,90% |

Khoảng 2–4% khía cạnh **không thể gán nhãn** (không tìm thấy nguyên văn trong câu, thường do dịch). Phần này là mức trần của hướng gán nhãn: dù mô hình tốt đến đâu cũng không thể trả đúng các khía cạnh này.

**Giải mã.** Các token liên tiếp được dự đoán là `B-ASP`/`I-ASP` ghép thành một khía cạnh; cảm xúc lấy theo trung bình logits các token trong cụm. Đầu phụ `NULL` nếu dự đoán khác `none` thì thêm cặp `(NULL, cảm xúc)`. Mỗi câu chỉ có tối đa một cặp `NULL`.

Kết quả của cả hai hướng được đưa về cùng chuỗi `(khía cạnh, cảm xúc); ...` rồi chấm bằng **cùng một hàm** `src/metrics.py`, nên so sánh là công bằng về mặt thước đo.

## 3.5. Kiến trúc hệ thống

Hệ thống gồm ba khối: (1) **dữ liệu** (`src/build_multi_domain.py`, `src/dataset*.py`); (2) **huấn luyện và đánh giá** (`src/train.py`, `src/train_xlmr.py`, `src/evaluate_*.py`, `src/metrics.py`); (3) **giao diện Web** (`app.py`, Streamlit) nạp mô hình đã huấn luyện và kết quả thực nghiệm để minh họa.

---

# CHƯƠNG 4. THỰC NGHIỆM, ĐÁNH GIÁ VÀ TRIỂN KHAI

## 4.1. Thiết lập thực nghiệm

### 4.1.1. Các cấu hình mô hình

| Ký hiệu | Mô hình | Dữ liệu huấn luyện | Hàm mất mát | Epoch |
| :--- | :--- | :--- | :--- | :---: |
| mT5-CE3 | mT5-small | en | CE thường | 3 |
| mT5-CE8 | mT5-small | en | CE thường | 8 |
| mT5-WL3 | mT5-small | en | Có trọng số (p = 0,5) | 3 |
| mT5-WL8 | mT5-small | en | Có trọng số (p = 0,3) | 8 |
| Flan-WL8 | Flan-T5-small | en | Có trọng số (p = 0,3) | 8 |
| BART-WL8 | BART-base | en | Có trọng số (p = 0,3) | 8 |
| mT5-vi | mT5-small | vi | Có trọng số (p = 0,3) | 8 |
| mT5-Multi | mT5-small | en+vi+zh | Có trọng số (p = 0,3) | 6 |
| XLM-R-Multi | XLM-R 2-Head | en+vi+zh | Có trọng số (p = 0,3) | 8 |

> **Lưu ý:** mT5-WL3 dùng p = 0,5 (trọng số neutral 3,89), các cấu hình còn lại dùng p = 0,3 (trọng số neutral 2,26). Flan-T5 và BART-base được huấn luyện cùng công thức với mT5-WL8, nhưng **file cấu hình/nhật ký huấn luyện của hai mô hình này không còn lưu lại**, nên tham số chi tiết được suy ra từ tên cấu hình, chưa kiểm chứng.

### 4.1.2. Siêu tham số

| Tham số | Mô hình sinh văn bản | XLM-R 2-Head |
| :--- | :--- | :--- |
| Tốc độ học | 3e-4 | 3e-5 |
| Kích thước batch hiệu dụng | 16 (4 × tích lũy 4) cho mT5 chạy cục bộ; 16 (8 × 2) cho mT5 chạy trên Kaggle | 16 |
| Độ dài tối đa | câu 128, đầu ra 64 | 128 |
| Tối ưu, lịch học | AdamW, khởi động tuyến tính 10% | AdamW, khởi động tuyến tính 10% |
| Dừng sớm | patience = 3 | patience = 3 |
| Tiêu chí chọn mô hình | Macro-F1 trên tập dev (riêng mT5-CE 8 epoch dùng micro-F1) | Macro-F1 trên tập dev |
| Độ chính xác | fp32 | fp16 |
| Seed | 42 | 42 |

**Môi trường:** các mô hình tiếng Anh mT5 (CE và Weighted) chạy trên GPU GTX 1650 (mỗi lần 8 epoch mất khoảng 92–98 phút). Các mô hình đa ngôn ngữ chạy trên Kaggle P100 qua `notebooks/train_final_cloud.ipynb`.

### 4.1.3. Quy trình đánh giá

Mô hình được chọn dựa trên **tập dev**; tập **test chỉ dùng để báo cáo kết quả**, không dùng để chọn mô hình hay chỉnh tham số. Mọi mô hình dùng cùng thước đo (mục 2.7) và cùng danh sách câu test. Toàn bộ điểm số trong chương này đã được tính lại độc lập từ file dự đoán, và **trùng khớp** với kết quả do script đánh giá in ra.

## 4.2. Ablation: xử lý mất cân bằng nhãn (RQ1)

Thí nghiệm sạch nhất để trả lời RQ1 là dùng **cùng một mô hình mT5-small trên tiếng Anh**, thay đổi hàm mất mát và số epoch:

> **Hình 4.1. Ablation xử lý mất cân bằng nhãn**
>
> ![Hình 4.1](report_figures/hinh_4_1_ablation_mat_can_bang.png)

| Cấu hình | Micro-F1 [KTC 95%] | Macro-F1 [KTC 95%] | Neutral F1 |
| :--- | :---: | :---: | :---: |
| CE, 3 epoch | 60,93 [58,90–63,06] | 39,09 [37,44–40,74] | **0,00** |
| CE, 8 epoch | 64,55 [62,47–66,56] | 46,43 [43,22–49,78] | 12,84 |
| Có trọng số (p=0,5), 3 epoch | 55,41 [53,28–57,51] | 40,02 [37,13–42,95] | 16,83 |
| **Có trọng số (p=0,3), 8 epoch** | **64,61** [62,53–66,51] | **52,23** [48,56–55,60] | **30,51** |

**Nhận xét:**

- Với CE thường và 3 epoch, mô hình **không dự đoán được bất kỳ cặp neutral nào** (F1 = 0). Đây là hiện tượng "bỏ quên lớp hiếm".
- Huấn luyện lâu hơn (8 epoch) làm F1 Neutral lên 12,84, nhưng còn thấp.
- Thêm trọng số lớp (p = 0,3, 8 epoch) đẩy F1 Neutral lên **30,51** và macro-F1 tăng **+5,8 điểm so với CE 8 epoch** (khoảng tin cậy của hiệu số +2,6 đến +9,0, **có ý nghĩa**). Micro-F1 gần như không đổi (chênh +0,06, khoảng tin cậy −1,1 đến +1,1, **không có ý nghĩa**). Vậy trọng số lớp cải thiện lớp hiếm mà **không làm giảm** chất lượng chung.
- **Kết quả bất lợi cần nêu:** ở 3 epoch, hàm mất mát có trọng số (p=0,5) làm micro-F1 **giảm 5,5 điểm** (60,93 → 55,41). Mô hình cần đủ số epoch để học tốt khi trọng số mạnh. Lưu ý hai dòng này cũng khác nhau ở giá trị p và tiêu chí chọn mô hình, nên không phải so sánh chỉ thay đổi một yếu tố.

> **Lưu ý về tính hợp lệ:** hai cấu hình 8 epoch còn khác nhau ở **tiêu chí chọn mô hình trên tập dev** (CE chọn theo micro-F1, Weighted chọn theo macro-F1). Tiêu chí chọn theo macro-F1 tự nó cũng có thể ưu ái lớp Neutral, nên mức tăng +5,8 macro-F1 là đóng góp *gộp* của trọng số lớp và tiêu chí chọn, chưa tách riêng được. Nhóm chưa chạy thí nghiệm CE + chọn theo macro-F1 để tách hai yếu tố này.

> **Kết luận RQ1:** trọng số lớp giúp nhận diện Neutral (0 → 30,5), nhưng chỉ có tác dụng tốt khi huấn luyện đủ lâu. Ở cùng 8 epoch, F1 Neutral tăng +17,7 điểm (từ 12,84 lên 30,51); đây là mức tăng gộp của trọng số lớp và tiêu chí chọn mô hình (xem lưu ý trên).

## 4.3. So sánh kiến trúc trên tiếng Anh (RQ2)

> **Hình 4.2. So sánh các mô hình trên tập test tiếng Anh**
>
> ![Hình 4.2](report_figures/hinh_4_2_so_sanh_tieng_anh.png)

| Mô hình | Micro-F1 [KTC 95%] | Macro-F1 [KTC 95%] | Pos F1 | Neg F1 | Neu F1 | Aspect F1 | Pol. Acc. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| mT5-small (CE) | 64,55 [62,47–66,56] | 46,43 [43,22–49,78] | 68,48 | 57,96 | 12,84 | 73,07 | 87,55 |
| mT5-small (Weighted) | 64,61 [62,53–66,51] | 52,23 [48,56–55,60] | 68,84 | 57,35 | 30,51 | 73,05 | 87,72 |
| Flan-T5-small (Weighted) | 68,25 [66,35–70,22] | 56,23 [52,72–59,65] | 72,16 | 61,81 | 34,73 | 75,32 | 89,71 |
| BART-base (Weighted) | 72,11 [70,07–73,96] | **60,59** [56,94–63,92] | 75,77 | **66,47** | **39,53** | 77,99 | **91,89** |
| XLM-R 2-Head (Multi) | **72,25** [70,43–74,01] | 58,61 [54,99–62,10] | **76,96** | 63,79 | 35,09 | **78,02** | 91,63 |

**So sánh ghép cặp (bootstrap, hiệu số micro-F1):**

| Cặp so sánh | Hiệu số micro-F1 [KTC 95%] | Kết luận |
| :--- | :---: | :--- |
| Flan-T5 − mT5 (cùng Weighted) | +3,64 [+1,96; +5,39] | Flan-T5 tốt hơn, có ý nghĩa |
| BART − Flan-T5 | +3,86 [+2,11; +5,44] | BART tốt hơn, có ý nghĩa |
| XLM-R − BART | +0,14 [−1,61; +1,85] | **Không khác biệt** |

**Nhận xét:**

- Trong ba mô hình sinh văn bản, thứ tự mT5 < Flan-T5 < BART là rõ ràng (có ý nghĩa thống kê). Nhiều khả năng do mT5-small phải "chia sẻ sức chứa" cho 100 ngôn ngữ, còn Flan-T5 và BART tập trung vào tiếng Anh (đây là giả thuyết, chưa có thí nghiệm riêng để kiểm chứng).
- **XLM-R và BART không khác biệt** trên tiếng Anh (chênh 0,14 điểm, khoảng tin cậy trải rộng từ −1,6 đến +1,9). Không thể kết luận mô hình nào tốt hơn. XLM-R nhỉnh hơn ở micro-F1 và Pos F1, còn BART nhỉnh hơn ở macro-F1, Neg F1 và Neu F1, nhưng các chênh lệch này nằm trong khoảng nhiễu.
- Trên mọi mô hình, **Polarity Accuracy cao (87–92%)** và cao hơn nhiều so với micro-F1. Điều này cho thấy khi mô hình đã tìm đúng khía cạnh thì phần lớn cảm xúc cũng đúng, và điểm nghẽn nằm ở việc *tìm khía cạnh* (xem mục 4.7).

> **Lưu ý về tính công bằng:** XLM-R được huấn luyện trên dữ liệu **gấp khoảng 3 lần** (en+vi+zh, trong đó vi và zh là bản dịch của cùng nội dung), trong khi mT5, Flan-T5 và BART chỉ học trên tiếng Anh. Mô hình XLM-R ở bảng trên cũng không phải là mô hình chỉ học tiếng Anh. Vì vậy so sánh XLM-R với ba mô hình kia chỉ mang tính tham khảo, chưa phải so sánh "cùng điều kiện". Thí nghiệm "XLM-R chỉ học tiếng Anh" chưa được chạy (xem mục 4.9).

## 4.4. Đa ngôn ngữ: mT5 và XLM-R (RQ3)

Đây là so sánh **công bằng nhất** của đồ án: cả hai mô hình cùng học trên dữ liệu en+vi+zh và cùng được đánh giá trên cùng ba tập test.

> **Hình 4.3. Huấn luyện chung en+vi+zh, đánh giá riêng từng ngôn ngữ**
>
> ![Hình 4.3](report_figures/hinh_4_3_da_ngon_ngu.png)

| Ngôn ngữ | Mô hình | Micro-F1 [KTC 95%] | Macro-F1 | Neu F1 | Aspect F1 | Pol. Acc. | F1 khía cạnh hiện | F1 NULL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Anh | mT5-Multi | 65,99 [64,03–68,00] | 50,66 | 23,12 | 74,99 | 87,20 | 66,74 | 63,29 |
| Anh | **XLM-R** | **72,25** [70,43–74,01] | **58,61** | **35,09** | **78,02** | **91,63** | **73,03** | **69,56** |
| Việt | mT5-Multi | 60,74 [58,74–62,82] | 44,28 | 16,87 | 70,50 | 85,19 | 61,02 | 59,87 |
| Việt | **XLM-R** | **66,57** [64,75–68,56] | **53,59** | **32,00** | **72,86** | **90,25** | **66,30** | **67,34** |
| Trung | mT5-Multi | 65,56 [63,50–67,64] | 49,03 | 20,11 | 74,51 | 87,35 | 66,53 | 61,86 |
| Trung | **XLM-R** | **69,28** [67,42–71,09] | **54,04** | **27,71** | **75,29** | **91,05** | **69,60** | **68,18** |

| Cặp | Hiệu số micro-F1 [KTC 95%] | Hiệu số macro-F1 [KTC 95%] |
| :--- | :---: | :---: |
| XLM-R − mT5, tiếng Anh | +6,26 [+4,39; +8,01] | +7,95 [+3,95; +11,64] |
| XLM-R − mT5, tiếng Việt | +5,83 [+3,75; +7,87] | +9,31 [+5,67; +13,21] |
| XLM-R − mT5, tiếng Trung | +3,72 [+1,78; +5,61] | +5,01 [+1,85; +8,05] |

**Nhận xét:**

- XLM-R 2-Head **tốt hơn mT5-small có ý nghĩa thống kê trên cả ba ngôn ngữ**, ở cả micro-F1 và macro-F1.
- Chênh lệch đáng kể ở khía cạnh ẩn `NULL` (+6,3 đến +7,5 điểm F1) và ở độ chính xác cảm xúc (+3,7 đến +5,1 điểm). Có thể giải thích một phần vì XLM-R gán nhãn trực tiếp lên vị trí từ trong câu nên không "bịa" ra cụm từ không có thật như mô hình sinh văn bản, và đầu `NULL` riêng xử lý khía cạnh ẩn.
- Ngôn ngữ khó nhất là **tiếng Việt** (micro-F1 66,57), tiếp theo là tiếng Trung (69,28), dễ nhất là tiếng Anh (72,25). Một phần nguyên nhân có thể nằm ở chất lượng dữ liệu dịch: tiếng Việt có tỉ lệ `NULL` cao nhất (26,8%) và tỉ lệ khía cạnh gán được nhãn BIO thấp nhất (96,3%).
- Lưu ý: mT5-Multi huấn luyện 6 epoch, XLM-R 8 epoch, nên chênh lệch số epoch cũng là một yếu tố gây khác biệt.

## 4.5. Chuyển giao xuyên ngôn ngữ (RQ3, tiếp)

> **Hình 4.4. Tiếng Việt: zero-shot, đơn ngữ và đa ngôn ngữ**
>
> ![Hình 4.4](report_figures/hinh_4_4_chuyen_giao_tieng_viet.png)

| Chiến lược | Đánh giá trên | Micro-F1 [KTC 95%] | Macro-F1 |
| :--- | :---: | :---: | :---: |
| BART zero-shot (học en) | vi | 1,60 [0,90–2,36] | 0,91 |
| mT5 zero-shot (học en) | vi | 16,56 [14,68–18,53] | 12,38 |
| mT5 zero-shot (học en) | zh | 39,46 [37,18–41,66] | 25,28 |
| mT5 đơn ngữ (học vi) | vi | 59,17 [57,11–61,30] | 43,02 |
| mT5 đa ngôn ngữ (en+vi+zh) | vi | 60,74 [58,74–62,82] | 44,28 |
| XLM-R đa ngôn ngữ (en+vi+zh) | vi | 66,57 [64,75–68,56] | 53,59 |

**Nhận xét:**

- **Zero-shot rất yếu:** mT5 học tiếng Anh rồi dùng cho tiếng Việt chỉ đạt 16,6 điểm; dùng cho tiếng Trung đạt 39,5 điểm. Cần có dữ liệu có nhãn của chính ngôn ngữ đích.
- **BART gần như bằng không (1,6):** điều này gần như chắc chắn là do BART chỉ được tiền huấn luyện trên tiếng Anh nên bộ từ vựng không biểu diễn được tiếng Việt, tiếng Trung. Đây không phải một so sánh công bằng với mT5 mà chỉ minh họa nhu cầu dùng mô hình đa ngôn ngữ.
- **Huấn luyện chung có tốt hơn huấn luyện riêng không?** Điểm của mT5 đa ngôn ngữ cao hơn đơn ngữ một chút: +1,57 trên tiếng Việt (60,74 so với 59,17) và +1,38 trên tiếng Anh (65,99 so với 64,61). Tuy nhiên **khoảng tin cậy của hiệu số đều chạm 0** (tiếng Việt: −0,05 đến +3,22; tiếng Anh: −0,01 đến +2,86). Vậy dữ liệu **chưa đủ bằng chứng** để khẳng định huấn luyện chung giúp ích. Hơn nữa hai cấu hình này khác nhau cả về lượng dữ liệu (gấp 3) lẫn số epoch.

## 4.6. Phân tích theo miền, khía cạnh hiện/ẩn và cảm xúc

> **Hình 4.5. Kết quả theo miền (XLM-R) và khía cạnh hiện/ẩn (tiếng Việt)**
>
> ![Hình 4.5](report_figures/hinh_4_6_theo_mien_va_null.png)

**Theo miền (micro-F1, XLM-R):**

| Ngôn ngữ | Hotel | Laptop | Restaurant |
| :--- | :---: | :---: | :---: |
| Anh | 70,94 | 71,74 | 74,06 |
| Việt | 65,13 | 63,61 | 70,75 |
| Trung | 68,55 | 68,56 | 70,71 |

Miền Restaurant luôn đạt điểm cao nhất; miền Laptop trong tiếng Việt thấp nhất (63,61). Mỗi miền chỉ có khoảng 530–580 câu test nên chênh lệch vài điểm giữa các miền chưa chắc chắn, chưa nên diễn giải quá sâu.

**Khía cạnh hiện và ẩn (`NULL`):** với XLM-R, F1 của khía cạnh `NULL` gần bằng F1 của khía cạnh hiện: tiếng Anh 69,56 so với 73,03; tiếng Trung 68,18 so với 69,60; tiếng Việt 67,34 so với 66,30 (ở đây `NULL` còn cao hơn). Mô hình sinh văn bản có F1 `NULL` thấp hơn XLM-R (ví dụ tiếng Việt: 59,87 so với 67,34).

**Theo lớp cảm xúc:** `neutral` luôn là lớp khó nhất (F1 27,7–39,5 ở các mô hình tốt nhất, so với 64–77 của `positive`). Trong 95 cặp neutral của tập test tiếng Anh, có **38** cặp (XLM-R) mà mô hình đã tìm đúng khía cạnh nhưng gán sai cảm xúc. Chú ý: vì chỉ có 95 mẫu neutral, các khoảng tin cậy của F1 Neutral rất rộng (xem hình 4.2).

> **Hình 4.6. Ma trận nhầm lẫn cảm xúc (XLM-R, trên các khía cạnh đã tìm đúng)**
>
> ![Hình 4.6](report_figures/hinh_4_7_ma_tran_nham_lan.png)

## 4.7. Phân tích lỗi (RQ4)

> **Hình 4.7. Số phận của các cặp gold trong tập test**
>
> ![Hình 4.7](report_figures/hinh_4_5_phan_loai_loi.png)

Mỗi cặp gold thuộc đúng một trong các trường hợp: dự đoán đúng; đúng khía cạnh nhưng sai cảm xúc; **sai ranh giới** (dự đoán cụm từ chứa hoặc nằm trong cụm gold); **bỏ sót** khía cạnh; hoặc bỏ sót `NULL`.

| Mô hình | Đúng | Sai cảm xúc | Sai ranh giới | Bỏ sót khía cạnh | Bỏ sót NULL |
| :--- | :---: | :---: | :---: | :---: | :---: |
| mT5 (en) | 62,8% | 8,8% | 6,0% | 13,3% | 9,2% |
| BART (en) | 71,5% | 6,3% | 5,4% | 10,5% | 6,2% |
| XLM-R (en) | 71,1% | 6,5% | 4,8% | 11,0% | 6,5% |
| XLM-R (vi) | 63,4% | 6,8% | 5,7% | 15,9% | 8,2% |
| XLM-R (zh) | 67,6% | 6,6% | 6,8% | 12,1% | 6,9% |

*(Cột "Sai cảm xúc" gồm cả trường hợp gold là neutral.)*

**Nhận xét:**

- **Lỗi lớn nhất là bỏ sót khía cạnh** (10–16%), sau đó đến bỏ sót `NULL` (6–9%). Lỗi cảm xúc (6–9%) và lỗi ranh giới (5–7%) nhỏ hơn. Điều này khớp với việc Polarity Accuracy cao: **trích xuất khía cạnh là điểm nghẽn**.
- Ở phía dự đoán, XLM-R tiếng Anh sinh ra 253 khía cạnh "thừa" và 90 `NULL` "thừa" trong số 2.117 cặp dự đoán.
- Tiếng Việt có tỉ lệ bỏ sót khía cạnh cao nhất (15,9%), phù hợp với việc dữ liệu dịch có nhiều khía cạnh khó căn chỉnh.

**Ví dụ lỗi điển hình (XLM-R, trích từ file dự đoán):**

| Loại lỗi | Câu | Gold | Dự đoán |
| :--- | :--- | :--- | :--- |
| Sai ranh giới | `no backlit keyboard .` | (keyboard, negative) | (backlit keyboard, negative) |
| Sai ranh giới | `got the second laptop, died within a month...` | (second laptop, negative) | (laptop, negative) |
| Sai ranh giới (vi) | `...a Chromebook đáp ứng hầu hết những gì tôi cần...` | (Chromebook, positive) | (a Chromebook, positive) |
| Bỏ sót khía cạnh | `The waiter was a bit unfriendly and the feel of the restaurant was crowded.` | (waiter, negative); (feel, negative) | (waiter, negative) |
| Bỏ sót khía cạnh (vi) | `...vị trí rất tuyệt vời, chúng tôi sẽ không quay lại khách sạn này.` | (vị trí, positive); (khách sạn, negative) | (vị trí, positive) |
| Khía cạnh thừa | `I guarantee you won't be disappointed, there's also valet parking.` | (NULL, positive) | (valet parking, positive); (NULL, positive) |
| Sai cảm xúc (vi) | `bánh kếp nên lớn hơn... để biện minh cho chi phí...` | (bánh kếp, negative) | (bánh kếp, positive) |

Nhiều "lỗi ranh giới" thực chất là **bất đồng cách gán nhãn** (ví dụ `keyboard` hay `backlit keyboard` đều có thể coi là hợp lý), nên cách chấm khớp tuyệt đối làm giảm điểm một cách hơi nghiêm khắc. Một thước đo khớp một phần (partial match) sẽ cho điểm cao hơn.

## 4.8. Triển khai: giao diện Web

Nhóm xây dựng ứng dụng Streamlit (`app.py`) gồm 4 tab: (1) **Live Demo** nhập câu bất kỳ bằng tiếng Anh, Việt hoặc Trung và chọn mô hình XLM-R 2-Head hoặc mô hình sinh văn bản; (2) **Dataset Explorer** xem dữ liệu; (3) **Phân tích chi tiết** từng mô hình (kết quả theo lớp, theo miền, ma trận nhầm lẫn, danh sách lỗi); (4) **Bảng so sánh** các thí nghiệm. Chạy bằng lệnh `streamlit run app.py`.

> 📷 **[BẠN CHÈN ẢNH 1]** *Hình 4.8. Tab "Live Demo" với một câu tiếng Việt.*  
> Cách chụp: chạy `.\.venv\Scripts\streamlit.exe run app.py`, vào Tab 1, chọn ngôn ngữ **Tiếng Việt**, nhập: `Đồ ăn ở đây rất ngon và tươi, nhưng nhân viên phục vụ quá chậm.`, bấm chạy rồi chụp màn hình kết quả.

> 📷 **[BẠN CHÈN ẢNH 2]** *Hình 4.9. Tab "Live Demo" với câu tiếng Anh và tiếng Trung.* Chụp tương tự, câu gợi ý: `The battery life is great but the keyboard feels cheap.` và `电池续航很棒，屏幕清晰，但键盘手感一般。`

> 📷 **[BẠN CHÈN ẢNH 3]** *Hình 4.10. Tab 3 – phân tích chi tiết một mô hình (ma trận nhầm lẫn, kết quả theo miền).*

**Kiểm thử nhanh với các câu tự viết.** Script `src/smoke_test_multilingual.py` cho cả hai mô hình chạy trên 18 câu (6 câu mỗi ngôn ngữ) không nằm trong tập dữ liệu. Kết quả (kèm nhận xét, gồm cả các câu mô hình còn sai) ở **Phụ lục B**.

## 4.9. Hạn chế và các mối đe dọa đến độ tin cậy

Phần này ghi lại trung thực những điểm làm giảm độ chắc chắn của kết luận:

1. **Chỉ một lần chạy (seed = 42).** Chưa lặp lại với nhiều seed nên không biết độ dao động do khởi tạo ngẫu nhiên. Khoảng tin cậy trong báo cáo chỉ phản ánh độ dao động do *chọn mẫu tập test*, không phản ánh dao động do huấn luyện.
2. **Điều kiện so sánh chưa đồng nhất.** Dữ liệu huấn luyện (en so với en+vi+zh), số epoch (6 so với 8) và tiêu chí chọn mô hình khác nhau giữa một số cặp so sánh (mục 4.1). Chưa chạy thí nghiệm "XLM-R chỉ học tiếng Anh" nên chưa tách được đóng góp của kiến trúc và của lượng dữ liệu.
3. **Dữ liệu vi/zh là bản dịch**, có lỗi (dòng hỏng, khía cạnh trùng lặp, khía cạnh không còn khớp nguyên văn). Điểm số tiếng Việt, tiếng Trung đo trên văn bản dịch, không chắc phản ánh bình luận tự nhiên của người bản ngữ.
4. **Lệch phân phối train/test:** tập train/dev có câu không nhãn, tập test không có (mục 3.3.1).
5. **Lớp Neutral rất ít** (95 cặp test tiếng Anh), nên F1 Neutral và macro-F1 dao động mạnh.
6. **Thiếu nhật ký huấn luyện** của Flan-T5, BART-base (không còn file cấu hình), và thiếu lịch sử huấn luyện của các mô hình chạy trên Kaggle.
7. **Chấm điểm nghiêm ngặt** (khớp tuyệt đối, bỏ qua loại khía cạnh) và mỗi câu tối đa một cặp `NULL` ở XLM-R.
8. Chưa đo thời gian suy luận và chưa thử nghiệm với bình luận thực tế quy mô lớn.

---

# KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## Kết luận

Đồ án đã xây dựng bộ dữ liệu ABSA 3 miền × 3 ngôn ngữ (19.158 câu), hai hướng mô hình và một giao diện Web minh họa, rồi đánh giá bằng cùng một thước đo có khoảng tin cậy. Các kết luận chính:

1. **(RQ1)** Hàm mất mát có trọng số cải thiện rõ lớp Neutral của mT5-small (F1 Neutral từ 12,84 lên 30,51; macro-F1 +5,8) mà không làm giảm micro-F1, với điều kiện huấn luyện đủ lâu.
2. **(RQ2)** Trên tiếng Anh: BART-base > Flan-T5-small > mT5-small (có ý nghĩa thống kê); XLM-R 2-Head và BART **không khác biệt** (72,25 so với 72,11).
3. **(RQ3)** Khi cùng huấn luyện trên en+vi+zh, XLM-R 2-Head vượt mT5-small có ý nghĩa trên cả ba ngôn ngữ (micro-F1 72,25 / 66,57 / 69,28 so với 65,99 / 60,74 / 65,56). Chưa đủ bằng chứng khẳng định huấn luyện chung tốt hơn huấn luyện riêng; zero-shot thì rất yếu.
4. **(RQ4)** Lỗi chủ yếu là bỏ sót khía cạnh và khía cạnh ẩn; phân loại cảm xúc trên khía cạnh đã tìm đúng đạt trên 90%.

## Hướng phát triển

- Chạy nhiều seed và thí nghiệm "XLM-R chỉ học tiếng Anh" để so sánh công bằng và đo độ dao động.
- Thử mô hình mạnh hơn (mT5-base, XLM-R large) và các mô hình tiếng Việt như PhoBERT.
- Dùng dữ liệu bình luận tiếng Việt tự nhiên thay vì bản dịch.
- Cho phép nhiều `NULL` trong một câu; dùng thước đo khớp một phần cho ranh giới khía cạnh.
- Đóng gói thành API và đo thời gian suy luận.

---

# TÀI LIỆU THAM KHẢO

> **[Rà soát lại thông tin xuất bản trước khi nộp; định dạng IEEE hoặc theo quy định của trường.]**

[1] A. Vaswani et al., "Attention Is All You Need," *NeurIPS*, 2017.  
[2] J. Devlin, M.-W. Chang, K. Lee, K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," *NAACL*, 2019.  
[3] A. Conneau et al., "Unsupervised Cross-lingual Representation Learning at Scale" (XLM-R), *ACL*, 2020.  
[4] C. Raffel et al., "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer" (T5), *JMLR*, 2020.  
[5] L. Xue et al., "mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer," *NAACL*, 2021.  
[6] H. W. Chung et al., "Scaling Instruction-Finetuned Language Models" (Flan-T5), *JMLR*, 2024.  
[7] M. Lewis et al., "BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension," *ACL*, 2020.  
[8] R. Caruana, "Multitask Learning," *Machine Learning*, 28, 1997.  
[9] W. Zhang et al., "Towards Generative Aspect-Based Sentiment Analysis," *ACL*, 2021.  
[10] C. Wu et al., "M-ABSA: A Multilingual Dataset for Aspect-Based Sentiment Analysis," *EMNLP*, 2025.  
[11] M. Pontiki et al., "SemEval-2014 Task 4: Aspect Based Sentiment Analysis," *SemEval*, 2014.

---

# PHỤ LỤC

## Phụ lục A. Bảng đầy đủ các thí nghiệm trên tập test

Số liệu trong `results/verified/model_results.json`.

| Thí nghiệm | Test | Micro-F1 | Macro-F1 | P | R | Neu F1 | Aspect F1 | Pol. Acc. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| mT5 CE 3 epoch | en | 60,93 | 39,09 | 66,33 | 56,34 | 0,00 | 70,77 | 84,96 |
| mT5 CE 8 epoch | en | 64,55 | 46,43 | 66,46 | 62,75 | 12,84 | 73,07 | 87,55 |
| mT5 Weighted (p=0,5) 3 epoch | en | 55,41 | 40,02 | 61,54 | 50,39 | 16,83 | 67,89 | 80,54 |
| mT5 Weighted (p=0,3) 8 epoch | en | 64,61 | 52,23 | 66,54 | 62,79 | 30,51 | 73,05 | 87,72 |
| Flan-T5 Weighted 8 epoch | en | 68,25 | 56,23 | 69,55 | 67,00 | 34,73 | 75,32 | 89,71 |
| BART Weighted 8 epoch | en | 72,11 | 60,59 | 72,70 | 71,53 | 39,53 | 77,99 | 91,89 |
| XLM-R Multi | en | 72,25 | 58,61 | 73,41 | 71,12 | 35,09 | 78,02 | 91,63 |
| XLM-R Multi | vi | 66,57 | 53,59 | 70,11 | 63,37 | 32,00 | 72,86 | 90,25 |
| XLM-R Multi | zh | 69,28 | 54,04 | 71,02 | 67,63 | 27,71 | 75,29 | 91,05 |
| mT5 Multi | en | 65,99 | 50,66 | 66,18 | 65,81 | 23,12 | 74,99 | 87,20 |
| mT5 Multi | vi | 60,74 | 44,28 | 61,49 | 60,02 | 16,87 | 70,50 | 85,19 |
| mT5 Multi | zh | 65,56 | 49,03 | 65,88 | 65,25 | 20,11 | 74,51 | 87,35 |
| mT5 học vi | vi | 59,17 | 43,02 | 60,38 | 58,00 | 15,31 | 69,93 | 83,58 |
| mT5 zero-shot (en→) | vi | 16,56 | 12,38 | 33,24 | 11,03 | 3,48 | 21,82 | 75,47 |
| mT5 zero-shot (en→) | zh | 39,46 | 25,28 | 51,55 | 31,96 | 2,08 | 47,24 | 83,27 |
| BART zero-shot (en→) | vi | 1,60 | 0,91 | 24,00 | 0,83 | 0,00 | 2,81 | 56,25 |

*Mô hình "mT5 CE 3 epoch" được lưu với tên `legacy_baseline` (kết quả giữa kỳ); "mT5 Weighted 3 epoch" là `weighted_loss_s42`.*

## Phụ lục B. Kết quả kiểm thử 18 câu tự viết

Script `src/smoke_test_multilingual.py` cho hai mô hình đa ngôn ngữ chạy trên 18 câu tự viết (6 câu mỗi ngôn ngữ). Các câu này **không có nhãn gold**, nên cột đánh giá dưới đây là **nhận xét chủ quan của nhóm**, không phải điểm số.

| # | Ngôn ngữ | Câu | mT5-Multi | XLM-R 2-Head | Nhận xét |
| :-: | :---: | :--- | :--- | :--- | :--- |
| 1 | en | The food was absolutely amazing, but the service was terrible and slow. | (food, pos); (service, neg) | (food, pos); (service, neg) | Cả hai đúng |
| 2 | en | Great battery life and clear screen, though the keyboard feels a bit cheap. | (battery life, pos); (screen, **neg**); (keyboard, neg) | (battery life, pos); (screen, pos); (keyboard, neg) | mT5 sai cảm xúc "screen" |
| 3 | en | Rooms are on the basic side, but they have everything that you'd need. | (Rooms, neu) | (Rooms, neu) | Hợp lý |
| 4 | en | Screen is average by 2017 standards. | (Screen, neu) | (Screen, neu) | Đúng |
| 5 | en | I'd definitely stay there again. | (NULL, pos) | (NULL, pos) | Đúng |
| 6 | en | No backlit keyboard. | (backlit keyboard, neg) | (backlit keyboard, neg) | Đúng (gold có thể là "keyboard") |
| 7 | vi | Đồ ăn ở đây rất ngon và tươi, nhưng nhân viên phục vụ quá chậm. | (Đồ ăn, pos); (nhân viên phục vụ, neg) | (Đồ ăn, pos); (nhân viên phục vụ, neg) | Cả hai đúng |
| 8 | vi | Phòng khách sạn sạch sẽ và vị trí thuận tiện, tuy nhiên giá hơi đắt. | (Phòng khách sạn, pos); (vị trí, pos) | (Phòng, pos); (**sạn**, pos); (NULL, neg) | mT5 bỏ sót "giá"; XLM-R cắt sai từ "khách sạn" thành "sạn" |
| 9 | vi | Thời lượng pin rất trâu và màn hình sắc nét, nhưng bàn phím hơi cứng. | (thời lượng pin, **neu**); (bàn phím, neg) | (Thời lượng pin, pos); (màn hình, pos); (bàn phím, neg) | mT5 sai cảm xúc và bỏ sót "màn hình"; XLM-R đúng |
| 10 | vi | Phòng ở mức cơ bản, không có gì quá nổi bật nhưng đủ dùng. | (Phòng, neu) | (Phòng, neu) | Hợp lý |
| 11 | vi | Chắc chắn sẽ quay lại lần sau! | (NULL, pos) | (NULL, pos) | Đúng |
| 12 | vi | Máy chạy mượt, quạt êm, đáng tiền. | (NULL, pos) | (Máy, pos); (NULL, pos) | Cả hai bỏ sót "quạt" |
| 13 | zh | 食物非常美味，但是服务太慢了。 | (食物, pos); (服务, neg) | (食物, pos); (服务, neg) | Cả hai đúng |
| 14 | zh | 酒店位置很方便，房间干净整洁，只是价格有点贵。 | (位置, pos); (房间, pos); (酒店, neg) | (NULL, neg) | mT5 gán "酒店" thay vì "价格"; XLM-R bỏ sót hai khía cạnh tích cực |
| 15 | zh | 电池续航很棒，屏幕清晰，但键盘手感一般。 | (电池续航, pos); (屏幕清晰, pos); (键盘, neu) | (电池续航, pos); (屏幕, pos); (键盘, neu) | XLM-R gọn hơn |
| 16 | zh | 房间比较普通，但基本设施都有。 | (房间, neu); (基本设施, neu) | (房间, neu) | Chấp nhận được |
| 17 | zh | 下次一定会再来！ | (NULL, pos) | (NULL, pos) | Đúng |
| 18 | zh | 没有背光键盘。 | (背光键盘, neg) | (背光键盘, neg) | Đúng |

**Nhận xét:** trên 18 câu này, XLM-R có kết quả hợp lý ở 16 câu, mT5-Multi ở khoảng 12 câu (đếm theo đánh giá chủ quan). Cả hai mô hình đều **không hoàn hảo**: còn sai ranh giới từ tiếng Việt (câu 8), bỏ sót khía cạnh (câu 12, 14) và nhầm cảm xúc (câu 2, 9 với mT5). Kết quả này chỉ có tính minh họa, không thay thế cho số liệu trên tập test.

## Phụ lục C. Cách tái lập kết quả

```powershell
# 1. Tính lại toàn bộ số liệu (đọc data/ và results/, ghi results/verified/)
.\.venv\Scripts\python.exe scripts/audit_report_data.py

# 2. Sinh lại toàn bộ hình trong báo cáo
.\.venv\Scripts\python.exe docs/report_figures/make_figures.py

# 3. Chạy giao diện Web
.\.venv\Scripts\streamlit.exe run app.py
```

