# Phản biện thử mù — 13/12/2026 (bản sau R7)

Tác tử độc lập (vai Associate Editor BSPC, model Fable), chỉ được đọc bản thảo, hình, tài liệu bổ trợ và tóm tắt Guide for Authors.
**Khuyến nghị: Major revision.**

## Kiểm lại từng ý và xử lý

| Ý | Kiểm lại | Xử lý |
|---|---|---|
| M1. Không có bằng chứng xác nhận; ngưỡng cắt 1/99, ngưỡng 0,05 và so sánh phương pháp đều chọn sau khi thấy kết quả trên cùng người tham gia | **Đúng** | Đã ghi rõ ở Deviations (iii), Limitations và câu cuối Conclusions: khuyến nghị là thăm dò, cần xác nhận trên dữ liệu độc lập. Thí nghiệm xác nhận mới (đề cương đóng băng, fold/seed mới hoặc bộ dữ liệu thứ hai) **chờ anh quyết** |
| M2. Bài không nêu hàm kích hoạt | **Đúng** (mã: ReLU sau stem và sau phép cộng residual, không có kích hoạt giữa depthwise và pointwise) | Đã mô tả đủ kiến trúc ở mục 3.4 |
| M2. Ablation residual/BN/kích hoạt; tổng quát hóa "small wearable networks like this one" | Đúng một phần | Đã hạ giọng Conclusion và Discussion (mất mát lớn chủ yếu ở DS-TCN). Ablation **chờ anh quyết** |
| M3. Baseline đặc trưng thắng; thiếu baseline mức cửa sổ gộp về mức người tham gia | Đúng | Đã có sẵn trong bài (Discussion). Thí nghiệm mới **chờ anh quyết** |
| M4a. Phân tích tương đương là thăm dò và chưa hiệu chỉnh | Đúng | Đã thêm "this equivalence analysis is exploratory" ở Results; Conclusions ghi "In exploratory within-fold analyses" |
| M4b. CI của QAT rộng hơn biên ±0,02 | **Đúng** | Đã ghi ở Results, Discussion và Conclusions |
| M4c. Kiểm định Wilcoxon coi 25 mô hình là độc lập | Đúng | Đã ghi giới hạn này ngay sau các kiểm định. Bootstrap phân tầng **chờ anh quyết** |
| M4e. "cost at most 0.004" là so với FP32 | Đúng | Đã ghi "relative to FP32" |
| M5. Các bộ ước lượng per-tensor tự cài; MSE tệ bất thường | Đã nêu sẵn trong Limitations | Giữ nguyên |
| M6. g0 có "tái lập" độc lập không? | **Đúng là lỗi**: g0 trùng hoàn toàn w0 (FP32 khác 0,0) | Sửa: "run g0 has the same models and losses as run w0"; bảng run ghi "repeat of w0" |
| M6. v0–v1 không có trong Methods; bảng ghi seeds 0–3 | Đúng | Đã mô tả v0–v1 (seeds 2 và 3, cắt 0,1/99,9 và 1/99) trong Methods và Supplement S4 |
| M6. y1 khác u1 không giải thích | Đúng | Đã giải thích: y1 dùng phiên bản script tiêu thụ trạng thái ngẫu nhiên khác |
| M6. Run a lỗ 0,087 còn z0 lỗ 0,010 dù huấn luyện tất định | Đã nêu: chỉ tất định với cùng script và seed; a và z dùng phiên bản script khác | Giữ nguyên |
| M7, M8. Phân nhóm theo mức bệnh; đo năng lượng thô | Đúng | Năng lượng: anh yêu cầu đưa vào, đã ghi rõ là ước lượng thô kèm hạn chế. Phân tích theo mức bệnh **chờ anh quyết** |
| Minor: "nested cross-validation" sai với mạng nơ-ron | Đúng | Sửa tóm tắt và mở đầu thành "participant-level cross-validation" |
| Minor: AUROC, int8, ESP32-S3 chưa định nghĩa trong tóm tắt | Đúng | Đã định nghĩa |
| Minor: chính tả Anh-Anh (favour, artefacts, analysed, licence) | Đúng | Sửa sang Anh-Mỹ |
| Minor: nhiều câu > 45 từ | Đúng (103 câu > 30 từ) | Tách hết; chỉ còn câu khai báo AI theo mẫu bắt buộc của Elsevier |
| Minor: 7 tài liệu arXiv, 2 là đối chứng PADS duy nhất | **Đúng** | Thay bằng bản đã xuất bản (Gholami 2022, Sandler 2018, Lea 2017, Zhao BIBM 2025); bỏ Zannat 2026 vì chưa xuất bản |
| Minor: Bảng 1 thiếu "et al." | Đúng | Sửa tên tác giả |
| Minor: Bảng 9 "Mean loss" dùng số dương cho phần tăng | Đúng | Đổi thành "Mean change" và ghi chú dấu |
| Minor: comment header về revision trong file nguồn | Đúng | Đã xóa |
| Minor: dài khoảng 8.900 từ | Sai một phần: văn xuôi thân bài khoảng 5.000 từ; con số 8.900 tính cả bảng và tiêu đề | Không cắt; có thể chuyển mục 4.5–4.7 sang Supplement nếu biên tập yêu cầu |
| Minor: thiếu highlights, hình chỉ có PNG | Sai: tác tử chỉ được đưa bản PNG; highlights.docx và hình PDF vector có trong gói nộp | Không cần sửa |

## Kiểm tra tự động sau khi sửa
- Tóm tắt 250 từ (giới hạn ≤ 250).
- Câu > 30 từ: 0 trong thân bài, trừ câu khai báo AI theo mẫu.
- 5 công thức đánh số (1)–(5), mỗi công thức đều được trích trong bài.
- 52 tài liệu tham khảo, 0 arXiv/preprint, **5 bài BSPC** (El Allam 2026, Magni 2026, Coyle-Asbil 2026, Ortone 2026, Xu 2026 CardioLike-Net). 10 mục không có DOI đều là kỷ yếu NeurIPS/ICML/MLSys hoặc bài năm 1979 vốn không có DOI.
- Mọi con số trong văn xuôi cũ còn nguyên trong văn xuôi mới (kiểm bằng script); chỉ bỏ số của Zannat 2026.

## Rà soát lần cuối (13/12, 17:30)
- Bảng 1: bài Zhao (BIBM 2025) có chia theo người tham gia (4-fold mức subject) → sửa "n.r." thành "yes"; cột "INT8" đổi thành "Quantized" vì bài Xu chỉ nói "low-bit".
- Định nghĩa chữ viết tắt ngay lần đầu trong thân bài (AUROC, int8, CI, SD, CNN, Bi-LSTM, FP32).
- Mọi chú thích bảng/hình tự đứng được: thêm dòng chữ viết tắt cho 10 bảng, 3 hình và Bảng S1.
- "Grey" → "Gray"; bỏ một trích dẫn không cần ở câu suy luận về min/max; sửa 2 đại từ treo.
- Hình 3 chuyển về ngay sau đoạn trích đầu tiên (trang 18).
- Cover letter: bỏ chữ "nested", ghi đủ tên trường; highlights: "INT8" → "int8" (73–82 ký tự).
- Kiểm tra tự động: 34 trang, không trang nào có khoảng trắng lớn hay bảng tràn lề; 0 tham chiếu hỏng; tóm tắt 250 từ; 5 công thức; 52 tài liệu, 5 bài BSPC, 0 preprint.
