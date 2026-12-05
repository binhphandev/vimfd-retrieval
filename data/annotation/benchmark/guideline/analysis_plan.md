# Kế hoạch phân tích benchmark (khóa cùng ngày khóa `guideline_v1.md`, trước khi giao lô chính)

Mục đích: chốt trước các lựa chọn phân tích để không chọn cách đẹp hơn sau khi thấy kết quả.

## 1. Đầu vào đã đóng băng
- 200 truy vấn: `queries_200_checked.csv` (sha256 trong `frozen_systems.json`, 0 truy vấn đổi so với bản gốc).
- 8 hệ thống: tfidf, bm25, clip_vi2en, bienc_text, fashionclip_vi2en, viclip_ot, dual_encoder, vimfr. Chỉ các hệ thống này được báo cáo điểm.
- Corpus xếp hạng: 1.449 sản phẩm Test, độ sâu run 50.

## 2. Pool
- Độ sâu pool bằng độ sâu chỉ số: **K = 10** (hợp top-10 của cả tám hệ thống) cộng hạt giống, 3 sản phẩm ngẫu nhiên cùng danh mục (`ctrl_miss`), 2 khác danh mục (`ctrl_neg`).
- Với K = 10, `judged@10` = 1,0 của từng hệ thống theo cấu trúc.
- Nếu vòng thử đo được thời gian gán trên mỗi cặp làm tổng công vượt khả năng: hạ K và chỉ số chính đồng thời xuống @5 (ghi ở đây, rồi dựng lại pool). Không giữ chỉ số @10 với pool nông hơn.

## 3. Nhãn
- Công thức nhãn 0/1/2 trong `guideline_v1.md` mục 8, tính bằng `build_qrels.py` từ phán đoán K/M/X.
- Ba qrels: `qrels_graded.txt` (0/1/2), `qrels_strict.txt` (liên quan = nhãn 2), `qrels_broad.txt` (liên quan = nhãn >= 1).

## 4. Chỉ số
- **Chính:** NDCG@10, gain `2^nhãn - 1`, trên `qrels_graded`. IDCG tính từ nhãn của pool sắp giảm dần, cắt ở 10.
- **Phụ:** Recall@10 và MRR@10, báo cả hai cách (chặt trên `qrels_strict`, rộng trên `qrels_broad`). Recall là tương đối so với pool.
- Báo cáo cả hai cách phụ, kèm `judged@10` (= 1,0 mọi hệ thống).

## 5. Kiểm định
- CI 95%: bootstrap theo truy vấn, 10.000 lần, seed 42.
- So sánh có cặp, định trước (hoán vị có cặp hai phía, 100.000 lần, seed 42), hiệu chỉnh **Holm** cho bốn so sánh:
  1. vimfr với bm25
  2. vimfr với dual_encoder
  3. dual_encoder với clip_vi2en
  4. vimfr với bienc_text
- So sánh ngoài danh sách này gọi là thăm dò, không dùng để kết luận.

## 6. Độ vững (báo cáo bắt buộc)
- **Theo người gán:** thứ hạng tám hệ thống bằng nhãn của từng người trên phần chồng, tương quan thứ hạng (Kendall).
- **Theo định nghĩa:** kết quả trên `qrels_strict` và `qrels_broad`.
- **Độ thiếu hụt pool:** tỉ lệ nhãn >= 1 trong `ctrl_miss`; điểm đổi bao nhiêu khi bỏ từng hệ thống khỏi pool.
- **Phân tầng:** `n_attrs` (1, 2, 3+), danh mục (áo, quần, phụ kiện), sản phẩm có mô tả đầy đủ so với chỉ tên và màu.
- Thứ hạng đảo chiều giữa các cách tính nghĩa là kết luận chưa vững và phải ghi như vậy.

## 7. Kiểm soát chất lượng gán (ngưỡng dùng trong `check_label_quality.py`)
- κ tuyến tính nhãn chung >= 0,70; κ từng thuộc tính >= 0,75; tự nhất quán κ >= 0,80; cặp âm hiển nhiên đúng >= 98%.
- Phần chồng: 50 truy vấn phân tầng theo (tác giả, n_attrs, danh mục), hai người gán độc lập, cách nhau >= 7 ngày. Gán lại 8% cặp sau >= 7 ngày.
- Báo thêm Gwet AC1, ma trận nhầm lẫn và chiều lệch.

## 8. Vòng thử
- Dừng khi hai vòng liên tiếp đạt ngưỡng ở mục 7. Tối đa 4 vòng. Nhãn vòng thử không vào benchmark.
- Đo giây trên mỗi cặp để chốt K ở mục 2.

## 9. Hạn chế phải nêu trong báo cáo
- Số người gán: hai (A, B). Không có người thứ ba nên bất đồng phân xử bằng họp có viện dẫn điều khoản.
- Ở phần chồng, mỗi người gán cả truy vấn do chính mình viết.
- Người gán có tham gia phát triển hệ thống (nêu rõ ai); giảm thiểu bằng mù hệ thống ở cấp cặp.
- 387/1.449 sản phẩm Test chỉ có tên và màu, nên nhiều thuộc tính là X và nhãn 1.
