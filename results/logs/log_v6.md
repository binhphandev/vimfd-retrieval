
## V5 — khai thác âm khó (DRY RUN – không dùng)
- Tham số: seed=42, top_k=50, n_neg=4, strict_n1=False, thời gian=13s
- train: 5155 dương, 20543 âm (1:3.99); bỏ vì 0 âm: 19; thiếu ảnh: 0; TB bị loại/truy vấn: 9.3/50; âm cùng loại: 56%; âm cùng loại và khớp n−1 thuộc tính: 45%
- val: 860 dương, 3440 âm (1:4.00); bỏ vì 0 âm: 0; thiếu ảnh: 0; TB bị loại/truy vấn: 8.5/50; âm cùng loại: 53%; âm cùng loại và khớp n−1 thuộc tính: 45%
- Kiểm tra 20 cặp (tự động): 20/20 — nhớ ghi kết quả ĐỌC BẰNG MẮT của A vào log

## V5 — khai thác âm khó
- Tham số: seed=42, top_k=50, n_neg=4, strict_n1=False, thời gian=89s
- train: 5171 dương, 20660 âm (1:4.00); bỏ vì 0 âm: 3; thiếu ảnh: 0; TB bị loại/truy vấn: 8.0/50; âm cùng loại: 78%; âm cùng loại và khớp n−1 thuộc tính: 55%
- val: 860 dương, 3440 âm (1:4.00); bỏ vì 0 âm: 0; thiếu ảnh: 0; TB bị loại/truy vấn: 8.6/50; âm cùng loại: 66%; âm cùng loại và khớp n−1 thuộc tính: 56%
- Kiểm tra 20 cặp (tự động): 20/20 — nhớ ghi kết quả ĐỌC BẰNG MẮT của A vào log

## V5 — khai thác âm khó (DRY RUN – không dùng)
- Tham số: seed=42, top_k=50, n_neg=4, strict_n1=False, thời gian=14s
- train: 5155 dương, 20506 âm (1:3.98); bỏ vì 0 âm: 19; truy vấn có <4 âm: 47; thiếu ảnh: 0; TB bị loại/truy vấn: 10.4/50; âm cùng loại: 67%; âm cùng loại và khớp n−1 thuộc tính: 54%
- val: 860 dương, 3440 âm (1:4.00); bỏ vì 0 âm: 0; truy vấn có <4 âm: 0; thiếu ảnh: 0; TB bị loại/truy vấn: 9.1/50; âm cùng loại: 59%; âm cùng loại và khớp n−1 thuộc tính: 49%
- Kiểm tra 20 cặp (tự động): 20/20 — nhớ ghi kết quả ĐỌC BẰNG MẮT của A vào log

## V5 — khai thác âm khó
- Tham số: seed=42, top_k=50, n_neg=4, strict_n1=False, thời gian=35s
- train: 5171 dương, 20660 âm (1:4.00); bỏ vì 0 âm: 3; truy vấn có <4 âm: 15; thiếu ảnh: 0; TB bị loại/truy vấn: 8.7/50; âm cùng loại: 85%; âm cùng loại và khớp n−1 thuộc tính: 61%
- val: 860 dương, 3440 âm (1:4.00); bỏ vì 0 âm: 0; truy vấn có <4 âm: 0; thiếu ảnh: 0; TB bị loại/truy vấn: 8.9/50; âm cùng loại: 70%; âm cùng loại và khớp n−1 thuộc tính: 58%
- Kiểm tra 20 cặp (tự động): 20/20 — nhớ ghi kết quả ĐỌC BẰNG MẮT của A vào log
