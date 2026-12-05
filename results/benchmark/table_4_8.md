**Bảng 4.8. NDCG@10 của các hệ thống phân tầng theo số thuộc tính trong truy vấn**

| Hệ thống | 1 thuộc tính (n = 1) | 2 thuộc tính (n = 2) | ≥ 3 thuộc tính (n ≥ 3) | Toàn tập (200) |
|---|---:|---:|---:|---:|
| TF-IDF | 0,5935 | 0,4866 | 0,3981 | 0,4929 |
| BM25 | 0,7016 | 0,6677 | 0,5568 | 0,6436 |
| CLIP gốc + dịch máy | 0,4239 | 0,3918 | 0,2816 | 0,3673 |
| Bi-encoder văn bản | 0,4960 | 0,4704 | 0,3594 | 0,4436 |
| FashionCLIP + dịch máy | 0,5117 | 0,4842 | 0,3404 | 0,4477 |
| ViCLIP-OT | 0,1380 | 0,1138 | 0,1027 | 0,1181 |
| Bộ mã hóa kép | 0,4158 | 0,3618 | 0,3160 | 0,3647 |
| ViMFR | 0,5856 | 0,5091 | 0,4476 | 0,5142 |

Nguồn: nhóm thực hiện, tổng hợp từ `metrics_by_group.csv` và `metrics_summary.csv`.
