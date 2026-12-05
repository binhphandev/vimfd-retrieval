# evaluation/ — số liệu, bảng và hình cho báo cáo (Chương 4)

Chạy **sau** khi đã có kết quả V7, V8, qrels (`build_qrels.py`) và V11 (`compute_benchmark_metrics.py`).
Các script trong `tables/` và `figures/` chạy độc lập (không import lẫn nhau, không import `config`), không cần GPU,
model, FAISS hay VnCoreNLP. Chạy từ thư mục gốc dự án bằng đường dẫn file: `python evaluation/<nhóm>/<file>.py`.
Đầu ra nằm ở `results/report/` (trừ Bảng 4.8 nằm ở `results/benchmark/`, Bảng 4.14 nằm ở `results/v8_k_sweep/`).

Thư viện: `numpy` (kiểm định hoán vị); `matplotlib`, `numpy` và `pillow` (hình); các script bảng còn lại chỉ dùng thư viện chuẩn.
Khảo sát K1 (`colab/k_sweep.ipynb`) cần GPU T4 và CPU trên Colab, cài thư viện trong notebook.

## Tài nguyên đầu vào (do các bước trước tạo)

| Tài nguyên | Nguồn |
|---|---|
| `results/runs/*.run` (8 hệ thống) | V7: `data/annotation/benchmark_runs/run_baselines.py` (6 baseline); V8: `data/annotation/benchmark_runs/run_vimfr.py` (`dual_encoder`, `vimfr`) |
| `data/annotation/benchmark/qrels_graded.txt` (kèm `qrels_strict.txt`, `qrels_broad.txt`) | `python -m data.annotation.benchmark_labeling.build_qrels` |
| `data/annotation/benchmark/queries_200_checked.csv` (nếu có, không thì `queries_200.csv`) | `data/annotation/benchmark_queries/` (`build_queries.py` và các bước kiểm tra truy vấn); cùng quy tắc `labeling_utils.queries_path()` |
| `results/benchmark/metrics_per_query.csv`, `metrics_summary.csv`, `metrics_by_group.csv` | V11: `python -m data.annotation.benchmark_analysis.compute_benchmark_metrics` |
| `results/benchmark/table_4_8.csv` | `evaluation/tables/build_table_4_8.py` |
| `results/train_loss_log.csv` | `src/training/train.py` |
| `results/v8_k_sweep/<thiết bị>/k_*/` (`runs/vimfr.run`, `logs/latency.csv`) | `colab/k_sweep.ipynb` (một lượt T4, một lượt CPU); đóng gói đầu vào bằng `make_k_sweep_colab_zip.py` ở gốc dự án |
| `data/splits/test.jsonl`, `data/processed/images/` | pipeline dữ liệu (chỉ cho Hình 4.4) |

`metrics_per_query.csv` có 1.600 dòng (8 hệ thống × 200 truy vấn). `compute_benchmark_metrics.py` cũng ghi `worst30.csv`; các script trong
`evaluation/` **không đọc file này** (xem Lưu ý).

## Ánh xạ bảng/hình ↔ file

| Báo cáo | File | Đầu ra |
|---|---|---|
| Bảng 4.7 | (V11, không thuộc `evaluation/`) | `results/benchmark/metrics_summary.csv` |
| Bảng 4.8 | `tables/build_table_4_8.py` | `results/benchmark/table_4_8.csv`, `table_4_8.md` |
| Bảng 4.10 | `tables/vimfr_failure_analysis.py` | `results/report/tables/vimfr_failure_analysis.csv` |
| Bảng 4.12 | `tables/pairwise_permutation_tests.py` | `results/report/tables/pairwise_permutation_tests.csv` |
| Bảng 4.13 | `tables/condensed_list_metrics.py` | `results/report/tables/condensed_list_metrics.csv` |
| Bảng 4.14 | `tables/k_sweep_summary.py` | `results/v8_k_sweep/<thiết bị>/k_sweep_summary.csv`; ô cuối của notebook ghép thành `results/v8_k_sweep/k_sweep_table.csv` |
| Hình 4.1 | `figures/plot_training_curve.py` | `results/report/figures/fig_training_curve.png` |
| Hình 4.2 | `figures/plot_system_comparison.py` | `results/report/figures/fig_system_comparison.png` |
| Hình 4.3 | `figures/plot_ndcg_by_num_attrs.py` | `results/report/figures/fig_ndcg_by_num_attrs.png` |
| Hình 4.4 | `figures/plot_bm25_vs_vimfr_cases.py` | `results/report/figures/fig_bm25_vs_vimfr_cases.png` |

Tên file theo nội dung, không theo số bảng/hình; đổi số chương thì chỉ cần sửa bảng ánh xạ này.

## Lệnh chạy

```
python evaluation/tables/build_table_4_8.py
python evaluation/tables/vimfr_failure_analysis.py
python evaluation/tables/pairwise_permutation_tests.py
python evaluation/tables/condensed_list_metrics.py
python evaluation/figures/plot_training_curve.py --log results/train_loss_log.csv
python evaluation/figures/plot_system_comparison.py --ci
python evaluation/figures/plot_ndcg_by_num_attrs.py
python evaluation/figures/plot_bm25_vs_vimfr_cases.py
```

Khảo sát K1 (Bảng 4.14):

```
python make_k_sweep_colab_zip.py          # tạo vimfd-k-sweep.zip, tải lên Drive (MyDrive/thesis/)
# chạy evaluation/colab/k_sweep.ipynb: một lượt T4, rồi đổi runtime sang CPU và chạy lại
python evaluation/tables/k_sweep_summary.py --root results/v8_k_sweep/gpu_t4 --device gpu_t4
python evaluation/tables/k_sweep_summary.py --root results/v8_k_sweep/cpu --device cpu
```

Notebook đã gọi `k_sweep_summary.py` ở mỗi lượt; hai lệnh trên chỉ cần khi tóm tắt lại trên máy cục bộ từ run đã tải về.
Phải tạo lại zip khi qrels hoặc file truy vấn đổi.

## Lưu ý

- **Biến thể chấm.** Recall@K/MRR mặc định dùng biến thể **broad** (liên quan = nhãn >= 1), khớp cột `*_broad` của V11.
  Muốn dùng bản chặt (nhãn = 2) thì đổi `VARIANT = "strict"` trong `pairwise_permutation_tests.py` và `plot_system_comparison.py`,
  và `RECALL_COL = "recall_10_strict"` trong `vimfr_failure_analysis.py`. `k_sweep_summary.py` và `condensed_list_metrics.py`
  chấm theo broad (cố định trong code). NDCG@10 luôn dùng qrels graded. Giá trị strict và broad có mẫu số khác nhau nên không so trực tiếp.
- **Pool bias.** `judged@10` của cả 8 hệ thống chỉ khoảng 0,15 đến 0,20: sản phẩm chưa có nhãn bị tính là không liên quan nên
  mọi điểm số là cận dưới. Bảng 4.13 (`condensed_list_metrics.py`) kiểm tra ảnh hưởng này. Một truy vấn có `judged_10 = 0`
  (ví dụ Q021 của ViMFR) thì NDCG = 0 chỉ phản ánh thiếu nhãn.
- **Bảng 4.10.** `vimfr_failure_analysis.py` chỉ đo độ phủ ứng viên (top-50 dual-encoder) và độ phủ qrels, rồi ghi một dòng cho
  mỗi truy vấn ViMFR có Recall@10 = 0 (61/200 ở bản broad). Cột `manual_cause` để điền tay sau khi đọc từng truy vấn. Script không đọc `worst30.csv`:
  file đó là 30 dòng đầu (theo mã truy vấn) trong số các truy vấn ViMFR có NDCG@10 thấp nhất; vì nhiều truy vấn cùng NDCG = 0 nên không phải
  mẫu "tệ nhất" hay mẫu ngẫu nhiên.
- **Bảng 4.12.** Kiểm định hoán vị lật dấu, hai phía, 100.000 lần, seed 42, Bonferroni theo số so sánh trong `COMPARISONS`.
  Với 0 hoán vị cực đoan thì p = 1/100.001, là cận dưới của phép kiểm. Cột `significant` chỉ cho biết có khác biệt,
  hướng của khác biệt nằm ở dấu của `delta_mean_A_minus_B`.
- **Hình 4.4.** `plot_bm25_vs_vimfr_cases.py` luôn chèn chú thích "Hình 4.4" vào ảnh (không có cờ tắt); ba hình còn lại mặc định
  không chèn (bật bằng `--with-caption`). Truy vấn thành công và thất bại tự chọn theo chênh NDCG@10 lớn nhất;
  đổi bằng `--success-query`, `--failure-query`.
- **Khảo sát K1.** Mỗi cấu hình đo một lần; GPU chạy fp16, CPU chạy fp32 nên chất lượng lệch rất nhỏ giữa hai lượt (Bảng 4.14 lấy chất lượng
  từ lượt GPU). Độ trễ tính bằng `total_ms` (tách từ, mã hóa truy vấn, FAISS, rerank) sau khi bỏ 5 truy vấn làm nóng (195 mẫu).