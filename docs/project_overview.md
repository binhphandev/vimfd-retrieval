# ViMFD Retrieval — Tổng quan dự án

> Cập nhật 02/12/2026 (benchmark đã làm lại và tính lại ngày 02/12; khảo sát K1 (9.11.4), đo độ trễ API và kiểm khớp serving (10.1, 10.2) cũng đã chạy lại; NDCG@10 của Cấu hình A đã bỏ theo quyết định 02/12/2026, 9.12.4). Mô hình: dual-encoder `best_short_29112026.pt` (epoch 16, val loss 2,1563), cross-encoder `cross_encoder_best` (epoch 5, val_loss 0,1572), split 11.571 / 1.450 / 1.449. Số liệu dẫn từ artifact và log, không mặc nhiên chứng minh pipeline tái lập được trên máy khác.
>
> **Trạng thái đối chiếu mã:** đã đối chiếu cấu hình, đóng gói, dữ liệu (trừ `train.jsonl`), dual-encoder, đánh giá, index, serving, và nhóm benchmark (mục 9.1, 9.2, 9.6 đến 9.10, gồm `labeling_utils.py`, `build_pool.py`, `make_batches.py`, `check_label_quality.py`, `build_qrels.py`). Đã đối chiếu thêm `queries_utils.py`, `vimfr_failure_analysis.py`, `guideline_v1.md`, `analysis_plan.md`, `bad_products_reasons.csv`, `queries_200_checked.csv`, `loss_log.csv` (Cấu hình A), `bang_4_11_A_vs_B.csv`, `bang_4_11_ndcg.csv`, `run_vimfr.py` (V8). Đã đối chiếu thêm CSV chính thức và hình của `evaluation/` (Bảng 4.10, 4.12, 4.13; Hình 4.1 đến 4.4), `train_colab_CH3.ipynb`, `make_train_ch3_colab_zip.py`, `run_meta.json` của Cấu hình A. Đã đối chiếu thêm (02/12/2026) `config.py`, `check_serving_parity.py`, `measure_api_latency.py`, `make_parity_colab_zip.py`, `parity_latency_colab.ipynb`, `plot_bm25_vs_vimfr_cases.py`, `k_sweep_table.csv`, hai `k_sweep_summary.csv`, `vimfr_failure_analysis.csv` (có `manual_cause`), các CSV, log và `*.health.json` của đo độ trễ API (CPU, GPU T4), `parity_gpu_t4.log`, `env_gpu_t4.json`. Chưa đối chiếu: `config.example.py`, `train_cross_encoder.py`.
>
> **Benchmark:** truy vấn, tám run, pool, nhãn, qrels và chỉ số (V11) đã làm lại; `judged@10` = 1,0 ở cả tám hệ thống (pool lập từ đúng bộ run đã đóng băng). Chỉ số tính trên nhãn hiện có (Recall tương đối theo pool). Bảng 4.7, 4.8, 4.10, 4.12 và Hình 4.2 đến 4.4 có số mới (9.10, 9.11); Bảng 4.13 bỏ; Bảng 4.14 (K1) có số mới (9.11.4); độ trễ API và parity serving đã đo lại (10.2).

## 1. Tóm tắt

ViMFD Retrieval là nguyên mẫu tìm kiếm sản phẩm thời trang nam bằng tiếng Việt (áo, quần, phụ kiện). API và giao diện hỗ trợ truy vấn bằng văn bản, ảnh hoặc kết hợp; hệ thống mã hóa truy vấn và ảnh sản phẩm thành vector, tìm theo cosine, rồi lọc metadata và phân trang. Tên model trong mã là `ViMFRModel`; tên dự án là **ViMFD Retrieval**. Thuật ngữ dùng thống nhất trong tài liệu: mục 1.1.

- **Dual-encoder:** CLIP ViT-B/32 (ảnh) và PhoBERT-base (văn bản), hai projection head về 256 chiều (mục 5, 6). Mặc định mở 2 block cuối mỗi backbone (Cấu hình B: 28.880.897 tham số cập nhật, 12,95%); CH3 so với Cấu hình A đóng băng backbone (mục 9.12).
- **FAISS `IndexFlatIP`** trên vector L2-normalize, 14.470 vector ảnh (mục 7).
- **Cross-encoder** (PhoBERT + `Linear(768, 1)`) rerank top-50 của dual-encoder; hai thành phần tạo thành hệ thống ViMFR trong benchmark (mục 9.5, 9.7). Trong API, cross-encoder là giai đoạn 2 bật bằng `CE_ENABLED` và chỉ chạy với truy vấn thuần chữ (mục 2).
- **FastAPI, catalog và giao diện HTML/CSS/JS** (mục 2, 10).
- **Pipeline dữ liệu** (làm sạch theo nguồn, chia split theo nhóm, kiểm định 109 mục: 107 PASS, 2 WARN, 0 FAIL; mục 4) và **bộ đánh giá dual-encoder** (`evaluate.py`, mục 8).
- **Pipeline annotation và benchmark (V0 đến V11):** 200 truy vấn (`queries_200_checked.csv`, sha256 `651f4f229772…`), tám hệ thống được đóng băng 01/12/2026 20:50, `qrels_{graded,strict,broad}.txt` 11.205 cặp có nhãn (pool 10.193 + 1.012 kiểm soát; nhãn 0/1/2 = 7.911 / 2.027 / 1.267; guideline v1.3; κ tuyến tính 0,773 trên 2.758 cặp gán đôi; mục 9.6 đến 9.9), thí nghiệm CH3 (9.12).

**Kết quả benchmark chính** (nhãn mới, `judged@10` = 1,0; mục 9.10, 9.11): NDCG@10 cao nhất là BM25 (0,6436), rồi ViMFR (0,5142), TF-IDF (0,4929), FashionCLIP (0,4477), bi-encoder văn bản (0,4436), CLIP gốc (0,3673), dual-encoder (0,3647), ViCLIP-OT (0,1181). BM25 hơn ViMFR và ViMFR hơn dual-encoder đều có ý nghĩa thống kê (Bảng 4.12); ViMFR hơn TF-IDF thì không (p = 0,35). BM25 đứng đầu ở cả bảy chỉ số; thứ hạng từ hạng 2 trở xuống đổi theo chỉ số (Kendall giữa NDCG@10 và Recall@10 rộng 0,618). ViMFR có 11/200 truy vấn NDCG@10 = 0. 11 truy vấn không có sản phẩm nhãn 2 nên chỉ số chặt tính trên 189 truy vấn.

### 1.1 Thuật ngữ dùng thống nhất

Các bảng dùng đúng các tên dưới đây. Tên run (`tfidf`, `dual_encoder`, ...) dùng khi nói về file `.run` và luôn kèm tên hệ thống ở bảng liệt kê run (9.7.2, 9.8).

| Thuật ngữ | Nghĩa |
|---|---|
| Dual-encoder | `ViMFRModel` đứng một mình (nhánh ảnh CLIP + nhánh văn bản PhoBERT); run `dual_encoder` |
| ViMFR | Hệ thống hai giai đoạn trong benchmark và API: Dual-encoder lấy top-K1, cross-encoder rerank; run `vimfr`. Không phải tên lớp `ViMFRModel` |
| Bi-encoder văn bản | Baseline `bkai-foundation-models/vietnamese-bi-encoder`; run `bienc_text`; không liên quan Dual-encoder của dự án |
| TF-IDF, BM25 | Baseline từ khóa trên `text_seg`; run `tfidf`, `bm25` |
| CLIP gốc + dịch máy, FashionCLIP + dịch máy, ViCLIP-OT | Baseline ảnh–văn bản; run `clip_vi2en`, `fashionclip_vi2en`, `viclip_ot` |
| Cấu hình A / B / C | Đóng băng toàn bộ backbone / mở 2 block cuối mỗi backbone (mặc định) / tinh chỉnh toàn bộ (9.12.1) |
| T→I, I→I | Truy vấn văn bản → ảnh sản phẩm; truy vấn bằng ảnh phụ → ảnh đại diện (8.1) |
| Text đầy đủ, text ngắn | Truy vấn T→I bằng `text_seg` đầy đủ; bằng một trong ba biến thể ngắn `name`, `head4`, `head3_color` khi validate và đánh giá (4.2) |
| Mức sản phẩm, mức nhóm | Đáp án là đúng sản phẩm; hoặc mọi sản phẩm cùng `group_id` (6.2, 8.1) |
| Gallery full, test-only | 14.470 sản phẩm (gần điều kiện API); 1.449 sản phẩm test (8.1) |
| Recall@k | Viết đầy đủ trong bảng; "R@k" chỉ là viết tắt trong văn bản |
| Nhãn graded, chặt, rộng | `qrels_graded` nhãn 0/1/2; chặt (`strict`): liên quan = nhãn 2; rộng (`broad`): liên quan = nhãn ≥ 1 (9.9) |
| `judged@10` | Tỉ lệ sản phẩm top-10 đã có nhãn; với bộ nhãn hiện hành bằng 1,0 ở mọi hệ thống (9.8), nên mọi sản phẩm top-10 đều có nhãn. Recall vẫn tương đối theo pool (mẫu số chỉ gồm sản phẩm trong pool) |
| MRR@10 | Tên cột trong Bảng 4.7 và bảng ở 9.12.4; cutoff k = 10 theo mã V11 (`mrr_at_k`) |
| Thuộc tính truy vấn | màu (`MAU`), chất liệu (`CHAT_LIEU`), kiểu dáng (`KIEU_DANG`), phong cách (`PHONG_CACH`); loại sản phẩm là `LOAI` |
| Split | `train`, `val`, `test` viết thường trong bảng |
| Nguồn, danh mục | Nguồn: `local` (thương hiệu nội địa: aristino, johnhenry, henstore, icondenim), `tiki`, `lazada`; danh mục (`category`): áo, quần, phụ kiện |
| Epoch tốt nhất | Epoch được chọn theo tiêu chí (`mix` với Dual-encoder, val loss với cross-encoder) |

## 2. Phạm vi và luồng hệ thống

Mỗi tiểu mục ứng với một file hoặc nhóm file. API REST chạy local, chưa triển khai production (mục 10.2).

```text
Truy vấn chữ ─ chính sách màu ─ preprocess_query ─ PhoBERT ─ projection ─┐
                                                                          ├─ cosine / z-score ─ lọc giá ─ lọc màu ─ [rerank K1 đầu] ─ sắp xếp giá ─ phân trang
Truy vấn ảnh ─ to_square ─ transform ─ CLIP Vision ─ projection ─────────┘
Ảnh sản phẩm ─ index ảnh (nạp vào RAM một lần bằng `reconstruct_n`); API không dùng index văn bản
```

### 2.1 `src/serving/catalog.py`: quy tắc dùng chung

`build_index.py` và `engine.py` cùng import từ đây.

- **Dữ liệu:** `load_products` đọc `SPLIT_DIR/{train,val,test}.jsonl`, bỏ id trùng (giữ bản đầu); thiếu file hoặc dòng JSON lỗi thì dừng.
- **Ảnh đại diện:** chỉ xét ảnh có `local_path`; ưu tiên `is_featured`, không có thì `position` nhỏ nhất. `resolve_image` bỏ tiền tố `images/`, nối `IMAGE_DIR`, thử thêm đuôi `.jpg/.jpeg/.png/.webp`.
- **Transform:** `get_eval_transform` = `get_image_transform("test")` của `data/dataset.py`. Ảnh người dùng đi qua `to_square` trước: xoay theo EXIF, ghép nền trắng cho ảnh trong suốt, resize LANCZOS theo cạnh dài, đặt giữa khung vuông trắng `IMAGE_SIZE`.
- **Fingerprint:** sha256 toàn file checkpoint, lấy 32 ký tự hex đầu. Metadata index nằm ở `<tên index>.meta.json`.
- **Màu:** `COLOR_VOCAB` có 15 màu chuẩn ("xanh" không rõ sắc độ là một nhóm riêng; bộ 15 màu này dùng để lọc màu lúc tìm kiếm, độc lập với bộ 18 màu của bộ trích thuộc tính ở 9.3 và `color_table.csv` ở 9.9, nên hai con số không so với nhau được); `extract_colors` khớp từ khóa dài trước; `strip_colors` xóa từ khóa của màu bị bỏ.

### 2.2 `src/serving/text_utils.py`: tiền xử lý truy vấn

`preprocess_query` = `clean_text` (NFKC, giải mã HTML, bỏ thẻ, emoji, ký tự zero-width) rồi `segment` (chữ thường, tối đa `MAX_SEG_SYLLABLES = 300` âm tiết, tách từ bằng VnCoreNLP `py_vncorenlp`, không phải `underthesea`). Có khóa luồng vì VnCoreNLP chạy trên Java. Thư mục model lấy từ biến môi trường `VNCORENLP_DIR`, mặc định `vncorenlp/` ở gốc dự án. Kiểm khớp với `text_seg`: `python src/serving/text_utils.py --train data/splits/train.jsonl` (`--n`, mặc định 200); chưa có kết quả chạy được ghi lại.

### 2.3 `src/serving/engine.py`: `SearchEngine`

**Khởi động.** Nạp checkpoint `CHECKPOINT_BEST`, tokenizer, VnCoreNLP, index ảnh, catalog, bảng màu và cross-encoder; làm nóng reranker, encoder văn bản và encoder ảnh.
- Fingerprint trong meta lệch checkpoint, hoặc index có id không nằm trong catalog: dừng, trừ khi `ALLOW_STALE_INDEX = True`.
- **Thiếu file meta: chỉ cảnh báo**, không dừng.
- Sản phẩm không có trong index (thiếu ảnh) chỉ bị cảnh báo và không tìm được.

**Thứ tự xử lý của `search`:**
1. Chính sách màu: nếu truy vấn có màu không trùng màu nào đang lọc thì xóa từ màu đó trước khi mã hóa (`query_colors`, `dropped`). Nếu xóa xong truy vấn rỗng thì giữ nguyên.
2. Tách từ một lần (`qseg`), dùng cho cả hai giai đoạn. Truy vấn được pad đến `MAX_TEXT_LENGTH`, chạy fp32.
3. Điểm: truy vấn được tìm bằng FAISS `IndexFlatIP.search` trên toàn gallery. Chữ và ảnh cùng có: `(1-w)·z(T→I) + w·z(I→I)`; một loại: cosine thô. Không có cả hai: chế độ duyệt, thứ tự là hoán vị cố định (seed 0).
4. Lọc giá (khi có bộ lọc giá, sản phẩm giá 0 bị loại) rồi xếp hạng.
5. `facets` đếm màu trên `CANDIDATES = 200` ứng viên đầu, **trước** khi lọc màu.
6. Lọc màu (nhiều màu là phép OR) áp trên **toàn bộ danh sách đã xếp hạng**, sau đó mới cắt 200. Vì vậy số kết quả khi chọn một màu có thể lớn hơn số ở facet.
7. Rerank (nếu đủ điều kiện), sắp xếp giá, phân trang. `total` tối đa 200; chế độ duyệt không giới hạn.

**Giai đoạn 2 (ViMFR).** Bật khi `CE_ENABLED = True`; thiếu thư mục cross-encoder thì dừng. `CE_ENABLED = False` chạy một giai đoạn và cảnh báo. `CE_CHECKPOINT_DIR` tương đối được tính từ gốc dự án. Chỉ rerank khi truy vấn **thuần chữ**, `sort = rel`, `rerank = true`. Mặc định chấm `CE_TOP_K = 50` ứng viên đầu sau khi lọc giá và màu; có thể ghi đè bằng biến môi trường `CE_TOP_K` trước khi khởi động API. Hòa điểm giữ thứ tự dual-encoder; hạng K+1 đến 200 giữ nguyên. Trường `score` vẫn là điểm giai đoạn 1, điểm giai đoạn 2 ở `score_ce`. Bộ nhớ đệm theo (`qseg`, K sản phẩm đầu), `CE_CACHE_SIZE = 64`.

Đo chất lượng và độ trễ theo đúng `SearchEngine` với các K=10/20/30/50: `python -m data.annotation.benchmark_runs.run_serving_k_sweep`. Script dùng gallery Test khớp với qrels, xuất summary và từng query vào `results/`; `judged@10` cho biết độ phủ nhãn. Thời gian là của engine, không gồm HTTP/network, và không thay thế đo tải trên gallery production. Có thể chạy nhanh một smoke test bằng `--limit 10 --warmup 2`; hãy dùng cùng môi trường Python/CUDA dự định chạy API.

**Hàm khác.**
- Màu sản phẩm = màu từ trường `colors` ∪ màu trong tên (không dùng mô tả). Brand lấy từ `BRAND_FIELD` (mặc định `shop`).
- `parsed` (chip "Hệ thống hiểu") chỉ khớp danh sách `KEYWORDS` cố định, không ảnh hưởng kết quả tìm.
- `get(pid)`: thẻ sản phẩm kèm `description`, `sizes`.
- `similar(pid, k)`: cosine ảnh với ảnh, bỏ chính nó và sản phẩm có cosine ≥ `IDENTICAL_THR = 0,9995`.

**Khác với V8 (cần nêu khi báo cáo).** V8 rerank top-50 trên gallery test-only 1.449 sản phẩm; serving rerank top-50 trên gallery 14.470 sản phẩm và sau bộ lọc người dùng. Dual-encoder yếu hơn ở gallery full (T→I mức nhóm R@10 0,3444, mục 8.2), nên số benchmark của ViMFR không chuyển thẳng thành chất lượng API.

### 2.4 `src/serving/reranker.py`

`Reranker` nạp mô hình bằng `load_cross_encoder` của `src/models/cross_encoder.py`. Đầu vào là cặp (`qseg`, `text_seg` sản phẩm; engine dùng `text` hoặc `name` nếu thiếu), `max_length = 256`, lô 50, fp16 trên GPU, có khóa luồng. Trả điểm trong [0, 1] theo đúng thứ tự đầu vào. `info()` gồm tên checkpoint, `best_epoch`, `val_loss`, `max_length`, `fp16`.

### 2.5 `src/api/main.py` và `schemas.py`

Chạy: `uvicorn src.api.main:app --host 0.0.0.0 --port 8000`. Ứng dụng "ViMFD Fashion Retrieval API", version 3.0.0; engine nạp một lần trong `lifespan`; các endpoint là hàm `def` (chạy trong threadpool); CORS mở `*`; tài liệu tự sinh ở `/docs`.

| Endpoint | Nội dung |
|---|---|
| `GET /api/health` | `status`, `products`, `device`, `checkpoint`, `split_dir`, `index` (meta), `pipeline` |
| `POST /api/search` | `multipart/form-data`: `q`, `image`, `w` (0,5), `colors`, `price_min`, `price_max`, `sort` (`rel`), `page` (1), `page_size` (12), `rerank` (`true`) |
| `GET /api/products/{pid}` | `ProductOut`; không thấy: 404 |
| `GET /api/products/{pid}/similar` | `limit` mặc định 4, cắt về [1, 24]; không thấy: 404 |
| `/media`, `/` | Ảnh trong `IMAGE_DIR` và `frontend/`, nếu thư mục tồn tại |

- Lỗi đầu vào: `w` ngoài [0, 1], `page` < 1, `page_size` ngoài [1, 48], `sort` sai: 422. Ảnh không phải JPG/PNG/WEBP: 415; quá 5 MB: 413; không đọc được: 400.
- `SearchOut`: `items`, `total`, `browse`, `page`, `parsed`, `facets`, `query_colors`, `dropped`, `reranked`, `rerank_k`, `took_ms`.
- `Item`: `id`, `name`, `price`, `brand`, `category`, `image_url`, `url`, `source`, `colors`, `score`, `score_text`, `score_image`, `score_ce`. `ProductOut` thêm `description`, `sizes`.

### 2.6 `frontend/`

HTML, CSS và JS thuần (ES module), không cần bước build. Giao diện tiếng Việt, một trang, định tuyến bằng hash (trang chủ, `#results`, `#detail`).

| File | Vai trò |
|---|---|
| `index.html` | Ô tìm kiếm (chữ và ảnh), ba truy vấn mẫu, thanh ưu tiên, sắp xếp, hộp thoại bộ lọc và "Cách hoạt động", công tắc "Chế độ nghiên cứu" |
| `css/styles.css` | Giao diện sáng; bố cục đổi ở 768 px và 1100 px; ảnh nền `assets/bg.webp`; font tải từ Google Fonts |
| `js/state.js` | Trạng thái dùng chung; thanh giá 0 đến 2.000.000; `w` mặc định **55** |
| `js/api.js` | Gọi `/api/search`, `/api/products/{id}`, `/similar`; đổi `w` từ 0–100 sang 0–1; không gửi `page_size` và `rerank` (dùng mặc định 12 và `true`) |
| `js/ui.js` | Vẽ thẻ, trạng thái tải/rỗng/lỗi, trang chi tiết; giá 0 hiện "Liên hệ"; nhãn "Rất phù hợp" cho 4 thẻ đầu (theo cross-encoder nếu có rerank, không thì theo `score`) |
| `js/main.js` | Điều khiển: bỏ phản hồi cũ, "Xem thêm", debounce 300 ms cho thanh ưu tiên, kiểm ảnh phía client (loại, 5 MB), lọc giá và màu; xóa hết truy vấn thì về chế độ duyệt |

- Thanh ưu tiên chỉ hiện khi có cả chữ lẫn ảnh. Mặc định UI là `w = 0,55`, còn API là 0,5.
- Chế độ nghiên cứu hiện điểm chữ, ảnh, tổng và cross-encoder.
- Nút "Tìm tương tự" tìm lại bằng **tên sản phẩm** (truy vấn chữ); lưới "Sản phẩm tương tự" mới dùng endpoint `/similar` (theo ảnh).
- Đoạn "Vì sao ra kết quả này" được chọn theo quy tắc (điểm nào có mặt), không phải giải thích của mô hình.

## 3. Cấu trúc repository

Đường dẫn tính từ gốc dự án.

| Đường dẫn | Vai trò | Mục |
|---|---|---|
| `config.py`, `config.example.py` | Cấu hình dùng chung (đường dẫn, ảnh, text, kiến trúc, huấn luyện, đánh giá, checkpoint, index, nhóm `CE_*`; `CHECKPOINT_BEST = best_short_29112026.pt`). `config.py` không có trong clone: chép từ `config.example.py` (3.1); mọi script `make_*` và `src/*` import file này | 5 đến 7 |
| `requirements.txt` | Thư viện; còn lỗi và thiếu gói (mục 11, điểm 3) | 11 |
| `data/data_validation.py` | Kiểm định 7 nhóm (hợp đồng dữ liệu 11 mục, split 13, ảnh 21, rò rỉ theo ảnh 7, text 45, nhãn và cặp 7, retrieval 5; tổng 109). Tùy chọn: `--splits-dir`, `--manifest`, `--image-root` (mặc định `data/processed`), `--out-dir` (mặc định `data/validation`), `--image-size`, `--max-text-length`, `--tokenizer`, `--no-tokenizer`, `--near-hamming` (mặc định 4), `--batch-size` (mặc định 64), `--skip-images`, `--max-images N`, `--workers` (mặc định 8); thoát mã 1 nếu có FAIL | 4.3 |
| `data/dataset.py` | `ViMFDDataset`, `ShortQueryDataset`, `GroupBatchSampler`, `build_dataloaders`; text ngắn (`split_name_color`, `make_short_text`, `SHORT_VARIANTS`); `get_image_transform`, `load_jsonl`; smoke test `python data/dataset.py` | 4.2 |
| `data/splits/`, `data/processed/`, `data/validation/` | `train/val/test.jsonl`; `split.json` (14.470 mục `{split, group_id}`, 9.282 nhóm, không nhóm nào nằm ở hai split); `*_clean.jsonl` và ảnh; `validation_report.json` (109 mục: 107 PASS, 2 WARN; khóa `checks`, `details`, `flag_counts`); `validation_flags.csv` (3.630 dòng cờ, chín loại: 3.293 `text_chi_co_ten_va_mau`, 124 `text_seg_khong_co_tu_ghep`, 74 `ten_trung_split_truoc`, 54 `category_nghi_sai_theo_ten`, 29 `rac_ký_tự_ngoại_ngữ`, 26 `rac_SĐT`, 19 `san_pham_qua_nho_trong_anh`, 6 `rac_quảng_cáo/liên_hệ`, 5 `rac_emoji`) | 4 |
| `data/pipeline/crawl/`, `data/pipeline/processing/`, `data/data_validation.py` | Thu thập dữ liệu, chuẩn hóa theo nguồn, chia split và kiểm định | 4.2 |
| `src/models/` | `encoders.py`, `projection.py`, `model.py` (`ViMFRModel`, `load_state_dict_compat`), `loss.py`, `cross_encoder.py` (`CrossEncoder`, `load_cross_encoder`) | 5, 9.5 |
| `src/training/train.py` | Train và validate (cờ ở 6.1); ghi `loss_log.csv` (24 cột) và `run_meta.json`; cung cấp `AltImageDataset`, `load_group_map`, `apply_freeze_config` | 6, 9.12 |
| `src/training/evaluate.py`, `evaluation_metrics.py` | Đánh giá dual-encoder trên test, bootstrap theo nhóm (cờ ở 8.1). `evaluation_metrics.py` chỉ phục vụ `evaluate.py`; V11 và `evaluation/tables/` tự cài bootstrap và NDCG | 8 |
| `src/training/train_colab.ipynb`, `train_colab_CH3.ipynb` | Notebook train và đánh giá nhanh; notebook CH3 (Bảng 4.11) | 6.4, 9.12 |
| `src/indexing/build_index.py` | Build index ảnh (và text khi `--with-text`) cùng `product_image.meta.json` | 7 |
| `src/serving/{catalog,engine,reranker,text_utils}.py`, `src/api/{main,schemas}.py` | Serving hai giai đoạn và API | 2.1 đến 2.5 |
| `frontend/{index.html,css/styles.css,js/{state,api,ui,main}.js}` | Giao diện web | 2.6 |
| `data/annotation/{check_serving_parity,measure_api_latency}.py`, `data/annotation/parity_latency_colab.ipynb` | Kiểm giai đoạn 2 của serving khớp V8; đo độ trễ qua HTTP; notebook Colab T4 chạy cả hai | 10.2 |
| `data/annotation/pseudo_queries/` | `extract_product_attributes.py` (V3), `generate_pseudo_queries.py` (V4), `check_segmentation.py` (kiểm tra từ ghép) | 9.3, 9.4 |
| `data/annotation/seg_utils.py` | Bộ tách từ truy vấn dùng chung (VnCoreNLP) cho V4, V7, V8 và `check_serving_parity.py` | 9.4 |
| `data/annotation/benchmark_queries/{bad_products,make_seeds,queries_utils,attr_utils,build_queries,review_queries,lint_queries}.py` | V0, V1, gộp, kiểm định và lint truy vấn; `attr_utils.py` đã đóng băng, không dùng cho V3 | 9.2, 9.6 |
| `data/annotation/cross_encoder_training/` | `mine_hard_negatives.py` (V5), `train_cross_encoder.py` (V6) | 9.5 |
| `data/annotation/cross_encoder/` | `product_attrs.json`, `attr_dictionary.xlsx`, `pseudo_{train,val}.csv`, `ce_pairs_{train,val}.csv`; `ce_pairs_*_DRYRUN.csv` chỉ để thử luồng | 9.3 đến 9.5 |
| `data/annotation/vimfd_cross_encoder_colab.ipynb` | Notebook Colab V5/V6 | 9.5.3 |
| `data/annotation/benchmark_runs/{run_baselines,audit_translation_loss,run_vimfr}.py` | V7, V7b, V8 | 9.7 |
| `data/annotation/vimfd_benchmark_colab.ipynb` | Notebook Colab T4 chạy V7, V7b, V8 | 9.7 |
| `data/annotation/benchmark_analysis/compute_benchmark_metrics.py` | V11: NDCG, Recall, MRR (chặt và rộng), `judged@10`, bootstrap CI, bảng theo nhóm, `worst30.csv` | 9.10 |
| `data/annotation/benchmark_labeling/` | `labeling_utils.py` (hàm dùng chung, `label_from`), `freeze_systems.py`, `build_pool.py`, `make_batches.py`, `check_label_quality.py`, `build_qrels.py`, `build_guideline_tables.py` | 9.8, 9.9 |
| `data/annotation/benchmark/` | Dữ liệu: `queries_200{,_checked}.csv`, `seeds_{A,B}.xlsx`, `bad_products{.txt,_reasons.csv}`, `translations.csv`, `translation_audit.csv`, `frozen_systems.json`, `batches/`, `filled/`, `labels_long.csv`, `labels_final.csv`, `adjudication{,_todo}.csv`, `qrels_{graded,strict,broad}.txt`, `quality.txt`, `_private/` | 9.2, 9.6 đến 9.9 |
| `data/annotation/benchmark/guideline/` | `guideline_v1.md`, `guideline_v1_3.md` (bản dùng để gán), `analysis_plan.md`, `color_table.csv`, `type_hierarchy.csv` (66 loại, bản v1), `type_hierarchy_v1_3.csv` (74 loại) | 9.9 |
| `evaluation/tables/` | `build_table_4_8.py` (Bảng 4.8: NDCG@10 theo số thuộc tính (1, 2, ≥ 3) và toàn tập của tám hệ thống; đọc `metrics_by_group.csv`, `metrics_summary.csv`, ghi `table_4_8.csv` và `table_4_8.md`; dừng nếu thiếu nhóm, trùng nhóm hoặc tổng truy vấn ≠ 200), `vimfr_failure_analysis.py`, `pairwise_permutation_tests.py`, `condensed_list_metrics.py`, `k_sweep_summary.py`; chạy bằng đường dẫn file | 9.11.0, 9.11 |
| `evaluation/figures/` | `plot_training_curve.py`, `plot_system_comparison.py`, `plot_ndcg_by_num_attrs.py`, `plot_bm25_vs_vimfr_cases.py` | 9.11.5 |
| `evaluation/colab/k_sweep.ipynb` | Notebook khảo sát K1 trên T4 và CPU | 9.11.4 |
| `evaluation/README.md` | Ánh xạ bảng/hình ↔ script, tài nguyên đầu vào, lệnh chạy, lưu ý (biến thể chấm, pool bias, `worst30.csv`) | 9.11 |
| `make_train_colab_zip.py`, `make_train_ch3_colab_zip.py`, `make_cross_encoder_colab_zip.py`, `make_benchmark_colab_zip.py`, `make_k_sweep_colab_zip.py`, `make_parity_colab_zip.py` (gốc repo) | Đóng gói sáu zip để chạy trên Colab | 3.2 |
| `checkpoints/` | `best_short_29112026.pt` (epoch 16), `latest_short_29112026.pt` (epoch 21); `cross_encoder_best/` (epoch 5) và `cross_encoder_best_smoke/` (thử luồng); `configA_29112026/` (Cấu hình A); `A_s42/`, `B_s42/` chưa xác nhận (điểm 30) | 6, 9.5, 9.12 |
| `index/` | `product_image.index` (14.470 vector), `id_mapping_image.json`, `product_image.meta.json`; `index/experiments/{train,val}/` là index thử nghiệm V5 (đã xác nhận có trong cây local); `index/experiments/test/` do `run_vimfr.py` (V8) tạo khi chạy (`INDEX_DIR`), hiện chưa có local; đều không phải index serving | 7 |
| `results/` | `metrics.txt/.json`; `train_loss_log.csv` (log lần train B); `runs/` (tám `.run`), `runs_sample/` (thử 5 truy vấn, không báo cáo); `logs/`; `benchmark/` (bảng V11); `report/tables/`, `report/figures/` (Bảng 4.10, 4.12, 4.13; Hình 4.1 đến 4.4); `v8_k_sweep/{gpu_t4,cpu}/k_sweep_summary.csv`, `v8_k_sweep/k_sweep_table.csv` | 8 đến 10 |
| `vncorenlp/` | `VnCoreNLP-1.2.jar` và model tách từ (cần Java) | 4.2 |

### 3.1 Không nằm trong repo (theo `.gitignore`)

| Mục | Quy tắc | Hệ quả |
|---|---|---|
| `config.py` | `config.py` | Chép từ `config.example.py` |
| Checkpoint | `*.pt`, `*.pth`, `*.h5`, `*.pkl` | `best_short_*.pt`, `latest_*.pt`, `configA_29112026/best.pt` và `cross_encoder_best/linear_head.pt` không có trong clone |
| Trọng số cross-encoder | `checkpoints/cross_encoder_best/model.safetensors` và `cross_encoder_best_smoke/model.safetensors` | Phải lưu ở nơi khác (Drive); thiếu thì V8, API và các zip dừng |
| Ảnh | `data/**/images/` | 43.536 ảnh phải lấy từ nguồn ngoài repo |
| Log và tạm | `*.log`, `*.tmp`, `.ipynb_checkpoints`, `__pycache__/` | |

Không bị loại (cần cân nhắc): `*.zip` (zip đóng gói có thể bị commit nhầm), `ce_pairs_*_DRYRUN.csv`, `index/experiments/` (điểm 36).

### 3.2 Đóng gói Colab (zip)

Sáu script ở gốc repo đóng gói mã, dữ liệu và checkpoint thành zip để chạy trên Colab T4; chạy bằng đường dẫn file từ gốc dự án (`python make_<tên>_colab_zip.py`). Các mục 6.4, 9.5.3, 9.7, 9.11.4, 9.12 và 10.2 chỉ mô tả notebook hoặc quy trình dùng zip; nội dung gói, tùy chọn và điều kiện dừng nằm ở đây.

| Script | Zip | Notebook / bước dùng zip | Thư mục gốc trong zip | Nén |
|---|---|---|---|---|
| `make_train_colab_zip.py` | `vimfd-train.zip` (mặc định), `vimfd-train-code.zip` (`--no-images`), `vimfd-train-images.zip` (`--images-only`) | `train_colab.ipynb` (6.4) | `vimfd-train` (`--top-dir`, khớp `ROOT` trong notebook) | ảnh `ZIP_STORED`, phần còn lại `ZIP_DEFLATED` |
| `make_cross_encoder_colab_zip.py` | `vimfd-cross-encoder.zip` (tên notebook đọc) | `vimfd_cross_encoder_colab.ipynb`, V5 và V6 (9.5.3) | `vimfd-retrieval` | `ZIP_STORED` |
| `make_benchmark_colab_zip.py` | `vimfd-benchmark.zip` | `vimfd_benchmark_colab.ipynb`, V7, V7b, V8 (9.7) | chưa ghi | chưa ghi |
| `make_k_sweep_colab_zip.py` | `vimfd-k-sweep.zip` | `evaluation/colab/k_sweep.ipynb` (9.11.4) | `vimfd-k-sweep` | `ZIP_STORED` |
| `make_train_ch3_colab_zip.py` | `vimfd-train-ch3.zip` (đặt bằng `-o`; mặc định `vimfd-train.zip` **trùng tên** zip `full` ở dòng đầu) | `train_colab_CH3.ipynb` (9.12) | `vimfd-train` (`--top-dir`) | chưa ghi |
| `make_parity_colab_zip.py` | `vimfd-parity.zip` | `data/annotation/parity_latency_colab.ipynb`: `check_serving_parity.py` và API thật trên Colab T4 (10.2) | `vimfd-parity` | `ZIP_STORED` |

**Quy tắc chung**
- Mỗi lần đổi nguồn của gói (code, split, qrels, file truy vấn, `product_attrs.json`, `pseudo_*.csv`) phải tạo lại zip; nếu vừa tải zip mới trong cùng phiên Colab thì đặt cờ giải nén lại của notebook (ví dụ `FORCE_REEXTRACT = True` ở `train_colab.ipynb`).
- Quy tắc chọn ảnh đại diện không thống nhất giữa các script đóng gói (điểm 35).
- `.gitignore` không loại `*.zip` (3.1, điểm 36).

**`make_train_colab_zip.py`** (notebook: 6.4)
- Tùy chọn: `--no-images`, `--images-only`, `-o`, `--top-dir`, `--no-vncorenlp`, `--extra`.
- Gồm: `config.py`, `data/dataset.py`, `data/__init__.py`, toàn bộ `src/` (chỉ `.py/.json/.yaml/.yml/.txt`, bỏ file > 5 MB), `data/splits/*.jsonl` và `split.json`, ảnh mà ba file jsonl tham chiếu (bỏ tiền tố `images/` rồi nối `config.IMAGE_DIR`, đúng quy tắc mở file của `dataset.py`), và `vncorenlp/` nếu có jar (thiếu thì chỉ cảnh báo, notebook tự tải).
- Không gồm: `checkpoints/`, `index/`, `results/`, `*_clean.jsonl`.
- Dừng khi: thiếu một trong 9 file bắt buộc (config, dataset, model, encoders, projection, loss, train, catalog, text_utils) hoặc thiếu `train/val/test.jsonl` / `split.json`. Ảnh thiếu hoặc lệch đuôi chỉ in cảnh báo.

**`make_cross_encoder_colab_zip.py`** (notebook: 9.5.3)
- Gồm: `config.py`; `src/**/*.py`; mọi `.py` dưới `data/annotation/` (điều kiện loại `"benchmark" not in p.parts` chỉ loại thư mục tên đúng `benchmark`, vốn không có `.py`, nên `benchmark_runs/`, `benchmark_analysis/`, `benchmark_queries/`, `pseudo_queries/`, `cross_encoder_training/`, `seg_utils`, `attr_utils` đều được gói); `data/__init__.py`; **mọi file** trong `data/annotation/cross_encoder/` (kể cả `ce_pairs_*.csv` và `*_DRYRUN.csv`); `train.jsonl` và `val.jsonl` (không có test); checkpoint dual-encoder **luôn lấy từ `config.CHECKPOINT_BEST`** (tham số `--ckpt` được khai báo nhưng không được dùng, điểm 13); và **ảnh đại diện** train/val (V5 chỉ dùng ảnh đại diện).
- Không gồm: `data/dataset.py`, `vncorenlp/`. Notebook chỉ cài `faiss-cpu`, `openpyxl`, `scikit-learn`, nên nếu bật `RUN_V3_V4 = True` thì V4 (cần Java và VnCoreNLP qua `seg_utils`, 9.4) không chạy được trừ khi bổ sung (điểm 47).
- Lưu ý: tạo lại zip mỗi khi `product_attrs.json` hoặc `pseudo_*.csv` đổi (notebook mặc định không chạy lại V3/V4 mà dùng file trong zip); xóa `ce_pairs_*_DRYRUN.csv` trước khi đóng gói (điểm 12).

**`make_benchmark_colab_zip.py`** (notebook: 9.7)
- Tùy chọn: `--slim-ckpt`, `--ckpt`, `--out`. Danh sách file gói phải sửa tay sau khi đổi import.
- Cố ý không gói `translations.csv`, nên mỗi lần chạy Colab dịch mới (điểm 22).
- Chọn ảnh đại diện bằng cách sắp xếp rồi lấy phần tử đầu, không lọc `local_path` trước (điểm 35). Nội dung gói chi tiết chưa ghi trong tài liệu.

**`make_k_sweep_colab_zip.py`** (quy trình chạy: 9.11.4)
- Tùy chọn: `--slim-ckpt` (cần torch), `--ckpt`, `--out`.
- Gồm: `config.py`, `src/**`, `run_vimfr.py`, `k_sweep_summary.py`, `seg_utils.py`, `labeling_utils.py`, mọi module nội bộ được import (dò bằng `ast` đệ quy từ gốc, `data/` và `data/annotation/`), `qrels_graded.txt` (nhãn 0/1/2; broad và strict suy ra từ graded nên không gói `qrels_broad/strict.txt`), file truy vấn (`queries_200_checked.csv` nếu có, không thì `queries_200.csv`), `test.jsonl`, ảnh đại diện test, checkpoint dual-encoder (luôn đặt đúng đường dẫn `config.CHECKPOINT_BEST` vì `run_vimfr.py` chỉ đọc đường dẫn này), `cross_encoder_best/` và `k_sweep_manifest.json` (`de_checkpoint`, `v8_script`, `summary_script`, `queries_file`, `qrels_file`, `slim_ckpt`, `created_at`).
- Không gồm: `translations.csv`, `index/`, train/val, `vncorenlp/`.
- Dừng khi `run_vimfr.py` thiếu `--top-k` hoặc `--output-dir`.
- Lưu ý: zip lớn vì checkpoint 892 MB và nén `ZIP_STORED`; `--slim-ckpt` không làm nhẹ thêm vì checkpoint chỉ có trọng số (điểm 36). Tải lên Drive (mặc định `MyDrive/thesis/`); tạo lại khi qrels hoặc file truy vấn đổi.

**`make_train_ch3_colab_zip.py`** (notebook: 9.12.1)

```powershell
python make_train_ch3_colab_zip.py -o vimfd-train-ch3.zip   # code, splits, VnCoreNLP, ảnh (mặc định)
python make_train_ch3_colab_zip.py --no-images      # bỏ ảnh
python make_train_ch3_colab_zip.py --no-vncorenlp   # bỏ VnCoreNLP (notebook tự tải)
python make_train_ch3_colab_zip.py --with-eval      # thêm phần V8/V11 (CH3 hiện không dùng)
```

- Tùy chọn khác: `--top-dir` (mặc định `vimfd-train`, khớp `ROOT` trong notebook), `--extra`.
- Gồm (mặc định): `config.py`, `data/dataset.py`, `src/`, `data/splits/*`, VnCoreNLP, ảnh jsonl tham chiếu.
- Không gồm: checkpoint dual-encoder, `index/`, mọi file `.run` và metrics. Chỉ khi `--with-eval` mới gói thêm `run_vimfr.py`, `compute_benchmark_metrics.py`, `seg_utils.py`, `labeling_utils.py` (cùng module nội bộ chúng import), ba `qrels_*.txt`, file truy vấn, `cross_encoder_best/` và sáu `.run` baseline; không dùng cho CH3 vì V8 sẽ ghi đè run đã đóng băng.
- Dừng khi: thiếu file bắt buộc cho A; `train.py` chưa có `apply_freeze_config`; `config.py` lệch một trong 9 siêu tham số của lần train B (`BATCH_SIZE`, `LR_BACKBONE`, `LR_HEAD`, `WEIGHT_DECAY`, `WARMUP_EPOCHS`, `GRAD_CLIP_NORM`, `UNFREEZE_LAST_N`, `EMBED_DIM`, `MAX_TEXT_LENGTH`; `config.py` hiện tại khớp cả 9; notebook CH3 so 12 tham số, ba tham số thêm chưa ghi tên trong tài liệu, cần đối chiếu `EXPECT_B_HP`); ảnh thiếu hoặc lệch đuôi.
- Lưu ý: tên zip mặc định trùng zip `full` của `make_train_colab_zip.py` (điểm 30), nên dùng `-o` và đổi `ZIP_PATH` ở ô 3 của notebook.

**`make_parity_colab_zip.py`** (dùng: 10.2)
- Tùy chọn: `--no-vncorenlp`, `--no-images`, `--all-images`, `--out`. `--no-images` chỉ dùng khi chỉ chạy `check_serving_parity.py` (không chạy được API).
- Gồm: `config.py`, `src/**`, toàn bộ `frontend/` (kể cả `assets/`), `data/dataset.py`, `seg_utils.py`, `check_serving_parity.py`, `measure_api_latency.py`, `train/val/test.jsonl` và `split.json`, file truy vấn theo quy tắc `queries_path()` (`queries_200_checked.csv` nếu có; script in tên file đã chọn), `results/runs/vimfr.run` (in sha256; cảnh báo nếu khác `974c006e90a7` hoặc không đủ 10.000 dòng), checkpoint dual-encoder, `CE_CHECKPOINT_DIR`, ba file index, `vncorenlp/` và **ảnh đại diện** (mặc định; `--all-images` gói mọi ảnh mà ba file jsonl tham chiếu). Hàm tìm ảnh đã bỏ tiền tố `images/` rồi nối `IMAGE_DIR` và thử các đuôi `.jpg/.jpeg/.png/.webp` (điểm 35).
- Dừng khi: thiếu `linear_head.pt` trong `CE_CHECKPOINT_DIR`, thiếu jar trong `vncorenlp/`, hoặc fingerprint trong `product_image.meta.json` lệch checkpoint (chỉ đóng gói khi index khớp).
- Lưu ý: thông báo cảnh báo của script còn ghi "bản đóng băng 02/12/2026" (đúng là 01/12/2026 20:50, 9.8) và docstring đầu file còn nhắc `queries_200.csv`; sửa cho khớp. Ảnh thiếu chỉ in cảnh báo, không dừng.

## 4. Dữ liệu và chất lượng

### 4.1 Quy mô

**14.470 sản phẩm**, **43.536 ảnh** (≈3,01 ảnh/sản phẩm) từ ba nguồn: thương hiệu nội địa (aristino, johnhenry, henstore, icondenim), Tiki, Lazada. Kiểm định đọc đủ toàn bộ ảnh.

| Nguồn | Sản phẩm | Áo | Quần | Phụ kiện |
|---|---:|---:|---:|---:|
| local | 3.894 | 2.136 | 1.065 | 693 |
| tiki | 2.739 | 1.898 | 841 | 0 |
| lazada | 7.837 | 2.848 | 2.341 | 2.648 |
| **Tổng** | **14.470** | **6.882** | **4.247** | **3.341** |

Tiki không có `phụ kiện`. Split chia theo nhóm bằng union-find trên `text_group`, khóa "anh em" (nguồn, shop, tên bỏ SKU), URL ảnh và pHash ≤ 4 bit, theo 80/10/10 trong từng ô (nguồn, category):

| Split | Sản phẩm | Tỉ lệ | Ảnh | Ảnh/sản phẩm |
|---|---:|---:|---:|---:|
| train | 11.571 | 79,97% | 34.412 | 2,97 |
| val | 1.450 | 10,02% | 5.267 | 3,63 |
| test | 1.449 | 10,01% | 3.857 | 2,66 |
| **Tổng** | **14.470** | **100%** | **43.536** | **3,01** |

Lệch tỉ lệ lớn nhất so với 80/10/10 là 0,03 điểm %, lệch theo ô lớn nhất 0,2 điểm; mọi ô có ≥ 70 sản phẩm ở val và test (ví dụ local-phụ kiện 553/70/70; tiki-quần 672/85/84). Test gồm 391 local (27,0%), 274 tiki, 784 lazada; val 391 / 275 / 784. Mỗi record có các trường `id`, `name`, `url`, `source`, `shop`, `category`, `type`, `colors`, `sizes`, `price` (dict `current`, `original`, `currency`), `description`, `images` (mỗi ảnh có `url`, `position`, `alt`, `local_path`, `phash`), `text`, `text_seg`, `text_group`, `crawl_date`; không có trường chất liệu. Mô hình dùng `text_seg`. `split.json` có 7.384 nhóm ở train; tổng 9.282 nhóm khớp log huấn luyện (6.3).

### 4.2 Thu thập, chia tập và tiền xử lý

#### Thu thập và chuẩn bị dữ liệu

Mã nguồn pipeline được lưu trong repository, nhưng dữ liệu sản phẩm và ảnh thu thập không được phân phối kèm. Người chạy cần tự chuẩn bị dữ liệu đầu vào và tuân thủ điều khoản của từng nguồn.

| Nguồn/bước | Script chính | Mục đích |
|---|---|---|
| Tiki | `data/pipeline/crawl/tiki_crawl.py`, `data/pipeline/crawl/tiki_download_images.py` | Thu thập thông tin sản phẩm và tải ảnh |
| Lazada | `data/pipeline/crawl/lazada_listing_crawler.py`, `data/pipeline/crawl/lazada_pdp_crawler.py`, `data/pipeline/crawl/lazada_download_images.py` | Thu thập danh sách, thông tin chi tiết và ảnh sản phẩm |
| Thương hiệu nội địa | `data/pipeline/crawl/local_brand_crawl.py` | Thu thập dữ liệu từ các thương hiệu được cấu hình |
| Chuẩn hóa | `data/pipeline/processing/common.py`, `process_tiki.py`, `process_lazada.py`, `process_local.py` | Làm sạch dữ liệu theo nguồn, chuẩn hóa văn bản và ảnh |
| Chia tập | `data/pipeline/processing/build_splits.py` | Tạo các tập train/validation/test |
| Kiểm định | `data/data_validation.py` | Kiểm tra cấu trúc, ảnh, văn bản và nguy cơ rò rỉ giữa các tập |

Quy trình tổng quát:

1. Crawl dữ liệu sản phẩm và tải ảnh vào `data/raw/`.
2. Chạy script xử lý tương ứng với từng nguồn; dữ liệu đã chuẩn hóa được ghi vào `data/processed/`.
3. Chạy `data/pipeline/processing/build_splits.py` để tạo các tập trong `data/splits/`.
4. Chạy `data/data_validation.py` để kiểm định các tập.

Mặc định, bước chia tập dùng tỷ lệ train/validation/test là 80/10/10 và seed 42. Các sản phẩm liên quan được gom nhóm trước khi chia nhằm hạn chế sản phẩm trùng hoặc gần trùng xuất hiện ở nhiều tập.

#### Tiền xử lý theo mã nguồn

- **Ảnh.** Ảnh gallery đã được xuất thành ảnh vuông 224×224 RGB đệm nền trắng; kiểm định xác nhận cả 43.536 ảnh có file, đọc được, đúng 224×224, RGB, đuôi khớp định dạng. `dataset.py` chỉ resize (BICUBIC) + center-crop 224, chuẩn hóa bằng `IMAGE_MEAN`/`IMAGE_STD` của CLIP trong `config.py`. Val/test không augment; train thêm lật ngang và `ColorJitter` 0,1.
- **Ảnh đại diện.** Mỗi sản phẩm dùng đúng một ảnh ở mọi split: chọn theo quy tắc ở `catalog.py` (2.1); `train.py` và index dùng cùng quy tắc. Trong dữ liệu hiện tại không ảnh nào có `is_featured` (0/5.267 ảnh val, 0/3.857 ảnh test; train chưa đếm), nên ảnh đại diện là ảnh `position` nhỏ nhất. `local_path` luôn bắt đầu bằng `images/` (`dataset.py` bỏ tiền tố này rồi nối `IMAGE_DIR`), đuôi `.jpg` hoặc `.png`. Do train chỉ lấy ảnh đại diện nên hiện tượng ảnh tập trung ở sản phẩm nhiều ảnh (4.3) chỉ ảnh hưởng truy vấn ảnh phụ lúc đánh giá.
- **Văn bản.** `text_seg` (`MODEL_TEXT_FIELD`): tên, "màu ...", câu mô tả, chữ thường, tách từ bằng VnCoreNLP, chỉ 300 âm tiết đầu trước khi tách; PhoBERT cắt/đệm ở `MAX_TEXT_LENGTH = 256`. Thiếu `text_seg` hợp lệ hoặc ảnh đại diện làm `ViMFDDataset` báo lỗi và dừng, nhưng ở lúc lấy mẫu (`__getitem__`), không phải lúc khởi tạo (dữ liệu hiện tại không có trường hợp nào: val và test đều có `text_seg` và ảnh cho mọi sản phẩm). `ShortQueryDataset` thì bỏ qua sản phẩm có text rỗng.
- **Text ngắn.** Lúc train, với xác suất `SHORT_TEXT_PROB = 0,5`, text đầy đủ bị thay bằng một trong năm biến thể ngẫu nhiên (`name`, `name_color`, `head`, `head_color`, `head_color_mau`; ba biến thể `head*` giữ k từ đầu của tên với k ngẫu nhiên từ 2 đến 7, còn `name` và `name_color` giữ nguyên tên; màu lấy từ câu "màu ..." nằm trong hai câu đầu sau tên, chỉ giữ từ thuộc từ vựng màu cố định, tối đa 3 từ; thiếu màu thì dùng riêng tên). Lúc validate, `ShortQueryDataset` dùng ba biến thể tất định `name`, `head4` (4 từ đầu của tên), `head3_color` (3 từ đầu cộng màu) (`SHORT_VARIANTS`). Biến thể ngắn cắt từ `text_seg` nên không cần VnCoreNLP lúc train.
- **Lấy mẫu theo nhóm.** `GroupBatchSampler` bảo đảm mỗi batch tối đa một sản phẩm mỗi `group_id`: nhóm lớn hơn số batch mỗi epoch chỉ góp tối đa số batch đó sản phẩm (chọn ngẫu nhiên, khác nhau giữa epoch); số batch cố định (`len`) để scheduler biết tổng bước; batch dưới 2 phần tử bị bỏ khi duyệt, nên số bước thực tế có thể ít hơn `len`. Seed mặc định 42 cộng số lần đã duyệt (bộ đếm epoch nằm trong sampler, không do vòng lặp huấn luyện đặt). Không có `group_map` thì dùng `shuffle` + `drop_last`. `group_map` xây trong `train.py` từ `split.json`.

### 4.3 Chất lượng dữ liệu (107 PASS, 2 WARN, 0 FAIL trên 109 mục)

Hai cảnh báo cùng loại: ảnh trùng hệt với sản phẩm khác trong cùng split, ở val (20,55%) và test (16,15%).

- **Rò rỉ giữa split: không phát hiện (theo các khóa dùng để chia).** Theo id, `text_group`, URL ảnh, khóa anh em đều 0; ảnh gần trùng (pHash ≤ 4 bit) val→train và test→train+val đều 0,00%; pHash phủ 100% ảnh. Tên trùng split trước (sau bỏ số và dấu câu): 2,3% val, 2,8% test (74 sản phẩm: val 33, test 41), rò rỉ ngữ nghĩa nhẹ, chỉ cảnh báo. Lưu ý: split gộp nhóm bằng pHash ≤ 4 bit và `data_validation.py` kiểm bằng `--near-hamming` mặc định 4 (cùng ngưỡng), nên các số 0 ở đây là hệ quả của cách chia, không phải bằng chứng độc lập; chưa kiểm ở ngưỡng rộng hơn (điểm 41).
- **Ảnh trùng hệt trong cùng split:** val ≈ 298, test ≈ 234 sản phẩm; truy vấn ảnh có thể có nhiều đáp án đúng, ở mức sản phẩm chúng cho cùng điểm. Text trùng hệt thấp hơn: 1,10% val, 0,83% test.
- **Cụm anh em và trần R@1.** Tỉ lệ sản phẩm thuộc cụm anh em: 21,4% train, 17,0% val, 20,8% test. Nếu không phân biệt được sản phẩm trong cùng cụm, R@1 mức sản phẩm tối đa chỉ 0,833 / 0,877 / 0,841 (train/val/test). Nên đọc R@k mức nhóm cạnh mức sản phẩm.
- **Negative sai trong batch 64 (ước lượng từ kích cỡ cụm, không đo trên batch thật):** train 0,51 cặp (1,4% sản phẩm), val 1,39 (3,4%), test 2,04 (5,0%); ở train còn giảm nhờ `GroupBatchSampler`.
- **Ảnh.** Không thiếu file, lỗi đọc, sai định dạng/kích thước/RGB; ảnh trắng 0,00%; 19 sản phẩm có vùng sản phẩm < 10% khung (train 1, val 18). Mean/std RGB của bộ dữ liệu (0,660; 0,641; 0,636) / (0,333; 0,337; 0,339) khác CLIP (0,481; 0,458; 0,408 / 0,269; 0,261; 0,276) đang dùng vì ảnh đệm trắng; đổi thì phải train lại và build lại index (chưa thực hiện).
- **Mất cân bằng số ảnh.** Phần ảnh thuộc sản phẩm > 10 ảnh: 20,5% train, 34,6% val, 14,6% test, nên R@k theo ảnh của các split khó so trực tiếp. Truy vấn ảnh→ảnh (≥ 2 ảnh): 6.164 train, 806 val, 766 test (≈ 53%).
- **Văn bản.** Đo bằng tokenizer `vinai/phobert-base` thật:

| Split | p50 | p90 | p95 | p99 | max | Vượt 256 token |
|---|---:|---:|---:|---:|---:|---:|
| train | 118 | 152 | 160 | 174 | 253 | 0,00% |
| val | 114 | 151 | 159 | 170 | 223 | 0,00% |
| test | 110 | 153 | 160 | 173 | 234 | 0,00% |

Text luôn bắt đầu bằng tên, chữ thường, khớp `text` gốc. 124 sản phẩm (train 95, val 12, test 17) có text ≥ 8 từ nhưng `text_seg` không có từ ghép, dấu hiệu tách từ có thể không chạy trên số ít bản ghi. Rác còn sót đều thấp (train/val/test): số điện thoại 0,16/0,28/0,21%; emoji 0,03/0,00/0,07%; ký tự ngoại ngữ 0,23/0,07/0,07%; quảng cáo 0,05/0/0%; hướng dẫn giặt ủi 3,15/2,07/2,28%; mã sản phẩm 2,75/1,79/1,93%; HTML/URL/bảng cỡ 0%.
- **Văn bản nghèo thông tin.** 22,8% sản phẩm (3.293) chỉ có tên và màu: local 13, tiki 415, lazada 2.865; theo split train 2.509 (21,7%), val 397 (27,4%), test 387 (26,7%). Thêm 1.146 sản phẩm (7,9%) có trường màu nhưng text không chứa màu chuẩn hóa được (ví dụ "Ngẫu nhiên"), làm mất tín hiệu phân biệt giữa sản phẩm anh em. Mô tả rỗng (đếm từ jsonl): val 359/1.450, test 309/1.449 (khác định nghĩa "chỉ có tên và màu" ở trên).
- **Category.** Không category nào lệch trường `type` gốc; 54 sản phẩm nghi gắn sai theo tên (train 40, val 7, test 7), cần soát mắt trong `validation_flags.csv`.
- **Giá.** Kiểm định không có mục nào về giá. `price` là dict (`current`, `original`, `currency`); `price.current` bị `None` ở 19/1.450 sản phẩm val và 13/1.449 sản phẩm test (đếm trực tiếp từ jsonl; train chưa đếm), không giá trị nào ≤ 0 hay bằng sentinel 99999999 ở hai split này. `common.py` chỉ xóa sentinel 99999999 về rỗng; `engine.py` xử lý phòng thủ khi thiếu `price` (trả 0,0).

Việc còn lại của phần dữ liệu: mục 11, điểm 1 và 2.

## 5. Kiến trúc dual-encoder

| Nhánh | Backbone | Vector thô | Đầu ra |
|---|---|---:|---:|
| Ảnh | `openai/clip-vit-base-patch32` (`CLIPVisionModel`, `pooler_output`) | 768 | 256 |
| Văn bản | `vinai/phobert-base` (CLS của `last_hidden_state`) | 768 | 256 |

**Encoder (`encoders.py`).** Mỗi encoder đóng băng toàn bộ backbone (`_freeze_all`) rồi `_unfreeze_blocks` mở lại `UNFREEZE_LAST_N = 2` block cuối cùng với các layer-norm liên quan: nhánh ảnh mở `post_layernorm` (tự dò cấu trúc lồng `vision_model.*` hoặc phẳng tùy phiên bản `transformers`), nhánh văn bản mở layer-norm của `embeddings` (PhoBERT không có layer-norm riêng sau encoder). Hai encoder trả vector thô, chưa L2-normalize: `pooler_output` của CLIP (CLS đã qua `post_layernorm`) và CLS của PhoBERT.

**Projection và model (`projection.py`, `model.py`).** Mỗi nhánh có một `ProjectionHead` riêng, không chia sẻ trọng số: `Linear(768, 256)`, `LayerNorm`, `GELU`, `Dropout(0,1)`, `Linear(256, 256)`, rồi L2-normalize (bắt buộc vì InfoNCE coi tích vô hướng là cosine). `ViMFRModel` có `encode_image`, `encode_text` và `forward(pixel_values, input_ids, attention_mask)` trả `(image_embeds, text_embeds, logit_scale)`; model không tự tính loss. `logit_scale` là tham số học được lưu ở thang log; `forward` trả `exp` của nó, chặn trên ở `LOGIT_SCALE_MAX` (100). Lúc đầu `exp` ≈ 14,29 (log huấn luyện ghi `scale` 14,3 ở epoch 1; cuối lần chạy B là 17,2, chưa chạm trần).

**Nạp checkpoint.** `load_state_dict_compat(model, state_dict)` sửa lệch tên tham số `CLIPVisionModel` (lồng `vision_model.` hoặc phẳng) giữa các phiên bản `transformers`, nạp với `strict=False`, bỏ qua buffer `position_ids` và ném `RuntimeError` kèm 10 key đầu nếu còn key thiếu hoặc thừa.

**Loss (`loss.py`).** InfoNCE đối xứng: ma trận `scale * (ảnh @ text.T)` kích thước B×B, đường chéo là positive, lấy trung bình hai cross-entropy ảnh→text và text→ảnh. Mọi cặp còn lại trong batch là negative, nên hai sản phẩm cùng nhóm chung batch bị đẩy xa oan; `GroupBatchSampler` (4.2) tránh việc này lúc train.

**Đóng băng theo cấu hình.** `train.py --freeze-config`: **A** đóng băng toàn bộ backbone, chỉ train hai head và `logit_scale`; **B** (mặc định) như `encoders.py` dựng, không đụng `requires_grad`; **C** tinh chỉnh toàn bộ backbone. Số tham số cập nhật trên tổng 222.980.609: A 526.337 (0,24%), B 28.880.897 (12,95%) (9.12.2). Lần chạy ở mục 6 dùng B; so sánh A và B ở mục 9.12.

**Cross-encoder dùng chung (`cross_encoder.py`).** `CrossEncoder(model_name)` gồm `AutoModel` PhoBERT và `nn.Linear(768, 1)` trên `[CLS]` của `last_hidden_state`; `forward(input_ids, attention_mask, token_type_ids=None)` trả **điểm sigmoid ∈ [0, 1]** (`token_type_ids` được nhận nhưng không dùng). `load_cross_encoder(ckpt_dir, device)` đọc thư mục HuggingFace (`save_pretrained` và tokenizer) cùng `linear_head.pt` (khóa `linear_state_dict`, `best_epoch`, `val_loss`), dừng nếu thiếu `linear_head.pt`, trả `(model ở chế độ eval, tokenizer, dict head)`. Docstring ghi lớp này dùng chung cho thực nghiệm và serving. Đã đối chiếu mã: `reranker.py` dùng `load_cross_encoder` của file này, còn `run_vimfr.py` **không import** mà tự định nghĩa lại một lớp `CrossEncoder` cùng cấu trúc (`AutoModel` + `Linear(768, 1)` trên `[CLS]`, `forward` trả sigmoid, nạp `linear_head.pt`) (điểm 20). Vì `forward` đã qua sigmoid, bước huấn luyện bằng `BCEWithLogitsLoss` (9.5.2) cần logit riêng; chưa kiểm vì chưa đối chiếu `train_cross_encoder.py`.

## 6. Huấn luyện và checkpoint

### 6.1 Cấu hình và quy trình

`train.py` lấy mặc định từ `config.py`: batch 64, 30 epoch, LR backbone `1e-5`, LR head `1e-4`, weight decay 0,01, warmup 2 epoch rồi cosine, gradient clipping 1,0 (áp cho mọi tham số, sau `unscale_`), 2 worker, AMP FP16 khi có CUDA (kèm `GradScaler`, `cudnn.benchmark`). AdamW ba nhóm tham số: backbone đang mở, hai head (cùng LR head, weight decay 0,01) và `logit_scale` (LR head, không weight decay); nhóm rỗng (Cấu hình A) bị bỏ. Scheduler `LambdaLR` bước mỗi batch: warmup tuyến tính `min(WARMUP_EPOCHS × số bước mỗi epoch, tổng bước / 2)` rồi cosine về 0; với 154 bước/epoch và 30 epoch là warmup 308, tổng 4.620 bước. Tổng bước tính theo `num_epochs` khai báo, nên khi early stopping dừng sớm learning rate chưa giảm hết về 0. `logit_scale` được chặn trong [0, `log(LOGIT_SCALE_MAX)`] sau mỗi bước.

**Không có seed toàn cục** (không có `manual_seed`); chỉ `GroupBatchSampler` có seed (42 cộng số epoch). Train loader dùng `GroupBatchSampler` với `group_id` từ `split.json` qua `load_group_map` (bỏ qua nếu thiếu file hoặc `group_id` chỉ là tên split; `--no-group-sampler` tắt hẳn); chi tiết lấy mẫu: 4.2. Cờ dòng lệnh: `--batch-size`, `--epochs`, `--max-train-batches`, `--max-val-batches` (chạy thử), `--no-group-sampler`, `--patience`, `--select`, `--output-dir`, `--freeze-config`.

### 6.2 Validation và chọn checkpoint

Mỗi epoch `validate()` chạy trên val với gallery là ảnh đại diện của mọi sản phẩm val, đo ở mức sản phẩm (hòa điểm tính là thua, so bằng `==`) và mức nhóm (thành công nếu bất kỳ sản phẩm cùng `group_id` vào top-k): val loss; T→I với text đầy đủ; I→I với query là một ảnh phụ (`AltImageDataset`: ảnh có `position` nhỏ nhất sau ảnh đại diện, sản phẩm chỉ có một ảnh bị bỏ; 806 sản phẩm val); T→I với ba biến thể ngắn `name`, `head4`, `head3_color` (`ShortQueryDataset`, `SHORT_VARIANTS`) kèm tỉ lệ top-10 đúng danh mục (P@10). Mỗi epoch ghi một dòng 24 cột vào log: `epoch`, `train_loss`, `val_loss`, `logit_scale`, `t2i_{p,g}R{1,5,10}` (6 cột), `i2i_{p,g}R{1,5,10}` (6), `short_{name,head4,head3_color}_{gR10,catP10}` (6), `train_sec`, `val_sec`.

Checkpoint tốt nhất theo `--select`: `mix` (mặc định) = (T→I R@10 nhóm text đầy đủ + trung bình R@10 nhóm của ba biến thể ngắn) / 2; `t2i_group` = chỉ T→I đầy đủ; `avg` = trung bình T→I và I→I mức nhóm; `short` = chỉ text ngắn. `best` chỉ được ghi khi điểm **lớn hơn hẳn** điểm tốt nhất trước (bằng điểm thì giữ epoch sớm hơn). Early stopping `--patience 5` (0 = tắt). Chỉ dùng val, không dùng test.

Checkpoint lưu bốn khóa theo `CKPT_*_KEY` (state dict của model, `logit_scale`, epoch, val loss); bản `best` thêm `val_recall10`, **thực chất là điểm của tiêu chí `--select`** (0,6190 với `mix`), không phải Recall@10. `latest` bị ghi đè mỗi epoch. Mặc định ghi vào `CHECKPOINT_BEST`/`CHECKPOINT_LATEST` và `results/loss_log.csv` (đường dẫn tương đối theo thư mục chạy). Với `--output-dir` (phải rỗng): `best.pt`, `latest.pt`, `loss_log.csv`. `run_meta.json` luôn nằm cạnh file log (`freeze_config`, `n_trainable`, `n_total`, `select`, `epochs_run`, `best_epoch`, `best_score`, `train_sec_avg`, `val_sec_avg`); ghi ngay từ đầu và ghi lại đầy đủ khi vòng lặp kết thúc.

### 6.3 Kết quả lần chạy `short_29112026`

Colab T4 (`train_colab.ipynb`, `NUM_EPOCHS = 30`; file log: `results/train_loss_log.csv`): 154 batch/epoch, 9.282 nhóm cho 14.470 sản phẩm, 806 sản phẩm val có ảnh phụ làm query I→I. Loss epoch 1 là 4,148 (kỳ vọng `log(64) = 4,159`). Điểm `mix` cao nhất ở **epoch 16** (0,6190); 5 epoch sau không cải thiện nên dừng ở **epoch 21**. Mỗi epoch ≈ 99 giây train + 25 giây validate; vòng lặp thực tế 49,1 phút (tổng `train_sec + val_sec` 43,7 phút).

| Epoch | `train_loss` | `val_loss` | `logit_scale` | T→I nhóm Recall@10 (text đầy đủ) | T→I nhóm Recall@10 (text ngắn, TB 3) | `mix` | I→I nhóm Recall@10 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,1480 | 3,7640 | 14,3 | 0,1352 | 0,1333 | 0,1343 | 0,8896 |
| 4 | 2,0480 | 2,4789 | 14,7 | 0,5462 | 0,3600 | 0,4531 | 0,9119 |
| 8 | 1,4025 | 2,2649 | 15,5 | 0,6641 | 0,4738 | 0,5690 | 0,9206 |
| 12 | 1,0932 | 2,1960 | 16,2 | 0,6890 | 0,4952 | 0,5921 | 0,9169 |
| 16 (tốt nhất) | 0,9166 | 2,1563 | 16,8 | 0,7166 | 0,5214 | 0,6190 | 0,9206 |
| 21 | 0,8105 | 2,1619 | 17,2 | 0,7166 | 0,5175 | 0,6170 | 0,9144 |

Tại epoch 16, trên val: T→I text đầy đủ nhóm R@1/5/10 = 0,322 / 0,595 / 0,717, sản phẩm 0,126 / 0,370 / 0,515; I→I nhóm 0,701 / 0,881 / 0,921, sản phẩm 0,533 / 0,803 / 0,864; T→I ngắn nhóm R@10 là 0,670 (`name`), 0,466 (`head4`), 0,429 (`head3_color`), đúng danh mục P@10 0,967 / 0,952 / 0,945. I→I gần như phẳng từ epoch 1 vì CLIP ảnh đã tốt sẵn; cải thiện chủ yếu từ nhánh text. Số val bị ảnh hưởng bởi cụm anh em (4.3), không so trực tiếp với số test ở mục 8.

Checkpoint cuối: `checkpoints/best_short_29112026.pt` (epoch 16, trùng `config.CHECKPOINT_BEST`) và `latest_short_29112026.pt` (epoch 21). Số tham số cập nhật của Cấu hình B được đếm lại bằng `apply_freeze_config` ở notebook CH3 vì log lần B không in dòng `freeze_config` (số liệu: 9.12.2).

### 6.4 Notebook Colab và đóng gói

`train_colab.ipynb` (Colab T4, 21 ô) chạy theo thứ tự: gắn Drive; ô cấu hình (`ZIP_PATH`, `ROOT`, `IMAGES_ZIP_PATH`, `DRIVE_CKPT_DIR`, `RUN_NAME`, `NUM_EPOCHS`, `SHORT_TEXT_PROB`, `NUM_WORKERS`, `FORCE_REEXTRACT`, `SAVE_CKPT_TO_DRIVE`); giải nén zip vào `/content/vimfd-train`; cài `py_vncorenlp` (tải model nếu thiếu jar); ghi đè `config` (epoch, text ngắn, workers, `CHECKPOINT_DIR`, `CHECKPOINT_BEST`/`LATEST` thành `best_<RUN_NAME>.pt`/`latest_<RUN_NAME>.pt`) **trước** khi import `train.py` rồi import thử bốn module; kiểm tra dữ liệu (dừng nếu thiếu ảnh hoặc lệch đuôi; đo token bằng tokenizer thật trên **1.000 sản phẩm đầu của `train.jsonl`**, không phải mẫu ngẫu nhiên: p50 132, p90 150, p99 164, max 197, không có text > 256); gọi `train()` mặc định. Checkpoint ghi thẳng vào Drive khi `SAVE_CKPT_TO_DRIVE`, còn file log (tên trong repo: `results/train_loss_log.csv`) nằm trên máy Colab và **notebook không chép nó lên Drive**: phải tải về trước khi hết phiên. Sau đó là phần đánh giá nhanh (gallery full và test-only từ ảnh đại diện, T→I và I→I mức sản phẩm và nhóm, Color P@10 trên 435 query màu, chẩn đoán category P@10) và thử tìm kiếm trên 43.536 ảnh. Phần đánh giá trong notebook chỉ để quan sát: chạy fp16 (`autocast`), MRR không cắt ở top-10, hòa điểm so bằng tuyệt đối; số báo cáo chính lấy từ `evaluate.py` (mục 8).

Đóng gói zip cho notebook này (`make_train_colab_zip.py`): xem 3.2.

## 7. Chỉ mục và khả năng tái lập

### 7.1 `src/indexing/build_index.py`

- **Vào:** checkpoint (`--checkpoint`, mặc định `CHECKPOINT_BEST`), ba file split qua `catalog.load_products`, ảnh trong `IMAGE_DIR`.
- **Ra:** `FAISS_IMAGE_INDEX_FILE` (`IndexFlatIP`, ảnh đại diện, 256 chiều đã L2-normalize), `FAISS_IMAGE_MAPPING_FILE` (`{"0": "id", ...}`), file `.meta.json`. Với `--with-text` thêm `FAISS_INDEX_FILE` và `FAISS_MAPPING_FILE` (thí nghiệm, API không dùng, không có meta).
- **Lệnh:** `python -m src.indexing.build_index`; tùy chọn `--batch-size` (64), `--num-workers` (0 trên Windows, hệ khác tối đa 4), `--fp16`, `--with-text`, `--no-smoke-test`.
- **Hành vi:** sản phẩm thiếu hoặc hỏng ảnh bị bỏ qua kèm cảnh báo; không mã hóa được ảnh nào thì dừng. Index và mapping ghi qua `.tmp` rồi đổi tên; file meta ghi trực tiếp.
- **Độ chính xác:** mặc định fp32; engine cũng mã hóa truy vấn bằng fp32. `--fp16` làm vector lệch khoảng 1e-3 (theo docstring).
- **Smoke test:** mã hóa lại ảnh của một sản phẩm đã index, sản phẩm đó phải nằm trong top-5 với score > 0,99. Không đạt chỉ in cảnh báo, không dừng.

### 7.2 `index/`

`product_image.meta.json` gồm `checkpoint`, `fingerprint`, `split_dir`, `image_dir`, `n_products`, `n_indexed`, `image_size`, `image_mean`, `image_std`, `text_field`, `transform`, `built_at`.

Index hiện hành (số ghi nhận trước đó, chưa mở lại file index để kiểm): build từ `best_short_29112026.pt` (epoch 16, val loss 2,1563), fingerprint `0577536cbc278a14f0402225ab8b572b`, lúc 2026-11-29 02:59:01, **14.470** vector, cùng fingerprint với `metrics.txt`. `index/experiments/` là index thử nghiệm: `{train,val}` do V5 tạo, `test/` do V8 (`run_vimfr.py`) tạo khi chạy và hiện chưa có trong cây local (điểm 36).

Engine (2.3) và `evaluate.py` (8.1) so fingerprint với checkpoint và từ chối chạy nếu lệch (`ALLOW_STALE_INDEX` / `--allow-stale` để bỏ qua); khi thiếu meta, `evaluate.py` dừng còn engine chỉ cảnh báo. Phải build lại index sau khi đổi split, checkpoint hoặc transform.

## 8. Đánh giá dual-encoder: cơ chế và kết quả

`evaluate.py` (cùng `evaluation_metrics.py`) đánh giá checkpoint trên split `config.EVALUATION_SPLIT` (= `test`), ghi `results/metrics.txt` (bảng dễ chép) và `results/metrics.json` (file đã có được đổi tên thêm `.bak`). Bảng dưới lấy từ lần chạy 2026-11-29 03:07:30: checkpoint `best_short_29112026.pt`, fingerprint `0577536c...`, index build 2026-11-29 02:59:01, bootstrap 2.000 lần theo nhóm (seed 42).

### 8.1 Cơ chế đánh giá

Chạy từ gốc dự án: `python src/training/evaluate.py`; tùy chọn `--checkpoint` (mặc định `config.CHECKPOINT_BEST`), `--bootstrap` (mặc định 2.000, 0 = tắt CI), `--seed` (42), `--out-dir` (`results/`), `--num-workers` (giải mã ảnh phụ; mặc định 0 trên Windows, tối đa 4 nơi khác), `--allow-stale`. `evaluate.py` import `AltImageDataset` và `load_group_map` từ `train.py`.

- **Kiểm tra đầu vào.** So fingerprint sha256 của checkpoint với `product_image.meta.json` và dừng nếu lệch hoặc thiếu meta (`--allow-stale` bỏ qua, số khi đó không đáng tin). Checkpoint nạp bằng `torch.load(weights_only=True)` (lùi về `False` nếu lỗi) rồi `load_state_dict_compat`. Toàn bộ chạy **fp32**, không `autocast`.
- **Gallery.** Lấy từ `product_image.index` bằng `reconstruct_n` (chỉ dùng được với `IndexFlat*`): **full** = 14.470 sản phẩm (gần điều kiện API), **test-only** = 1.449 sản phẩm (so sánh kiểu paper). Hai gallery dùng chung một lần encode query.
- **T→I:** 1.449 query thuộc 948 nhóm: `text_seg` đầy đủ (`FullTextQueryDataset`) và ba biến thể ngắn `name`, `head4`, `head3_color`. Tokenize theo lô, xếp theo độ dài, `padding="longest"`, `max_length = MAX_TEXT_LENGTH`.
- **I→I:** 766 query thuộc 560 nhóm: một ảnh phụ cho mỗi sản phẩm test có ≥ 2 ảnh (≈ 53%), đúng `AltImageDataset` của `train.py` (bản `SafeAltImageDataset` đánh dấu ảnh hỏng, bỏ khỏi phép đo và đếm lại). Báo hai bản: tất cả query, và bỏ query có ảnh phụ trùng hệt ảnh đại diện (cosine với đúng sản phẩm ≥ `IDENTICAL_THR` = 0,9995; 2 query bị bỏ). Query không có trong gallery hoặc ảnh lỗi được đếm ở `skipped` (lần này đều 0).
- **Hạng.** Mức sản phẩm: hạng của đúng sản phẩm, điểm hòa tính là thua (`TIE_EPS` = 1e-6). Mức nhóm: mọi sản phẩm cùng `group_id` là đáp án, hạng = số sản phẩm khác nhóm có điểm ≥ điểm tốt nhất trong nhóm đúng.
- **Chỉ số** (`rank_metrics`, k = 10): Recall@1/5/10, MRR@10, NDCG@10; MRR và NDCG giới hạn trong top-10 (hạng ≥ 10 tính 0). Một đáp án nên NDCG@10 = `1/log2(hạng + 2)` với hạng 0-based.
- **CI 95%** (`cluster_bootstrap_mean_ci`): lấy mẫu có hoàn lại các **nhóm** của đáp án (query cùng nhóm không độc lập), trung bình = tổng giá trị / tổng số query của các nhóm được chọn, phân vị 2,5% và 97,5%, cùng seed cho mọi chỉ số.
- **Đầu ra.** `metrics.json`: `checkpoint`, `fingerprint`, `evaluated_at`, `split`, `bootstrap`, `seed` và `results[gallery][hướng]` gồm `gallery`, `skipped`, `n_identical` (chỉ I→I), `views` (`all`, `no_identical`) với `n_queries`, `n_groups`, `product` và `group` (mỗi chỉ số có `mean`, `ci95_low`, `ci95_high`).
- **`evaluation_metrics.py`** không đọc hay ghi file. Gồm `rank_metrics` và `cluster_bootstrap_mean_ci` (mặc định 2.000 lần); chỉ `evaluate.py` import module này. Các hàm `bootstrap_mean_ci`, `paired_bootstrap_difference` và `reciprocal_rank_at_k` không script nào gọi. Lấy mẫu theo khối (`_MAX_CHUNK_ELEMS` = 20.000.000 phần tử) để bộ nhớ không tăng theo số lần bootstrap × số query.

### 8.2 Gallery full (14.470 sản phẩm)

| Truy vấn | Mức | Recall@1 | Recall@5 | Recall@10 [CI 95%] | MRR@10 | NDCG@10 |
|---|---|---:|---:|---|---:|---:|
| T→I, text đầy đủ | nhóm | 0,0649 | 0,2436 | 0,3444 [0,2607 đến 0,4214] | 0,1403 | 0,1883 |
| | sản phẩm | 0,0166 | 0,0904 | 0,1608 [0,1387 đến 0,1862] | 0,0496 | 0,0752 |
| T→I, `name` | nhóm | 0,0573 | 0,1912 | 0,2850 [0,2071 đến 0,3561] | 0,1159 | 0,1555 |
| | sản phẩm | 0,0117 | 0,0635 | 0,1180 [0,0987 đến 0,1391] | 0,0367 | 0,0555 |
| T→I, `head4` | nhóm | 0,0566 | 0,1249 | 0,1829 [0,1110 đến 0,2604] | 0,0873 | 0,1093 |
| | sản phẩm | 0,0104 | 0,0352 | 0,0738 [0,0571 đến 0,0910] | 0,0243 | 0,0356 |
| T→I, `head3_color` | nhóm | 0,0386 | 0,0911 | 0,1284 [0,0675 đến 0,1947] | 0,0607 | 0,0763 |
| | sản phẩm | 0,0097 | 0,0359 | 0,0559 [0,0392 đến 0,0728] | 0,0209 | 0,0290 |
| I→I, tất cả (766 / 560) | nhóm | 0,5522 | 0,7441 | 0,8016 [0,7583 đến 0,8391] | 0,6300 | 0,6712 |
| | sản phẩm | 0,3916 | 0,6136 | 0,6919 [0,6002 đến 0,7672] | 0,4848 | 0,5343 |
| I→I, bỏ 2 query trùng hệt (764 / 558) | nhóm | 0,5510 | 0,7435 | 0,8010 [0,7577 đến 0,8420] | 0,6290 | 0,6703 |
| | sản phẩm | 0,3901 | 0,6126 | 0,6911 [0,5927 đến 0,7672] | 0,4834 | 0,5331 |

### 8.3 Gallery test-only (1.449 sản phẩm)

| Truy vấn | Mức | Recall@1 | Recall@5 | Recall@10 [CI 95%] | MRR@10 | NDCG@10 |
|---|---|---:|---:|---|---:|---:|
| T→I, text đầy đủ | nhóm | 0,3099 | 0,5935 | 0,7288 [0,6809 đến 0,7725] | 0,4335 | 0,5036 |
| | sản phẩm | 0,1215 | 0,3644 | 0,5452 [0,4968 đến 0,5924] | 0,2292 | 0,3028 |
| T→I, `name` | nhóm | 0,2836 | 0,5687 | 0,6832 [0,6282 đến 0,7323] | 0,4029 | 0,4697 |
| | sản phẩm | 0,0932 | 0,3257 | 0,4810 [0,4389 đến 0,5263] | 0,1917 | 0,2593 |
| T→I, `head4` | nhóm | 0,1498 | 0,3830 | 0,4886 [0,4060 đến 0,5624] | 0,2518 | 0,3081 |
| | sản phẩm | 0,0531 | 0,2008 | 0,3216 [0,2842 đến 0,3619] | 0,1184 | 0,1656 |
| T→I, `head3_color` | nhóm | 0,1394 | 0,3230 | 0,4679 [0,3877 đến 0,5393] | 0,2196 | 0,2774 |
| | sản phẩm | 0,0524 | 0,1946 | 0,3078 [0,2699 đến 0,3473] | 0,1126 | 0,1578 |
| I→I, tất cả (766 / 560) | nhóm | 0,7611 | 0,9008 | 0,9360 [0,9136 đến 0,9548] | 0,8211 | 0,8490 |
| | sản phẩm | 0,5535 | 0,7833 | 0,8538 [0,7574 đến 0,9244] | 0,6545 | 0,7025 |
| I→I, bỏ 2 query trùng hệt (764 / 558) | nhóm | 0,7605 | 0,9005 | 0,9359 [0,9144 đến 0,9556] | 0,8207 | 0,8486 |
| | sản phẩm | 0,5524 | 0,7827 | 0,8534 [0,7541 đến 0,9246] | 0,6536 | 0,7018 |

### 8.4 Cách đọc kết quả

- **Dùng mức nhóm làm số chính.** Mức nhóm cao hơn mức sản phẩm rõ ở T→I (text đầy đủ, R@10: 0,3444 so với 0,1608 ở full; 0,7288 so với 0,5452 ở test-only), vì nhiều sản phẩm có ảnh trùng hệt/gần trùng nên ở mức sản phẩm chúng cùng điểm và bị tính là thua dù đều là đáp án hợp lý.
- **Gallery full khó hơn nhiều test-only** (T→I text đầy đủ R@10 nhóm 0,3444 so với 0,7288; R@1 nhóm 0,0649 so với 0,3099). API tìm trên 14.470 sản phẩm nên số full sát điều kiện dùng; số test-only chỉ để so kiểu paper và phải nêu cỡ gallery 1.449.
- **Text ngắn giảm chất lượng.** Đầy đủ → `name` → `head4` → `head3_color`: R@10 nhóm 0,3444 → 0,2850 → 0,1829 → 0,1284 (full); 0,7288 → 0,6832 → 0,4886 → 0,4679 (test-only). `name` gần text đầy đủ (CI chồng nhau nhiều); `head4` và `head3_color` thấp hơn rõ, CI không chồng CI text đầy đủ ở test-only. Đây là so sánh CI riêng từng số, chưa phải kiểm định có cặp. Thêm màu (`head3_color`) không cho thấy lợi ích so với `head4` (CI chồng; hai biến thể cũng khác số từ giữ lại).
- **I→I cao hơn T→I nhiều** (full nhóm: R@1 0,5522, R@10 0,8016; test-only 0,7611 và 0,9360) nhưng không so trực tiếp được: tập query khác (766 so với 1.449) và query là ảnh khác của cùng trang sản phẩm. Chỉ 2/766 query bị loại vì trùng hệt, hai bản chênh ≤ 0,002.
- **CI rộng** (T→I nhóm thường ±0,04 đến ±0,09) vì 1.449 query chỉ thuộc 948 nhóm; chênh lệch nhỏ hơn khoảng đó giữa các biến thể không nên diễn giải.
- **Đối chiếu notebook.** Ô đánh giá của `train_colab.ipynb` sát bảng trên: các cột Recall@k lệch tối đa 0,0026 (I→I gallery full, nhóm R@1: 0,5496 so với 0,5522), phần lớn ≤ 0,0014 (ví dụ T→I full R@10 nhóm 0,3458 so với 0,3444). Chênh do notebook chạy fp16, so hòa điểm bằng tuyệt đối (`evaluate.py` dùng 1e-6) và môi trường; MRR của notebook không cắt ở top-10 nên không so được với MRR@10 (T→I full nhóm 0,1538 so với 0,1403). Notebook còn đo Color P@10 trên 435 query màu: 0,4451 (full) và 0,4324 (test-only); Category P@10 text đầy đủ 0,9870 / 0,9769, tên 0,9828 / 0,9747, bốn từ đầu 0,9673 / 0,9587 (full / test-only). Các số này dùng pipeline truy vấn khác nên không thay `metrics.txt`.
- **Giới hạn:** một checkpoint, một split; chưa tách theo nguồn/shop/danh mục; 309/1.449 sản phẩm test mô tả rỗng vẫn nằm trong query nhưng chưa phân tích riêng. Không so trực tiếp với mục 9.10 (200 truy vấn người viết, nhãn 0/1/2 theo pool). Quy ước báo cáo: mục 11, điểm 8.

## 9. Pipeline annotation, benchmark và cross-encoder (V0 đến V11)

`data/annotation/benchmark_queries/` là thư mục mã, `data/annotation/benchmark/` là thư mục dữ liệu. Thứ tự: V0, V1, viết truy vấn, gộp, kiểm định và lint; V3 đến V6 (cross-encoder); V7, V7b, V8; đóng băng hệ thống; gán nhãn, QC, qrels; V11. **Lưu ý đánh số:** dãy V0 đến V11 không liên tục: chưa có script hay mục nào mang số V2, V9, V10, và các bước gộp truy vấn, kiểm định, lint, đóng băng, pool, gán nhãn, QC, qrels chưa gắn số V (bảng 9.1). Khi viết báo cáo cần ghi rõ ánh xạ số V hoặc dùng tên bước.

### 9.1 Trạng thái từng bước

| Bước | Script | Trạng thái | Ghi chú |
|---|---|---|---|
| V0 | `bad_products.py` | Đã đối chiếu mã và số liệu | `bad_products.txt`: 309 sản phẩm (9.2) |
| V1 | `make_seeds.py` | Đã đối chiếu mã; số ứng viên chưa kiểm | Cần `log_seeds.md` (9.6) |
| (thủ công) | A, B viết truy vấn | Xong | `seeds_{A,B}.xlsx` |
| Gộp | `build_queries.py` | Xong | `queries_200.csv`, 200 dòng |
| Kiểm định | `review_queries.py` | Xong, không sửa truy vấn nào | `queries_200_checked.csv` |
| Lint | `lint_queries.py` | Cần chạy lại trên bản `_checked` | Chưa có số |
| V3, V4 | `extract_product_attributes.py`, `generate_pseudo_queries.py` | Đã đối chiếu | 9.3, 9.4 |
| V5, V6 | `mine_hard_negatives.py`, `train_cross_encoder.py` | Chạy 29/11; mã V6 chưa đối chiếu | 9.5 |
| V7, V7b, V8 | `benchmark_runs/*.py` | Đã đối chiếu mã; không chạy lại được (cần GPU, ảnh, checkpoint) | 9.7 |
| Đóng băng | `freeze_systems.py` | 01/12/2026 20:50:39 | `frozen_systems.json` (9.8) |
| Hướng dẫn gán nhãn | `build_guideline_tables.py` | Đã đối chiếu | `color_table.csv`, kiểm `type_hierarchy.csv` (9.9) |
| Pool, lô, QC, qrels | `build_pool.py`, `make_batches.py`, `check_label_quality.py`, `build_qrels.py` | Xong | 11.205 cặp có nhãn: pool 10.193 + 1.012 kiểm soát (9.8, 9.9) |
| V11 | `compute_benchmark_metrics.py` | Đã chạy lại 02/12/2026 trên qrels mới | 9.10 |
| CH3 | `train.py --freeze-config` | Huấn luyện A và B giữ nguyên; không đánh giá NDCG@10 cho A (quyết định 02/12/2026, 9.12.4), so A với B bằng Recall nhóm trên val | 9.12 |

### 9.2 V0: `bad_products.py`

**Vào:** `data/splits/{train,val,test}.jsonl`. **Ra:** `bad_products.txt` (mỗi dòng một `product_id` Test), `bad_products_reasons.csv` (`product_id, shop, reason`), log ở `results/logs/labeling.md`. **Chạy:** `python -m data.annotation.benchmark_queries.bad_products [--no-image-check]`.

- Kiểm split: kích thước kỳ vọng 11.571 / 1.450 / 1.449 (hằng `EXPECTED`, đổi split thì sửa tay), id lặp, giao id và `text_group` giữa các tập, đủ trường schema. Thoát mã 1 nếu lệch.
- Loại sản phẩm Test khi mô tả rỗng hoặc không có ảnh đại diện trên đĩa (`khong_co_images`, `khong_co_file_anh`). Tìm ảnh bằng `queries_utils.featured_image_path` (`is_featured`, rồi `position` nhỏ nhất; chi tiết ở 9.6).
- `--no-image-check` chỉ ghi `*.dryrun.*`, không đè file thật.
- **Kết quả:** `bad_products.txt` có 309/1.449 sản phẩm Test (lazada 257, tiki 49, icondenim 2, johnhenry 1), cùng số lượng với 309 sản phẩm mô tả rỗng đếm từ `test.jsonl` (4.3). Đã đối chiếu với `bad_products_reasons.csv`: 309 id duy nhất, trùng tập id với `bad_products.txt` (file đã sắp tăng dần); cả 309 dòng mang lý do `mo_ta_rong`, không dòng nào mang `khong_co_images` hay `khong_co_file_anh`; số theo shop khớp (lazada 257, tiki 49, icondenim 2, johnhenry 1). Vì 309 trùng số sản phẩm mô tả rỗng của Test, kiểm ảnh đại diện không loại thêm sản phẩm nào. Cả 200 hạt giống của `queries_200_checked.csv` đều nằm ngoài danh sách. Còn 1.140 sản phẩm Test làm ứng viên hạt giống và cặp kiểm soát (`make_seeds.py`, `build_pool.py` đều loại danh sách này).


### 9.3 V3: trích thuộc tính và từ điển đồng nghĩa

**Mã:** `data/annotation/pseudo_queries/extract_product_attributes.py`; chạy `python -m data.annotation.pseudo_queries.extract_product_attributes` từ gốc dự án. **Vào:** `train.jsonl`, `val.jsonl` (không đọc test). **Ra:** `cross_encoder/product_attrs.json` (id → `{LOAI, MAU, CHAT_LIEU, KIEU_DANG, PHONG_CACH}`, mỗi key là list), `cross_encoder/attr_dictionary.xlsx` (5 sheet), thống kê nối vào `results/logs/log_A.md` (đường dẫn còn đặt cứng trong script; xem ghi chú log ở 9.5.1). Bộ trích **độc lập** với `benchmark_queries/attr_utils.py` (đóng băng để `seeds_*.xlsx` tái lập được; `TYPE_MAP`, bảng màu, regex khác nhau có chủ đích, nên không sửa `attr_utils.py` khi chỉnh V3).

| Thuộc tính | Cách xác định | Giá trị chuẩn |
|---|---|---|
| `LOAI` | `TYPE_MAP` đổi type nguồn sang tên loại; bốn type lẫn lộn (`Quần`, `quan-dai-nam`, `Đồ bảo hộ & Suits`, `ao-vest-ao-khoac-nam`) tinh chỉnh theo `name` bằng `REFINE_RULES` (`USE_NAME_REFINEMENT`) | 51 loại (`type_hierarchy.csv` ở 9.9 có 66 loại và `type_map` có 75 type thô; chênh lệch nhiều khả năng do loại cha và loại sinh từ `REFINE_RULES`, chưa đối chiếu từng loại) |
| `MAU` | Làm sạch từng giá trị `colors` (bỏ "màu", mã số, đuôi `solid`/`wash`), đổi bằng `COLOR_MAP`; chỉ gán khi **mọi** giá trị map được và quy về cùng một màu | 18 màu |
| `CHAT_LIEU` | Dữ liệu không có trường `material`; regex có ranh giới từ: trong `name` nhận trực tiếp, trong `description` chỉ nhận sau cụm như "chất liệu", "chất vải", "làm từ"; chỉ gán khi đúng 1 giá trị | 11 |
| `KIEU_DANG` | Regex, gộp đồng nghĩa (`oversized` → `oversize`), ưu tiên `name`, chỉ áo/quần, đúng 1 giá trị | 11 |
| `PHONG_CACH` | Regex; từ thông dụng (công sở, thể thao, đường phố...) trong `description` chỉ nhận sau "phong cách", "style"...; che các cụm là tên loại ("giày thể thao") | 10 |

Màu gộp sắc độ về màu gốc (xám đậm, xám nhạt → `xám`); giá trị mơ hồ (`xanh`, `xanh đậm`) và màu hiếm không gán `MAU`. Với `SKIP_ATTR_IN_LOAI` bật, thuộc tính đã nằm trong tên loại bị bỏ (loại `quần kaki` không gán màu `kaki`), so khớp theo ranh giới từ.

**Bảng đồng nghĩa** (`SYNONYM_PAIRS`, `assert` ≤ 30 cặp): hiện **25 cặp** (6 kiểu dáng, 9 phong cách, 8 chất liệu, 2 màu), chờ người thứ hai duyệt (chưa ghi nhận ngày duyệt; V4, V5 và guideline V1, D1, P1 đã dùng bảng này nên cần ghi rõ phiên bản đã dùng); V4 và V5 đọc sheet `synonyms` (ba cột `value_norm`, `attr_type`, `synonym`). Sheet khác: `attr_dictionary` (50 dòng), `type_map` (75 type thô), `color_map` (108 cách viết đã map), `color_unmapped` (đầu bảng: `xanh` 388, `xanh đậm` 135, `mẫu` 126, `hình ảnh` 98, `apricot` 85, `xám đen` 79).

**Kết quả** (13.021 sản phẩm Train+Val):

| Thuộc tính | Số sản phẩm | Tỉ lệ | Đứng đầu |
|---|---:|---:|---|
| `MAU` | 2.267 | 17,4% | đen 836, trắng 292, xám 263, xanh navy 237, xanh dương 184 |
| `CHAT_LIEU` | 4.723 | 36,3% | cotton 1.425, da 1.185, polyester 514, jean 391, nỉ 311 |
| `KIEU_DANG` | 3.621 | 27,8% | regular fit 1.095, oversize 1.052, slim fit 693, straight fit 365, wide leg 195 |
| `PHONG_CACH` | 3.948 | 30,3% | thể thao 1.069, vintage 803, công sở 599, casual 599, basic 543 |

Cột "Đứng đầu" của `PHONG_CACH` đếm theo mọi giá trị; 666 sản phẩm có từ 2 phong cách trở lên (549 + 105 + 11 + 1), còn V4 chỉ lấy giá trị đầu của mỗi nhóm. **9.540 sản phẩm (73,3%)** có ≥ 1 thuộc tính ngoài loại nên dùng được để sinh truy vấn giả. Loại đứng đầu: `áo thun` 1.566, `áo sơ mi` 1.520, `quần short` 1.258, `quần jean` 974, `áo polo` 949. `Dép xỏ ngón` → `dép` (108) và `ao-lot` → `áo lót` (8) đã có trong `TYPE_MAP`; script cảnh báo nếu còn type chưa map.

### 9.4 V4: truy vấn giả, bộ tách từ và kiểm tra tách từ

**Mã:** `pseudo_queries/generate_pseudo_queries.py`, `pseudo_queries/check_segmentation.py` và `data/annotation/seg_utils.py`.

```powershell
python -m data.annotation.pseudo_queries.generate_pseudo_queries
python -m data.annotation.pseudo_queries.check_segmentation
```

**Vào:** `product_attrs.json`, sheet `synonyms` (phải duyệt trước), `train.jsonl`, `val.jsonl`. **Ra:** `pseudo_train.csv`, `pseudo_val.csv` (cột `pq_id`, `query_text` đã tách từ, `pos_id`, `attrs` JSON, `n_attrs`, `query_raw`), thống kê nối vào `results/logs/log_A.md`. Mỗi `pos_id` xuất hiện đúng một lần trong mỗi file. `seg_utils.py` nằm ở `data/annotation/seg_utils.py`, được import bằng `from data.annotation import seg_utils`. Cần Java và VnCoreNLP vì truy vấn qua `seg_utils`.

Quy trình mỗi sản phẩm (xáo seed 42): chọn số thuộc tính `n` theo trọng số 0,3 / 0,4 / 0,3 cho 1, 2, 3 (giới hạn bởi số thuộc tính có); chọn ngẫu nhiên `n` nhóm trong `MAU`, `CHAT_LIEU`, `KIEU_DANG`, `PHONG_CACH`; thay giá trị bằng đồng nghĩa với `P_SYNONYM = 0,3` (bỏ nếu đồng nghĩa đã nằm trong tên loại, tránh "thắt lưng da da"); xáo thứ tự với `P_SHUFFLE = 0,5`; chọn một trong năm mẫu câu `generic`, `mau`, `kd_pc`, `chat`, `pc_mau`. Mọi mẫu chứa **đủ** thuộc tính đã chọn (có `assert`). Chữ truy vấn trùng giữ tối đa `MAX_DUP = 3` (mỗi truy vấn gắn một sản phẩm dương khác nhau); gặp chữ đã đủ 3 thì rút lại tối đa `MAX_TRIES = 5` lần. RNG riêng mỗi sản phẩm (`seed 42 : split : id`) nên tái lập được và không thiên vị shop. Cuối script kiểm `pos_id` Train/Val không giao nhau và không chữ nào trùng quá 3 lần.

| | train | val |
|---|---:|---:|
| Truy vấn giả | 5.174 | 860 |
| Sản phẩm dùng được | 8.515 | 1.025 |
| Bỏ vì trùng chữ quá 3 lần | 3.341 | 165 |
| Chữ truy vấn khác nhau | 3.254 | 604 |
| `n_attrs` = 1 / 2 / 3 | 2.268 (44%) / 2.567 (50%) / 339 (7%) | 596 (69%) / 234 (27%) / 30 (3%) |
| Chữ xuất hiện 1 / 2 / 3 lần | 2.082 / 424 / 748 | 443 / 66 / 95 |
| Nhóm thuộc tính (chất liệu / phong cách / kiểu dáng / màu) | 2.452 / 2.401 / 1.936 / 1.630 | 413 / 352 / 246 / 143 |
| Truy vấn có từ ghép (`_`) | 3.051 (59,0%) | 472 (54,9%) |

Mẫu câu Train: generic + `pc_mau` 3.030, `chat` 1.105, `mau` 674, `kd_pc` 365; Val (ước lượng từ chữ truy vấn): `chat` 202, `mau` 64, `kd_pc` 35, 559 còn lại generic hoặc `pc_mau`. Val nghiêng về 1 thuộc tính vì sản phẩm Val ít thuộc tính hơn. Số truy vấn, `n_attrs`, phân bố số lần lặp và số truy vấn có từ ghép đã đối chiếu trực tiếp với `pseudo_train.csv` và `pseudo_val.csv`; số "sản phẩm dùng được" (9.540 = 8.515 + 1.025) khớp `product_attrs.json`; số "bỏ vì trùng" lấy từ log V4 (khớp 5.174 + 3.341 = 8.515 và 860 + 165 = 1.025). Lưu ý đọc loss/độ chính xác cross-encoder: 748 chữ Train dùng đủ 3 lần, tức 2.244/5.174 (43%) truy vấn có chữ trùng hai truy vấn khác trỏ tới sản phẩm dương khác.

**`seg_utils.py`.** `text_seg` tạo bằng VnCoreNLP; truy vấn tách bằng công cụ khác làm từ ghép lệch dạng ("áo_sơ_mi" so với "áo sơ_mi"), khiến TF-IDF/BM25 khớp sai và PhoBERT thấy truy vấn lệch phân phối. Mọi truy vấn của V4, V7, V8 qua `segment_text` (NFC, chữ thường, tách từ). Thứ tự thử, điều khiển bằng `VIMFD_SEGMENTER` (mặc định `auto`): (1) `src.serving.text_utils.preprocess_query`; (2) `py_vncorenlp` trực tiếp (cần Java và thư mục model qua `VNCORENLP_DIR` hoặc `config.VNCORENLP_DIR`). **Không tự lùi về underthesea** (chỉ khi `VIMFD_SEGMENTER=underthesea` hoặc `VIMFD_ALLOW_UNDERTHESEA=1`, kèm cảnh báo); không khởi tạo được thì dừng. Ngoại lệ có chủ đích duy nhất: `viclip_ot` ở V7.

**`check_segmentation.py`** lấy từ vựng `text_seg` của train/val/test, tách truy vấn bằng `seg_utils`, đếm tỉ lệ từ ghép của truy vấn có trong từ vựng (in thêm số của underthesea nếu cài). Mặc định đọc `queries_200.csv` (cột `query_text`), không thì dùng 12 câu mẫu; `--queries <file.csv>` chọn file khác (ví dụ `pseudo_train.csv`). Không cần GPU, không ghi file. Kết quả đã ghi (12 câu mẫu, tính theo số từ ghép khớp từ vựng: `seg_utils` 11/11, underthesea 10/13, mẫu số khác nhau vì mỗi công cụ tách ra số từ ghép khác nhau; cách đọc này suy từ log, chưa kiểm mã; từ vựng 18.951 token, 3.369 từ ghép; 3.876/3.876 từ ghép của `pseudo_train.csv` có trong từ vựng).

### 9.5 V5 và V6: âm khó và cross-encoder

#### 9.5.1 V5: khai thác âm khó

**Mã:** `cross_encoder_training/mine_hard_negatives.py`.

```powershell
python -m data.annotation.cross_encoder_training.mine_hard_negatives --dry-run   # thử luồng bằng TF-IDF, không cần GPU
python -m data.annotation.cross_encoder_training.mine_hard_negatives             # chạy thật (GPU)
```

Tùy chọn: `--strict-n1`, `--rebuild-index`, `--top-k N` (mặc định 50). **Vào:** `pseudo_*.csv`, `product_attrs.json`, `attr_dictionary.xlsx` (sheet `synonyms`, `color_map`), `train.jsonl`, `val.jsonl`, `config.CHECKPOINT_BEST` (chỉ đọc đường dẫn trong `config.py`, không đọc biến môi trường). **Ra:** `ce_pairs_train.csv`, `ce_pairs_val.csv` (cột `pq_id`, `query_text`, `product_id`, `doc_text`, `label`); index thử nghiệm `index/experiments/{train,val}/` (`product_image.index`, `id_mapping_image.json`, `ckpt_fingerprint.json`; không ghi đè index serving); thống kê nối vào `results/logs/log_A.md`. `--dry-run` ghi `ce_pairs_*_DRYRUN.csv`, không dùng để huấn luyện.

Thuật toán: dual-encoder mã hóa mỗi truy vấn giả (text) và tìm top-50 trong chỉ mục ảnh **của cùng split** (Train: 11.571 sản phẩm; Val: 1.450). Ứng viên qua bộ lọc âm giả rồi chọn ngẫu nhiên tối đa `N_NEG = 4` âm (RNG `seed 42 : pq_id`): mỗi truy vấn thành 1 cặp dương và tối đa 4 cặp âm; văn bản sản phẩm theo `MODEL_TEXT_FIELD`.

Bộ lọc âm giả (`Matcher`) loại ứng viên khi đồng thời (1) **cùng họ loại** với sản phẩm dương và (2) khớp **mọi** thuộc tính truy vấn (tính cả đồng nghĩa); cố ý lọc rộng: thà mất bớt âm khó hơn để âm giả lọt vào.
- "Cùng họ loại" (`same_family`): quan hệ bao hàm token (`áo khoác` ⊂ `áo khoác bomber`, `quần` ⊂ `quần jean`) hoặc tên một sản phẩm chứa nguyên cụm loại của sản phẩm kia; dùng chung cho bộ lọc và thống kê "cùng loại".
- Khớp thuộc tính dùng giá trị trong `product_attrs`, rồi giá trị chuẩn + đồng nghĩa (`synonyms`, `VARIANTS`) dò trong `name` và `description`; riêng màu chỉ dò trong `colors` thô và `name` (mô tả hay nhắc màu đồ phối kèm), nên sản phẩm nhiều màu chứa màu truy vấn không bao giờ làm âm.
- `--strict-n1` nới bộ lọc: loại thêm sản phẩm cùng loại khớp từ (`n_attrs` − 1) thuộc tính trở lên.
- Sản phẩm thiếu ảnh không vào chỉ mục (không nạp ảnh đen thay thế). Chỉ mục lưu kèm sha256 checkpoint; lần sau chỉ nạp lại khi fingerprint và danh sách sản phẩm khớp, nên đổi checkpoint không cần `--rebuild-index`.

Script in **20 cặp âm ngẫu nhiên** (seed 42, Train) để đọc bằng mắt. Dòng "Tự động: 20/20" chỉ chứng minh bộ lọc chạy đúng, không thay việc đọc mắt. **Đã kiểm thủ công 20/20 cặp âm thỏa điều kiện (không khớp thuộc tính truy vấn)**, nên không cần chạy lại với `--strict-n1`.

**Kết quả** (lần chạy thật cuối; `best_short_29112026.pt`, epoch 16, val loss 2,1563; chỉ mục Train 11.571 và Val 1.450 nạp lại vì khớp fingerprint, cả hai `ckpt_fingerprint.json` ghi sha256 `0577536c…5500` của `best_short_29112026.pt`; 35 giây; nguồn: `log_v5.md`, mục V5 cuối cùng):

| | train | val |
|---|---:|---:|
| Truy vấn giả đầu vào | 5.174 | 860 |
| Cặp dương / cặp âm | 5.171 / 20.660 | 860 / 3.440 |
| Tỉ lệ dương : âm | 1 : 3,995 | 1 : 4,000 |
| Tổng cặp (kích thước file) | 25.831 (16,1 MB) | 4.300 (2,7 MB) |
| Bỏ vì 0 âm | 3 | 0 |
| Truy vấn có < 4 âm | 15 (9 có 3, 3 có 2, 3 có 1) | 0 |
| Thiếu ảnh | 0 | 0 |
| Trung bình bị loại mỗi truy vấn (dương + âm giả) | 8,7 / 50 | 8,9 / 50 |
| Âm cùng họ loại với dương | 85% | 70% |
| Âm cùng họ loại và khớp n−1 thuộc tính | 61% | 58% |
| Sản phẩm khác nhau trong số âm | 5.239 | 1.040 |

**Ghi chú log.** Script V3, V4, V5 ghi vào `results/logs/log_A.md` (hằng số đặt cứng trong script). `log_v5.md` và `log_v6.md` là bản sao do notebook chép `results/logs`; cả hai chỉ chứa bốn khối V5 (hai lần dry-run, hai lần chạy thật; chỉ khối cuối là số hiện hành) và nội dung giống hệt nhau. Log huấn luyện V6 thật nằm ở `ce_train.md`. Xem điểm 11 ở mục 11.

Kiểm tra `ce_pairs_*.csv` (đã đo lại): không âm trùng sản phẩm dương, không cặp (truy vấn, sản phẩm) lặp, mỗi sản phẩm dương đúng một lần. `doc_text` trung vị 107 từ (Train, tối đa 202) và 106 từ (Val, tối đa 211).

#### 9.5.2 V6: huấn luyện cross-encoder

**Mã:** `cross_encoder_training/train_cross_encoder.py`.

```powershell
python -m data.annotation.cross_encoder_training.train_cross_encoder --smoke   # thử luồng, CPU được, ghi vào thư mục *_smoke
python -m data.annotation.cross_encoder_training.train_cross_encoder           # chạy thật, cần GPU
```

Tùy chọn: `--train-frac F` (seed 42), `--max-epochs N`, `--time-limit-hours H`, `--model-name`, `--allow-cpu`. Không có GPU mà không dùng `--smoke` hoặc `--allow-cpu` thì dừng (CPU mất nhiều chục giờ). **Vào:** `ce_pairs_train.csv`, `ce_pairs_val.csv`. **Ra:** `checkpoints/cross_encoder_best/` (PhoBERT `save_pretrained`, tokenizer, `linear_head.pt` chứa `linear_state_dict`, `best_epoch`, `val_loss`, `config`; V8 đọc đúng định dạng này) và `results/logs/ce_train.md` (ghi đè mỗi lần chạy).

`CrossEncoder` ghép cặp (truy vấn, văn bản sản phẩm) vào một chuỗi PhoBERT, lấy `[CLS]` của `last_hidden_state` qua `Linear(768, 1)`; `BCEWithLogitsLoss` (chi tiết này và cấu hình dưới đây lấy từ log, mã `train_cross_encoder.py` chưa đối chiếu nên chưa khớp với `forward` đã qua sigmoid ở mục 5). Cấu hình: `vinai/phobert-base`, `MAX_LEN = 256`, batch 32 (VRAM < 10 GB: batch 16, tích lũy gradient 2), AdamW LR PhoBERT `2e-5` / linear `1e-4`, weight decay 0,01, warmup tuyến tính 10% rồi cosine, clipping 1,0, FP16 khi có CUDA, tối đa 10 epoch, early stopping `PATIENCE = 3` theo val loss, trần 2,25 giờ (kiểm cả trong epoch; dừng trước nếu không đủ thời gian cho epoch kế). Seed 42 cho `random` và `torch`; dynamic padding; DataLoader không worker nên chạy được trên Windows. Checkpoint tốt nhất theo val loss.

Mỗi epoch đo trên Val: `val_loss`; `val_acc` (ngưỡng logit 0; mốc 0,80 nếu đoán toàn "âm" do tỉ lệ 1:4); `val_auc`; `val_top1` (tỉ lệ truy vấn mà cặp dương có điểm cao hơn cả bốn âm; ngẫu nhiên ≈ 0,20). Các số này đo trên truy vấn giả nên thường rất cao; chất lượng thật chỉ đo được trên 200 truy vấn benchmark.

**Kết quả** (Colab Tesla T4 15,6 GB; 25.831 cặp Train, 4.300 cặp Val; 808 bước/epoch, kế hoạch 10 epoch = 8.080 bước, warmup 808; ≈ 228 giây/epoch):

| Epoch | `train_loss` | `val_loss` | `val_acc` | `val_auc` | `val_top1` |
|---:|---:|---:|---:|---:|---:|
| 1 | 0,4276 | 0,2918 | 0,8949 | 0,9301 | 0,8081 |
| 2 | 0,1923 | 0,2160 | 0,9214 | 0,9687 | 0,8930 |
| 3 | 0,1162 | 0,1653 | 0,9516 | 0,9824 | 0,9337 |
| 4 | 0,0791 | 0,1608 | 0,9547 | 0,9871 | 0,9488 |
| **5 (tốt nhất)** | 0,0590 | **0,1572** | 0,9607 | 0,9859 | 0,9547 |
| 6 | 0,0405 | 0,1921 | 0,9623 | 0,9866 | 0,9547 |
| 7 | 0,0289 | 0,2036 | 0,9600 | 0,9862 | 0,9488 |
| 8 | 0,0203 | 0,2260 | 0,9600 | 0,9854 | 0,9453 |

Epoch tốt nhất **5**; val loss không cải thiện ở ba epoch liên tiếp (6 đến 8) nên dừng ở **epoch 8**, tổng 31,1 phút (chưa chạm trần 2,25 giờ); learning rate chưa giảm hết về 0 vì scheduler tính theo 10 epoch. Chọn theo val loss nên epoch 5 được giữ dù `val_acc` cao nhất ở epoch 6 (0,9623) và `val_auc` cao nhất ở epoch 4 (0,9871). Train loss tiếp tục giảm trong khi val loss tăng từ epoch 6: cross-encoder bắt đầu quá khớp truy vấn giả. Checkpoint gồm `model.safetensors` (540.015.464 byte; chưa kiểm lại), `linear_head.pt` (5.189 byte), `config.json` (RoBERTa, `vocab_size` 64.001, `max_position_embeddings` 258), `tokenizer_config.json` (`PhobertTokenizer`), `vocab.txt` (63.996 dòng), `bpe.codes` (64.000 dòng), `added_tokens.json` (`<mask>` = 64000). Smoke test (200 cặp Train, 100 Val, `MAX_LEN = 128`, 1 epoch, 0,2 phút) chỉ để thử luồng (val_acc 0,80, val_auc 0,5763, val_top1 0,25), ghi vào `cross_encoder_best_smoke/` và `ce_train_smoke.md`.

#### 9.5.3 Notebook Colab

Đóng gói zip `vimfd-cross-encoder.zip` bằng `make_cross_encoder_colab_zip.py`: xem 3.2.

`data/annotation/vimfd_cross_encoder_colab.ipynb` chạy: (1) gắn Drive, cấu hình `DRIVE_OUT = /content/drive/MyDrive/vimfd/outputs`, `RUN_V3_V4 = False`, `STRICT_N1 = False`, `V6_SMOKE = True`, `V6_TRAIN_FRAC = 1.0`; (2) giải nén `ZIP_PATH` (`/content/drive/MyDrive/thesis/vimfd-cross-encoder.zip`, `FORCE_REEXTRACT = True`) vào `/content/vimfd-retrieval`, kiểm GPU, cài `faiss-cpu`, `openpyxl`, `scikit-learn`; (3) kiểm môi trường trước V5 (in `config.CHECKPOINT_BEST`, kiểm sáu file đầu vào, thử tìm ảnh đại diện của 300 sản phẩm Train: 300/300); (4) V3/V4 chỉ khi `RUN_V3_V4 = True` (dừng giữa V3 và V4 để duyệt `synonyms`); (5) V5: `--dry-run` rồi chạy thật, sao `ce_pairs_*.csv` và log lên Drive; (6) V6: liên kết `cross_encoder_best` và `_smoke` vào Drive, chạy `--smoke` rồi chạy thật, sao log. Sau V6, tải `cross_encoder_best` về `checkpoints/cross_encoder_best` ở máy chính (V8 đọc từ đó). Giữ tab Colab mở suốt thời gian chạy.

### 9.6 Hạt giống, truy vấn và kiểm định

**Luồng:** `make_seeds.py` → A (Q001–Q100), B (Q101–Q200) điền `seeds_*.xlsx` → `build_queries.py` → `queries_200.csv` → `lint_queries.py` → `review_queries.py export/merge` → `queries_200_checked.csv`. `labeling_utils.queries_path()` ưu tiên bản `_checked` (mọi script từ V7 trở đi dùng hàm này; `benchmark_queries/queries_utils.py` có hàm cùng tên với cùng quy tắc: `queries_200_checked.csv` nếu tồn tại, không thì `queries_200.csv`).

**`make_seeds.py` (seed 42).**
- Ứng viên = Test trừ `bad_products.txt`; thuộc tính dò bằng `attr_utils.py` (đóng băng, cố ý không đồng bộ với `extract_product_attributes.py`).
- Hạt giống phải xác minh được bằng đúng những gì người gán thấy: tên, mô tả tối đa `ANNOT_DESC_LIMIT` = 3.000 ký tự, ảnh. Loại cần bằng chứng trong tên hoặc mô tả (`TYPE_ALIASES`), chất liệu cần có chữ. Có `--audit` để kiểm 200 truy vấn hiện có.
- Chỉ tiêu mỗi người (theo mã): 100 slot; `n_attrs` 35/35/30; áo/quần/phụ kiện 40/30/30; ≥ 30 nội địa; dự phòng 20% mỗi lớp. Bảng ô `CELLS` đặt trong mã, chưa đối chiếu lại với `seeds_meta.csv` (251 dòng; `seeds_A.xlsx` 126 dòng, `seeds_B.xlsx` 125 dòng; cột `reserve` có giá trị ở mọi dòng nên chưa tách được slot chính khỏi dự phòng).
- Ra thêm `_private/seeds_meta.csv`, `log_seeds.md`.
- Lệch mã: `ROOT = parents[2]` (sai một cấp, đúng nhờ fallback `Path(".")` khi chạy từ gốc); tự viết lại `featured_image_path`; docstring nhắc tên script đã đổi; `TYPE_ALIASES` ghi "tạm thời", nên đọc từ `guideline/type_hierarchy.csv`.

**`build_queries.py`.** Đọc sheet `seeds` của hai file (đổi `n_target` thành `n_attrs`), ghi `queries_200.csv`; `author` A = Q001–Q100, B = Q101–Q200; `is_overlap = 1` cho Q086–Q100 và Q186–Q200. Chỉ cảnh báo, không chặn.

**`review_queries.py`.** `export --round N` sinh `batches/query_check_r<N>_<A|B>.xlsx` (ảnh 160 px, mô tả cắt 800 ký tự); người kiểm điền `attrs_ok`, `extra_constraints`, `fixed_query_text`, `fixed_attrs_in_query`. Vòng 1 người kia kiểm cả 200 truy vấn, vòng 2 tác giả xác nhận bản sửa. `merge` kiểm lỗi trước khi ghi (thiếu truy vấn, sai người kiểm, 2–12 từ, khóa trong `VALID_ATTR_KEYS`), cập nhật `n_attrs`, in sha256. Nếu `query_text` đổi phải xóa `translations.csv` và chạy lại V7, V7b, V8 trước khi đóng băng.

**`lint_queries.py`.** 16 kiểm tra hình thức, chạy lúc import (không có `main`): cột bắt buộc, 200 dòng, `query_id`, 2–12 từ, không trùng, phân bố `n_attrs` (cảnh báo khi lệch > 8 so với 70/70/60), định dạng `attrs_in_query`, danh mục 80/60/60 ± 8, `seed_id`, không chép cụm 4 từ từ `name`, không thương hiệu, giá, size, khuyến mãi, mã, dải `is_overlap`, từ đồng nghĩa ≥ 30%, dạng "loại, màu, …" ≤ 40% (ước lượng).

**`queries_200_checked.csv`** (sha256 `651f4f229772…`, khớp `frozen_systems.json` và `labeling.md`; `queries_200.csv` sha256 `1c0234c1df3d…`; `query_text` giống nhau 200/200 giữa hai bản):

| Chỉ tiêu | Giá trị |
|---|---|
| Dòng | 200 (A 100, B 100); `is_overlap` = 30 |
| `n_attrs` 1 / 2 / 3+ | 64 / 73 / 63 (chỉ tiêu 70/70/60) |
| Áo / quần / phụ kiện | 80 / 60 / 60 |
| Hạt giống nội địa | 80/200 = 40% (johnhenry 45, aristino 17, henstore 13, icondenim 5); lazada 97, tiki 23 |
| `query_changed` | 0 ở cả 200 dòng; `query_text_v1`, `check_note` rỗng |
| `checked_by` | `B` cho truy vấn của A, `A` cho truy vấn của B (một lần merge, khớp `labeling.md`) |

Không có file `skipped_reason` nào còn giá trị: cột này rỗng ở cả 200 dòng của `seeds_A.xlsx` và `seeds_B.xlsx`.

**Việc còn mở:** `labeling.md` không có mục `lint_queries`, nên chưa có số lỗi, cảnh báo của lint trên bản `_checked` (điểm 26); `review_queries.py` tự định nghĩa lại `featured_image_path`, `load_products`, `VALID_ATTR_KEYS`, còn nhắc tên script đã đổi (`g1_check_queries200.py`) và dùng `x.get("position", 9999)` (lỗi nếu `position` là `None`).

**`queries_utils.py`** (đã đối chiếu; thư viện dùng chung của `benchmark_queries`, không chạy trực tiếp). `ROOT = parents[3]` là gốc dự án, đúng với vị trí `data/annotation/benchmark_queries/` (khác `make_seeds.py` dùng `parents[2]`), và được chèn vào `sys.path` để import `config` (đặt `config = None` nếu import lỗi). Hằng đường dẫn: `TEST_PATH`, `BENCH`, `PRIVATE`, `BATCH_DIR`, `FILLED_DIR`, `BAD_PATH`, `SRC_CSV` (`queries_200.csv`, bản gốc do `build_queries.py` ghi, `review_queries.py` chỉ đọc), `CHECKED_CSV`, `LOG_PATH` (`results/logs/labeling.md`, dùng chung với `benchmark_labeling`). `VALID_ATTR_KEYS` gồm màu, chất liệu, kiểu dáng, phong cách, nên một truy vấn có tối đa bốn thuộc tính, khớp `ask_1..ask_4` trong `guideline_v1.md`. Hàm: `load_jsonl`, `load_products` (`{id: product}` của Test), `queries_path()`, `read_queries` (đọc `utf-8-sig`, trả `(rows, fieldnames)`), `featured_image_path` và `log(title, body)` (nối một mục `## title` vào file log). `featured_image_path` sắp ảnh theo (`is_featured` trước, `position` nhỏ nhất, `position = None` tính 9999), lấy ảnh đầu, đổi `\` thành `/`, rồi thử lần lượt `lp`, `ROOT / lp`, và với `PROCESSED_DIR`, `IMAGE_DIR` của `config` thì thử `base / lp` và `base / lp.name`. Hệ quả cần biết: hàm không lọc ảnh có `local_path` trước khi sắp xếp, nên nếu ảnh đứng đầu thiếu `local_path` thì trả `None` dù ảnh khác có (cùng nhóm lỗi với điểm 35, khác `make_k_sweep_colab_zip.py`). Chú thích trong mã nói hai hàm này cùng quy tắc với `labeling_utils.image_paths` và `labeling_utils.queries_path`; vế `queries_path` đã khớp, vế `image_paths` chưa so lại.

### 9.7 V7, V7b, V8: baseline, kiểm tra dịch máy và ViMFR

#### 9.7.1 Phạm vi, mã nguồn, lệnh

200 truy vấn của `queries_200_checked.csv`, corpus 1.449 sản phẩm Test (không lọc `bad_products`), top-50 mỗi truy vấn.

| Bước | Mã | Chạy |
|---|---|---|
| V7 | `benchmark_runs/run_baselines.py` | `python -m data.annotation.benchmark_runs.run_baselines` |
| V7b | `benchmark_runs/audit_translation_loss.py` | `python -m data.annotation.benchmark_runs.audit_translation_loss` |
| V8 | `benchmark_runs/run_vimfr.py` | `python -m data.annotation.benchmark_runs.run_vimfr` |

Tùy chọn: `run_baselines` có `--only a,b`, `--sample5`, `--device`, `--viclip-seg`; `run_vimfr` có `--sample5`, `--rebuild-index`, `--top-k N` (mặc định 50), `--output-dir`; `audit_translation_loss` có `--queries`, `--translations`, `--out`, `--log`.

**Vào:** `queries_200_checked.csv` (qua `queries_path()`), `test.jsonl`, `config.py`; V8 thêm `config.CHECKPOINT_BEST` và `checkpoints/cross_encoder_best/`. **Ra:** tám file `results/runs/*.run`, `translations.csv`, `translation_audit.csv`, `results/logs/latency.csv`, `log_B.md` (V7, V7b); V8 nối mục "V8 — chạy dual-encoder và ViMFR" vào `log_A.md` trong thư mục `logs/` của lượt chạy (thiết bị, GPU, torch, `index.ntotal`, fp16, số truy vấn, độ trễ).

**Thứ tự:** `run_baselines --only clip_vi2en` (tạo `translations.csv`), `audit_translation_loss`, rồi các hệ thống còn lại. Không chạy V7 cùng lúc với V8 (V8 đo độ trễ).

**Import:** cả bốn script import `data.annotation.benchmark_labeling.labeling_utils` (9.9).

**Định dạng run:** `qid Q0 product_id rank score hệ_thống`. Tám file đã đối chiếu: mỗi file 10.000 dòng (200 × 50), rank 1–50 liền, không trùng sản phẩm trong một truy vấn, score không tăng. `freeze_systems.py` đã kiểm sản phẩm thuộc Test (9.8).

**Đóng gói Colab:** `make_benchmark_colab_zip.py` tạo `vimfd-benchmark.zip` (3.2).

#### 9.7.2 V7: sáu baseline

| Hệ thống | Run | Cách làm | Truy vấn | Phía sản phẩm |
|---|---|---|---|---|
| TF-IDF | `tfidf` | `TfidfVectorizer` (ngram 1–2, `sublinear_tf`), cosine | Tách từ `seg_utils` | `text_seg` |
| BM25 | `bm25` | `BM25Okapi(k1=1,2, b=0,75)` | Như trên | `text_seg` |
| CLIP gốc + dịch máy | `clip_vi2en` | `vinai/vinai-translate-vi2en` (beam 4) rồi `openai/clip-vit-base-patch32` | Bản dịch | Ảnh đại diện |
| Bi-encoder văn bản | `bienc_text` | `bkai-foundation-models/vietnamese-bi-encoder` | Tách từ `pyvi` | `text_seg` |
| FashionCLIP + dịch máy | `fashionclip_vi2en` | `patrickjohncyh/fashion-clip`, cùng bản dịch | Bản dịch | Ảnh đại diện |
| ViCLIP-OT | `viclip_ot` | `minhnguyent546/ViCLIP-OT` | Tiếng Việt gốc, không tách từ | Ảnh đại diện |

- Nếu chưa cài `pyvi`, `bienc_text` tự chuyển sang `seg_utils` và chỉ in cảnh báo: phải ghi vào log lần chạy.
- `translations.csv`: 200 dòng, `num_beams` 4, `transformers` 4.57.6.
- Lần chạy 01/12/2026 (13:35 đến 13:41; Colab T4, `device=cuda`, seed 42): `sklearn` 1.6.1, `transformers` 4.57.6, `sentence_transformers` 5.7.0, `timm` 1.0.31, torch `2.14.1+cu130` (ngoài khoảng `>=2.8,<2.10` của model card ViCLIP-OT). Commit: CLIP gốc `3d74acf9…`, FashionCLIP `7e3ba62c…`, ViCLIP-OT `5a4b5908…`. Thời gian mỗi baseline (giây): TF-IDF 1, BM25 1, CLIP dịch 24, bi-encoder 15, FashionCLIP 10, ViCLIP-OT 31. `bienc_text` dùng `pyvi` đúng hướng dẫn. Dòng `log_B.md` ghi `rank_bm25 không có` nhưng vẫn ghi `BM25Okapi(k1=1,2, b=0,75)`: chưa xác nhận cách BM25 được cài đặt (điểm 51). Mục `[SAMPLE 5 – không dùng]` trong `log_B.md` chỉ là lần thử.

#### 9.7.3 V7b: kiểm tra dịch máy

Kiểm bằng từ điển regex (không phải đánh giá của người). `mt_loss_flag = 1` khi có thuộc tính `lost` hoặc `mistranslated`, mất danh từ chính, hoặc còn chữ Việt. Script dừng nếu `translations.csv` thiếu `query_id` hoặc `query_vi` khác `query_text` (sau chuẩn hóa NFC, chữ thường).

**Kết quả** (200 truy vấn, 423 thuộc tính): `kept` 277, `partial` 5, `mistranslated` 4, `lost` 39, `unchecked` 98. Trên 325 thuộc tính đã kiểm: giữ 85,2%, gần nghĩa 1,5%, sai nghĩa 1,2%, mất 12,0%.
- Giữ đủ mọi thuộc tính: 96/200. Có cờ: 42/200 (41 do thuộc tính, 4 do danh từ chính, giao 3). Không truy vấn nào còn chữ Việt.
- Danh từ chính: giữ 189, mất 4 (Q001, Q023, Q155, Q182), không có luật 7 (Q048, Q112, Q119, Q150, Q160, Q175, Q186).
- Truy vấn có cờ theo nhóm: áo 23/80, quần 14/60, phụ kiện 5/60.

| Thuộc tính | Số thuộc tính trong truy vấn | Vấn đề đã ghi nhận |
|---|---:|---|
| màu | 128 | mất 26 (`đen` 11, `xám` 6, `trắng` 5), gần nghĩa 5 |
| kiểu dáng | 70 | mất 12 (`slim fit` 5, `regular` 4) |
| chất liệu | 160 | sai nghĩa 4 |
| phong cách | 65 | mất 1 |

**Trước khi dẫn số:** in danh sách giá trị chưa có trong `ATTR_RULES` để giải thích 98 `unchecked` (suy đoán phần lớn là chất liệu), và đọc bằng mắt các dòng có cờ. Tỉ lệ mất kiểu dáng là cận trên vì từ điển chưa phủ hết cách diễn đạt.

#### 9.7.4 V8: dual-encoder và ViMFR

- Truy vấn chuẩn hóa và tách từ bằng `seg_utils`; top-50 trong chỉ mục ảnh Test (`index/experiments/test/`, sản phẩm thiếu ảnh không vào chỉ mục).
- Dual-encoder nạp chỉ từ `config.CHECKPOINT_BEST`; cross-encoder từ `checkpoints/cross_encoder_best/`.
- `dual_encoder.run` giữ thứ tự FAISS; `vimfr.run` sắp lại đúng 50 ứng viên theo điểm cross-encoder, không trộn điểm. Hòa điểm giữ thứ tự dual-encoder (xác nhận từ mã: `sorted` ổn định; thứ hạng được quyết định trước khi điểm làm tròn 6 chữ số khi ghi file).
- Độ trễ đo từng truy vấn, bỏ 5 truy vấn đầu (`WARMUP_N = 5`). Lần chạy 01/12/2026 13:43 (`log_A.md`, Tesla T4 15,6 GB, fp16, chỉ mục Test 1.449/1.449, thiếu ảnh 0, thứ tự giữ nguyên sau rerank 0/200): trung vị 148,8 ms, P95 191,3 ms (mã hóa 15,3 ms, FAISS 0,23 ms, rerank 133,2 ms).
- **Hòa điểm nhiều:** trong `vimfr.run`, 4.744/9.800 cặp liền kề (48,4%) cùng điểm ở 6 chữ số thập phân (sigmoid của logit fp16), nên một phần thứ hạng do dual-encoder quyết định. Cân nhắc tính điểm ở fp32 (khi đó phải chạy lại V8 và đóng băng lại).
- **Đã đối chiếu `run_vimfr.py`:** (1) chỉ mục Test luôn ở `index/experiments/test/` (không theo `--output-dir`, dùng chung cho `--sample5` và mọi K1), tạo khi chạy; nạp lại chỉ khi sha256 checkpoint (`ckpt_fingerprint.json`) và danh sách `id_mapping_image.json` khớp, không thì mã hóa lại. (2) Sản phẩm Test thiếu ảnh bị loại khỏi chỉ mục; `index.ntotal` ghi trong `log_A.md`. (3) Mã hóa truy vấn, ảnh và cross-encoder đều chạy `autocast` fp16 trên GPU, `padding=True` (theo độ dài truy vấn); serving chạy fp32 và pad đến 256: giai đoạn 1 chưa kiểm khớp (điểm 31b). (4) Cặp (truy vấn, sản phẩm) vào cross-encoder với `truncation=True`, `max_length = 256` (điểm 42). (5) `featured_image_path` sắp xếp không lọc `local_path` và thử `local_path`, `ROOT/local_path`, `PROCESSED_DIR/local_path` (điểm 35). (6) Docstring ghi đầu vào `queries_200.csv` nhưng mã dùng `U.queries_path()` (bản `_checked`).

#### 9.7.5 Hành vi của run

Tám run hiện hành tạo ngày **01/12/2026** (V7 13:35 đến 13:41, V7b 13:40, V8 13:43 theo `log_A.md`, `log_B.md`) và đóng băng lúc 20:50 cùng ngày (9.8). Hash tám run khớp `frozen_systems.json`.

Hành vi của **run 01/12** (mô tả, không phải chất lượng):

| Hệ thống | Sản phẩm khác nhau (200 top-50) | Khác nhau ở top-1 | Xuất hiện nhiều nhất (top-50 / top-10) |
|---|---:|---:|---:|
| TF-IDF | 1.286 | 136 | 47 / 25 |
| BM25 | 1.317 | 158 | 31 / 12 |
| CLIP gốc + dịch máy | 1.312 | 135 | 30 / 14 |
| Bi-encoder văn bản | 1.165 | 121 | 55 / 28 |
| FashionCLIP + dịch máy | 1.356 | 160 | 44 / 9 |
| ViCLIP-OT | 792 | 74 | 126 / 70 |
| Dual-encoder | 1.301 | 124 | 31 / 15 |
| ViMFR | 1.301 | 158 | 31 / 12 |

- Dual-encoder và ViMFR cùng tập ứng viên ở 200/200 truy vấn; không truy vấn nào giữ nguyên thứ tự; trung bình 2,13/10 sản phẩm top-10 trùng nhau; top-1 trùng 5/200.
- ViCLIP-OT tập trung bất thường (điểm 21).
- Top-50 Dual-encoder: lazada 6.196/10.000 (61,96%; corpus Test 54,1%), johnhenry 1.389, tiki 1.237, aristino 785, icondenim 226, henstore 167.

### 9.8 Đóng băng hệ thống và pool

`frozen_systems.json` (đóng băng 2026-12-01T20:50:39) khóa sha256 của: `queries_200_checked.csv` (`651f4f229772…`), `test.jsonl` (`597207a41a65…`), `best_short_29112026.pt` (`0577536cbc27…5500`), `cross_encoder_best/` (`model.safetensors` `d2bffd6cf25e…`, `linear_head.pt` `dea670e92d4d…`, `config.json` `4020096ba311…`) và tám run, mỗi run 200 truy vấn, depth 50, 10.000 dòng, đều `report = true`. `vimfr` phụ thuộc `dual_encoder` và `cross_encoder`; `tfidf` và `bm25` có `depends_on` rỗng.

| Hệ thống (run) | sha256 (12 ký tự đầu) | Hệ thống (run) | sha256 |
|---|---|---|---|
| TF-IDF (`tfidf`) | `12c581d4e350` | FashionCLIP + dịch máy (`fashionclip_vi2en`) | `f36f047a46fb` |
| BM25 (`bm25`) | `ba80bf0fc551` | ViCLIP-OT (`viclip_ot`) | `2fdae8ee5014` |
| CLIP gốc + dịch máy (`clip_vi2en`) | `b062e8fe2603` | Dual-encoder (`dual_encoder`) | `4fd4c66797b9` |
| Bi-encoder văn bản (`bienc_text`) | `b2e38e5b6ce8` | ViMFR (`vimfr`) | `974c006e90a7` |

Đã kiểm trên file: hash tám file `.run` đang có trùng bảng trên; `judged@10` tính trên `qrels_graded.txt` bằng **1,0000** ở cả tám hệ thống (pool lập từ đúng bộ run này). Thời điểm chạy `build_pool.py` không ghi trong log; `labeling.md` chỉ cho thấy thứ tự freeze, rồi pool, rồi lô.

**`freeze_systems.py`** (`python -m data.annotation.benchmark_labeling.freeze_systems [--verify|--force]`):
- Kiểm từng run: đủ truy vấn, hạng liên tục từ 1, điểm không tăng, không trùng sản phẩm, sản phẩm thuộc Test, độ sâu đều và ≥ 10. Có lỗi thì không ghi.
- Chỉ ghi sha256, không khóa file: chạy lại V7, V8 sẽ ghi đè run mà không báo. `--verify` so trạng thái đĩa với JSON và thoát mã 1 nếu lệch.
- Ghi đè JSON đã có cần `--force`. Tùy chọn khác: `--extra`, `--only`, `--de-ckpt`, `--ce-dir`.
- Đường dẫn run trong JSON lưu kiểu Windows (`results\\runs\\...`); `build_pool.py` nối `ROOT / path` nên chưa chắc chạy được trên Linux (chưa thử). Docstring còn nhắc `check_queries.py` và đọc `queries_200.csv`, trong khi mã dùng bản `_checked` nếu có.

**`build_pool.py`** (`python -m data.annotation.benchmark_labeling.build_pool [--depth 10] [--force]`). Vào: `frozen_systems.json` (kiểm sha256 truy vấn và run, lệch thì dừng), các `.run` có `report = true`, `queries_200_checked.csv`, `test.jsonl`, `bad_products.txt`. Ra: `_private/pool_sources.csv` (lộ nguồn từng cặp, không đưa cho người gán). Mỗi truy vấn gồm `pool` (hợp top-10 của tám hệ thống), `ctrl_pos` (hạt giống, nếu chưa có trong pool), `ctrl_miss` (3 sản phẩm ngẫu nhiên cùng danh mục), `ctrl_neg` (2 sản phẩm khác danh mục). Cặp kiểm soát chỉ lấy từ sản phẩm Test không thuộc `bad_products.txt`. RNG riêng mỗi truy vấn (`seed 42 : query_id`); thứ tự cặp xáo rồi đánh `pair_id = <query_id>-NN`.

| Pool (`pool_sources.csv`) | Số |
|---|---:|
| Tổng cặp | 11.205 |
| `pool` / `ctrl_miss` / `ctrl_neg` / `ctrl_pos` | 10.193 / 600 / 400 / 12 |
| Số cặp mỗi truy vấn | min 32, trung bình 56,0 (= 11.205/200, gồm cặp kiểm soát), max 75; riêng loại `pool` trung bình 50,97 (= 10.193/200). Chưa rõ min và max có tính cặp kiểm soát hay không (kiểm lại từ `pool_sources.csv`) |
| Hạt giống đã nằm trong top-10 của ít nhất một hệ thống | 188/200 |

### 9.9 Gán nhãn, kiểm soát chất lượng và qrels

**Hướng dẫn gán nhãn (tóm tắt).** Nhãn gán theo từng thuộc tính (`LOAI`, `MAU`, `CHAT_LIEU`, `KIEU_DANG`, `PHONG_CACH`; giá trị `M`/`X`/`K`) rồi `labeling_utils.label_from` suy ra nhãn cặp: có `M` ở loại hoặc thuộc tính thì 0; loại `K` và mọi thuộc tính `K` thì 2; còn lại 1. Bản dùng để gán là `guideline_v1_3.md` (sha256 `258357453d67`; bản đầu `guideline_v1.md` `b56ee3b1fc03`), kèm `type_hierarchy_v1_3.csv` (74 loại; `type_hierarchy.csv` 66 loại là bản v1), `color_table.csv` (18 màu, 10 họ) và `analysis_plan.md` (`76cdd0dd83af`). Hướng dẫn được sửa từ v1 lên v1.3 trong lúc gán (kèm gán lại một phần nhãn); file v1.3 vẫn ghi "bản nháp, chưa khóa" và không có ngày khóa (điểm 52).

**`make_batches.py`** (`python -m data.annotation.benchmark_labeling.make_batches [--roles ...] [--queries-per-batch 10] [--overlap 50] [--regrade-frac 0.08] [--force]`). Ra: `batches/batch_<A|B>_<primary|second|regrade>_NN.xlsx` (không có `product_id`, shop, loại cặp, hạng, điểm, hệ thống), `_private/assignment.csv`, `_private/overlap_queries.csv`. Mỗi truy vấn do người **không** viết nó gán chính. `second`: tác giả gán độc lập các truy vấn phần chồng; `regrade`: người gán chính gán lại 8% cặp của mình (chỉ đo tự nhất quán). Hai vai trò này theo thiết kế phải giao sau `primary` ≥ 7 ngày. 50 truy vấn phần chồng chọn phân tầng theo (tác giả, `n_attrs`, danh mục) (A 25, B 25), chỉ 11 trong 50 thuộc 30 truy vấn `is_overlap`.

| Phân công (`assignment.csv`, 28 file, 14.860 phán đoán) | `primary` | `second` | `regrade` |
|---|---:|---:|---:|
| A | 5.559 | 1.359 | 445 |
| B | 5.646 | 1.399 | 452 |

**`check_label_quality.py`** (`python -m data.annotation.benchmark_labeling.check_label_quality [--sample-third]`; ghi `quality.txt`, thoát mã 1 nếu có kiểm tra không đạt): đủ nhãn; hạt giống nhãn 2 (bỏ cặp liệt kê trong `_private/seed_excluded.csv`); âm hiển nhiên nhãn 0 ≥ 98%; `ctrl_miss` (chỉ báo cáo); tự nhất quán κ tuyến tính ≥ 0,80; hai người κ tuyến tính ≥ 0,70 (CI bootstrap theo truy vấn), κ từng thuộc tính ≥ 0,75, Gwet AC1, ma trận nhầm lẫn, chiều lệch. Ghi thêm `_private/seed_bad.csv`, `field_disagreements.csv`. `--sample-third` ghi mẫu 5% cặp chỉ một người gán cho người kiểm thứ ba.

**`build_qrels.py`** (`python -m data.annotation.benchmark_labeling.build_qrels [--guideline-version v1]`; nhãn thật ghi `v1.3` nên tham số đã được truyền tay, nên đổi mặc định). Một người gán thì lấy giá trị đó; hai người giống nhau thì giữ; khác nhau thì bắt buộc có dòng phân xử trong `adjudication.csv`. `LOAI` chốt `M` thì nhãn 0 và bỏ trống thuộc tính. Lô `regrade` không vào nhãn cuối. Thiếu nhãn hoặc còn bất đồng thì không ghi qrels. `adjudication_todo.csv` hiện còn 13 dòng nhưng `labels_final.csv` đã đủ 11.205 cặp, nên đây gần chắc là file cũ chưa xóa (cần xác nhận rồi xóa).

**`labels_long.csv`** (47.851 dòng): `primary` A 17.320 dòng / 5.559 cặp, B 18.240 / 5.646; `second` A 4.459 / 1.359, B 4.295 / 1.399; `regrade` A 1.393 / 445, B 1.469 / 452; `adjudication` 675 dòng / 563 cặp. Giá trị: `K` 15.982, `M` 13.112, `X` 8.868, rỗng 9.889. Cờ (số dòng): `variant_only` 6.935, `gap` 2.286, `near_color` 684, `conflict` 23. Cột `timestamp` là thời điểm sửa file (`mtime`), toàn bộ rơi vào 02/12/2026 (05:47 đến 11:15), kể cả `second` và `regrade` (05:47 đến 05:54): đó là thời điểm sao chép hoặc lưu lại file, không phải ngày giao hay nộp lô.

**`labels_final.csv`** (11.205 cặp): nhãn 0 / 1 / 2 = 7.911 (70,6%) / 2.027 (18,1%) / 1.267 (11,3%). Nguồn giá trị cuối: `single` 8.447 (75,4%), `agree` 2.195, `adjudicated` 563 (5,0%).

| Loại cặp | Nhãn 0 | Nhãn 1 | Nhãn 2 |
|---|---:|---:|---:|
| `pool` (10.193) | 6.949 | 1.991 | 1.253 |
| `ctrl_miss` (600) | 562 | 33 | 5 |
| `ctrl_neg` (400) | 400 | 0 | 0 |
| `ctrl_pos` (12) | 0 | 3 | 9 |

| Qrels (cùng 11.205 cặp) | Nhãn 0 | Nhãn 1 | Nhãn 2 | Quy ước |
|---|---:|---:|---:|---|
| `qrels_graded.txt` | 7.911 | 2.027 | 1.267 | khớp `labels_final.csv` |
| `qrels_broad.txt` | 7.911 | 3.294 | – | nhãn ≥ 1 thành 1 |
| `qrels_strict.txt` | 9.938 | 1.267 | – | chỉ nhãn 2 thành 1 |

Số mục liên quan trung bình mỗi truy vấn: bản rộng 16,47, bản chặt 6,34. `ctrl_miss` có nhãn ≥ 1: 38/600 (6,3%).

**Hạt giống không phải luôn nhãn 2.** Trong `labels_final.csv`, 172/200 hạt giống nhãn 2, 22 nhãn 1, 6 nhãn 0. `_private/seed_excluded.csv` liệt kê 31 cặp bị loại khỏi kiểm tra hạt giống kèm lý do (14 cặp "không có chữ khớp trong tên hoặc mô tả; hướng dẫn không dùng ảnh"; còn lại mỗi lý do một cặp, ví dụ chất liệu pha dưới ngưỡng, "basic" khác "tối giản", `Leather` không phân biệt da thật hay PU); `seed_bad.csv` có 10 dòng (đều nhãn 1; A 5, B 5), đều nằm trong danh sách loại. **11 truy vấn không có sản phẩm nhãn 2** (Q040, Q044, Q086, Q087, Q089, Q105, Q149, Q158, Q164, Q171, Q187): bản chặt tính trên 189 truy vấn, bản rộng không có truy vấn nào bằng 0. Guideline v1.3 coi hạt giống không thỏa điều khoản là "lỗi hạt giống, thay hoặc bỏ", nhưng 200 truy vấn và hạt giống không đổi.

**Chất lượng (`quality.txt`, đạt mọi kiểm tra):**
- Đủ nhãn ở 28 file. Hạt giống nhãn 2: đạt 100% sau khi loại cặp `seed_excluded`. Âm hiển nhiên nhãn 0: 100% ở mọi file.
- Tự nhất quán (cặp gán lại so với lô chính): A κ tuyến tính 0,833 (445 cặp, đồng thuận 0,894); B 0,844 (452 cặp, 0,909).
- **Hai người** (2.758 cặp, 50 truy vấn, 24,6% qrels): κ tuyến tính **0,773** (CI 95% 0,721 đến 0,821), κ bậc hai 0,811, Gwet AC1 0,847, đồng thuận chính xác 0,881.

| Người chính (hàng) / người thứ hai (cột) | 0 | 1 | 2 |
|---|---:|---:|---:|
| 0 | 1.828 | 115 | 39 |
| 1 | 120 | 362 | 35 |
| 2 | 7 | 11 | 241 |

- Chiều lệch: người chính thấp hơn 189 lần, cao hơn 138 lần (script không đánh cờ).
- κ theo thuộc tính (số cặp): `LOAI` 0,894 (2.758), `MAU` 0,870 (984), `PHONG_CACH` 0,841 (425), `KIEU_DANG` 0,836 (502), `CHAT_LIEU` 0,753 (1.246, sát ngưỡng 0,75).
- 611 bất đồng theo thuộc tính (`field_disagreements.csv`): `CHAT_LIEU` 227, `LOAI` 191, `MAU` 110, `KIEU_DANG` 53, `PHONG_CACH` 30. Theo cặp giá trị (người chính, người thứ hai): (X, M) 152, (M, X) 126, (M, K) 116, (X, K) 109, (K, X) 58, (K, M) 50.
- `adjudication.csv` (675 dòng, 563 cặp): `CHAT_LIEU` 243, `LOAI` 191, `MAU` 133, `KIEU_DANG` 66, `PHONG_CACH` 42; chốt `K` 286, `M` 240, `X` 149.
- Mẫu kiểm thứ ba: `third_check_sample.csv` có 422 cặp (5% của 8.447 cặp một người gán, không cặp nào thuộc phần chồng); chưa có kết quả.

**Hạn chế khi báo cáo:**
1. 75,4% qrels chỉ một người gán (phần gán đôi 2.758 cặp).
2. 50 truy vấn gán đôi phân tầng theo (tác giả, `n_attrs`, danh mục); chỉ 11 thuộc 30 truy vấn `is_overlap`.
3. Nhãn 2 chỉ 11,3%, nhãn 1 là 18,1%; 11 truy vấn không có nhãn 2.
4. Hướng dẫn thay đổi từ v1 đến v1.3 trong lúc gán và một phần nhãn được gán lại; bản v1.3 chưa ghi khóa. κ đo trên nhãn sau các lần chỉnh, nên không so trực tiếp với một quy trình gán một lượt.
5. Chỉ hai người gán (A, B), không có người thứ ba; bất đồng phân xử bằng họp có viện dẫn điều khoản (`analysis_plan.md` mục 9). Người gán có tham gia phát triển hệ thống (plan yêu cầu nêu rõ ai), giảm thiểu bằng mù hệ thống ở cấp cặp (G7). Ở phần chồng, mỗi người gán cả truy vấn do chính mình viết.
6. Ảnh gần như không làm bằng chứng cho chất liệu, kiểu dáng, phong cách (V5, D4, P3); màu chỉ dùng ảnh khi tên và trường màu không nêu (C4, C5). Sản phẩm mô tả rỗng dồn vào nhãn 1.
7. Khoảng cách ≥ 7 ngày giữa `primary` với `second` và `regrade` (plan mục 7) **không chứng minh được** từ dữ liệu hiện có (mục `labels_long.csv` ở trên).

**Đối chiếu `analysis_plan.md`.** Khớp: K = 10, tám hệ thống, 1.449 sản phẩm, depth 50, `judged@10` = 1,0 (plan mục 2, đạt); ba qrels; ngưỡng QC mục 7 (κ 0,773 ≥ 0,70; thuộc tính thấp nhất 0,753 ≥ 0,75; tự nhất quán 0,833 và 0,844 ≥ 0,80; âm hiển nhiên 100% ≥ 98%). Lệch hoặc chưa có: (a) plan mục 5 yêu cầu Holm cho bốn so sánh định trước, trong đó có ViMFR với bi-encoder văn bản; `pairwise_permutation_tests.py` (nhóm D) hiện dùng Bonferroni 6 so sánh; (b) plan mục 6 yêu cầu Kendall giữa thứ hạng tám hệ thống theo nhãn từng người trên phần chồng, độ thiếu hụt pool khi bỏ từng hệ thống, và phân tầng theo mô tả đầy đủ so với chỉ tên và màu: chưa có; (c) plan mục 8 (vòng thử) không có ghi chép; (d) mục "Hướng dẫn gán nhãn" ở trên: khóa hướng dẫn và thay đổi giữa vòng; (e) khoảng cách ≥ 7 ngày.

### 9.10 V11: `compute_benchmark_metrics.py`

**Chạy:** `python -m data.annotation.benchmark_analysis.compute_benchmark_metrics [--dry-run]` (bắt buộc `-m`; `--dry-run` dùng dữ liệu giả, ghi `results/benchmark_dryrun/`). Kết quả dưới đây tính ngày 02/12/2026 trên bộ run đã đóng băng và `qrels_*.txt` mới (9.8, 9.9).

**Vào:** tám `.run`; `qrels_graded.txt`, `qrels_strict.txt`, `qrels_broad.txt`; `queries_200_checked.csv` (`query_id`, `category`; `n_attrs` lấy từ cột hoặc đếm từ `attrs_in_query`).
**Ra:** `results/benchmark/metrics_per_query.csv` (1.600 dòng), `metrics_summary.csv` (8), `metrics_by_group.csv` (48: theo `n_attrs` và `category`), `worst30.csv` (30). Dừng, không ghi bảng, nếu thiếu file run, thiếu cột nhóm hoặc một hệ thống thiếu truy vấn.

**Định nghĩa (đã đối chiếu mã):**
- `ndcg_10` (chỉ số chính): trên `graded`, gain `2^nhãn − 1`, chiết khấu `1/log2(hạng + 1)`, IDCG từ nhãn của pool cắt ở 10.
- `recall_5/10_strict`, `mrr_strict`: liên quan = nhãn 2. `recall_5/10_broad`, `mrr_broad`: nhãn ≥ 1. **MRR là MRR@10** (`mrr_at_k(..., k=10)`: 1/hạng của sản phẩm liên quan đầu tiên trong top-10). Recall là tương đối theo pool (mẫu số = mọi mục liên quan trong qrels của truy vấn).
- Truy vấn có R_q = 0 ở một biến thể bị loại khỏi trung bình của chỉ số đó (ô để trống). Với bộ nhãn hiện hành có **11 truy vấn không có nhãn 2** (9.9): mọi chỉ số chặt (Recall, MRR) tính trên **189** truy vấn; chỉ số rộng và NDCG@10 trên đủ 200.
- `judged_10` = tỉ lệ top-10 có nhãn: bằng **1,0000** ở cả tám hệ thống (pool lập từ đúng bộ run này), nên mọi sản phẩm trong top-10 đều có nhãn.
- CI 95% (bootstrap theo truy vấn, 10.000 lần, seed 42) cho `ndcg_10`, `recall_10_strict`, `recall_10_broad`; Recall@5 và MRR chưa có CI.
- `worst30.csv`: 30 truy vấn có NDCG@10 thấp nhất của ViMFR, sắp theo NDCG tăng dần (không theo `query_id`). Gồm 11 truy vấn NDCG = 0 và 19 truy vấn thấp nhất tiếp theo (NDCG lớn nhất 0,2092). Vì chỉ có 11 truy vấn điểm 0 (< 30) nên file gồm cả 19 truy vấn có điểm thấp nhất tiếp theo và đúng là 30 truy vấn thấp nhất.

**Bảng 4.7** (`metrics_summary.csv`; Recall và MRR dạng rộng, nhãn ≥ 1; 200 truy vấn):

| Hệ thống | Recall@5 | Recall@10 [CI 95%] | NDCG@10 [CI 95%] | MRR@10 | judged@10 |
|---|---:|---|---|---:|---:|
| TF-IDF | 0,1913 | 0,3327 [0,3058; 0,3605] | 0,4929 [0,4591; 0,5258] | 0,7233 | 1,0000 |
| BM25 | 0,2355 | 0,3790 [0,3513; 0,4078] | 0,6436 [0,6116; 0,6752] | 0,8690 | 1,0000 |
| CLIP gốc + dịch máy | 0,1617 | 0,2842 [0,2584; 0,3115] | 0,3673 [0,3354; 0,4002] | 0,6490 | 1,0000 |
| Bi-encoder văn bản | 0,1770 | 0,2815 [0,2548; 0,3089] | 0,4436 [0,4073; 0,4802] | 0,7152 | 1,0000 |
| FashionCLIP + dịch máy | 0,1927 | 0,3327 [0,3065; 0,3607] | 0,4477 [0,4134; 0,4831] | 0,7255 | 1,0000 |
| ViCLIP-OT | 0,0580 | 0,1100 [0,0912; 0,1297] | 0,1181 [0,0978; 0,1395] | 0,3126 | 1,0000 |
| Dual-encoder | 0,1497 | 0,2880 [0,2658; 0,3102] | 0,3647 [0,3328; 0,3971] | 0,6381 | 1,0000 |
| ViMFR | 0,1921 | 0,3087 [0,2855; 0,3331] | 0,5142 [0,4770; 0,5515] | 0,7726 | 1,0000 |

**Bản chặt** (nhãn = 2; 189 truy vấn):

| Hệ thống | Recall@5 chặt | Recall@10 chặt [CI 95%] | MRR@10 chặt |
|---|---:|---|---:|
| TF-IDF | 0,3825 | 0,5349 [0,4863; 0,5838] | 0,5804 |
| BM25 | 0,5388 | 0,6953 [0,6500; 0,7396] | 0,7956 |
| CLIP gốc + dịch máy | 0,1827 | 0,3193 [0,2713; 0,3677] | 0,3669 |
| Bi-encoder văn bản | 0,3317 | 0,4509 [0,4001; 0,5015] | 0,5477 |
| FashionCLIP + dịch máy | 0,2715 | 0,4043 [0,3568; 0,4526] | 0,4541 |
| ViCLIP-OT | 0,0303 | 0,0702 [0,0479; 0,0949] | 0,0920 |
| Dual-encoder | 0,1702 | 0,3036 [0,2591; 0,3491] | 0,3160 |
| ViMFR | 0,3894 | 0,4988 [0,4482; 0,5506] | 0,6364 |

Cách đọc (dựa trên số trên và phép kiểm ở 9.11.2):
- **NDCG@10:** BM25 (0,6436) > ViMFR (0,5142) > TF-IDF (0,4929) > FashionCLIP (0,4477) > bi-encoder văn bản (0,4436) > CLIP gốc (0,3673) > dual-encoder (0,3647) > ViCLIP-OT (0,1181). CI của BM25 và ViMFR không chồng nhau, và BM25 hơn ViMFR có ý nghĩa thống kê. ViMFR hơn dual-encoder có ý nghĩa thống kê (+0,1495). ViMFR và TF-IDF **không** khác có ý nghĩa (p = 0,35). Dual-encoder và CLIP gốc + dịch máy không khác có ý nghĩa (Δ = −0,0027).
- **Độ vững theo cách tính:** BM25 đứng đầu ở cả bảy chỉ số (NDCG@10, Recall@5 và Recall@10 chặt và rộng, MRR@10 chặt và rộng). Từ hạng 2 trở xuống thứ tự đổi theo chỉ số: ViMFR hạng 2 theo NDCG@10 và MRR@10 (cả hai bản), hạng 3 theo Recall@10 chặt, hạng 4 theo Recall@10 rộng (sau BM25, TF-IDF, FashionCLIP). Tương quan hạng Kendall giữa NDCG@10 và: Recall@10 chặt 0,857; Recall@10 rộng 0,618; MRR@10 0,929. Kết luận "BM25 dẫn đầu" vững; thứ hạng giữa ViMFR, TF-IDF, FashionCLIP và bi-encoder văn bản chưa vững.

### 9.11 Phân tích bổ sung cho Chương 4

Tất cả script nằm ở `evaluation/`, chạy từ thư mục gốc bằng đường dẫn file, ghi vào `results/report/` (riêng `build_table_4_8.py` ghi vào `results/benchmark/`, K1 ghi vào `results/v8_k_sweep/`). Các script đọc `qrels_graded.txt`; file truy vấn dùng `queries_200_checked.csv` nếu có. Số trong 9.11.0 đến 9.11.3 tính ngày 02/12/2026; khảo sát K1 (9.11.4) có kết quả từ lượt chạy sau khi làm lại benchmark (CSV không ghi ngày chạy). CSV chính thức của Bảng 4.8, 4.10, 4.12, 4.13 và bốn hình PNG đã có và đã đối chiếu, khớp các số ở 9.11.0 đến 9.11.3 và 9.11.5.

**Biến thể chấm.** `pairwise_permutation_tests.py`, `plot_system_comparison.py` có hằng `VARIANT`, `vimfr_failure_analysis.py` có hằng `RECALL_COL`, đều đặt ở **broad**. `condensed_list_metrics.py` và `k_sweep_summary.py` luôn dùng broad. Phần phân loại sơ bộ của `vimfr_failure_analysis.py` luôn dùng nhãn ≥ 1, không theo `RECALL_COL` (điểm 39). NDCG@10 luôn dùng qrels graded. Strict và broad có mẫu số khác nhau (strict: 189 truy vấn) nên không so trực tiếp.

| Mục | Script | Đầu ra | Trạng thái |
|---|---|---|---|
| Bảng 4.7 | (V11, 9.10) | `results/benchmark/metrics_summary.csv` | Đã tính lại |
| Bảng 4.8 | `evaluation/tables/build_table_4_8.py` | `results/benchmark/table_4_8.{csv,md}` | Đã tính lại; khớp Bảng 4.7 |
| Bảng 4.10 | `evaluation/tables/vimfr_failure_analysis.py` | `results/report/tables/vimfr_failure_analysis.csv` | CSV chính thức, 11 truy vấn khớp 9.11.1; `manual_cause` đã điền đủ 11 dòng (cần đối chiếu với `test.jsonl`, điểm 24) |
| Bảng 4.12 | `evaluation/tables/pairwise_permutation_tests.py` | `results/report/tables/pairwise_permutation_tests.csv` | CSV chính thức, khớp 9.11.2; thiếu so sánh (4) với bi-encoder văn bản (điểm 38) |
| Bảng 4.13 | `evaluation/tables/condensed_list_metrics.py` | `condensed_list_metrics.csv` | CSV xác nhận không còn thông tin; **bỏ** (9.11.3) |
| Bảng 4.14 | `evaluation/tables/k_sweep_summary.py` + `evaluation/colab/k_sweep.ipynb` | `results/v8_k_sweep/...` | Đã có số (9.11.4) |
| Hình 4.1 | `plot_training_curve.py` | `fig_training_curve.png` | Không đổi (log huấn luyện không đổi) |
| Hình 4.2 đến 4.4 | `plot_*.py` | `results/report/figures/*.png` | Đã chạy lại trên số mới; riêng Hình 4.4 cần vẽ lại bằng bản script hiện hành, và nhãn "Bộ mã hóa kép" ở các script khác cần đổi (9.11.5) |

**Ánh xạ bảng và hình.** Tài liệu này chưa ánh xạ Bảng 4.1 đến 4.6 và Bảng 4.9 tới mục hay script nào.

#### 9.11.0 Bảng 4.8

`build_table_4_8.py` đọc nhóm `group_key == "n_attrs"` (`1`, `2`, `3+`) và dừng nếu thiếu nhóm, trùng nhóm, thiếu hệ thống hoặc tổng truy vấn khác 200. Kích thước nhóm: **64 / 73 / 63** truy vấn cho n = 1 / 2 / ≥ 3 (`metrics_by_group.csv` có 48 dòng: ba nhóm `n_attrs` và ba nhóm `category` × 8 hệ thống). NDCG@10:

| Hệ thống | n = 1 | n = 2 | n ≥ 3 | Toàn tập |
|---|---:|---:|---:|---:|
| TF-IDF | 0,5935 | 0,4866 | 0,3981 | 0,4929 |
| BM25 | 0,7016 | 0,6677 | 0,5568 | 0,6436 |
| CLIP gốc + dịch máy | 0,4239 | 0,3918 | 0,2816 | 0,3673 |
| Bi-encoder văn bản | 0,4960 | 0,4704 | 0,3594 | 0,4436 |
| FashionCLIP + dịch máy | 0,5117 | 0,4842 | 0,3404 | 0,4477 |
| ViCLIP-OT | 0,1380 | 0,1138 | 0,1027 | 0,1181 |
| Dual-encoder | 0,4158 | 0,3618 | 0,3160 | 0,3647 |
| ViMFR | 0,5856 | 0,5091 | 0,4476 | 0,5142 |

BM25 dẫn đầu ở cả ba nhóm. ViMFR đứng hạng 3 ở n = 1 (sau BM25 và TF-IDF 0,5935), hạng 2 ở n = 2 và n ≥ 3 (sau BM25). NDCG của ViMFR giảm đều từ n = 1 đến n ≥ 3 (0,5856, 0,5091, 0,4476); BM25 cao nhất ở n = 1 (0,7016) và thấp nhất ở n ≥ 3 (0,5568).

Theo danh mục (`metrics_by_group.csv`, `group_key == "category"`; bảng này chưa có script riêng):

| Hệ thống | Áo (80) | Quần (60) | Phụ kiện (60) |
|---|---:|---:|---:|
| TF-IDF | 0,4617 | 0,4346 | 0,5930 |
| BM25 | 0,6089 | 0,5984 | 0,7351 |
| CLIP gốc + dịch máy | 0,2683 | 0,4090 | 0,4578 |
| Bi-encoder văn bản | 0,3787 | 0,4216 | 0,5521 |
| FashionCLIP + dịch máy | 0,3402 | 0,4694 | 0,5694 |
| ViCLIP-OT | 0,1400 | 0,0539 | 0,1531 |
| Dual-encoder | 0,3162 | 0,3627 | 0,4313 |
| ViMFR | 0,4679 | 0,5576 | 0,5325 |

ViMFR hạng 2 ở áo và quần (sau BM25), hạng 5 ở phụ kiện (sau BM25, TF-IDF, FashionCLIP, bi-encoder văn bản).

#### 9.11.1 Bảng 4.10: truy vấn ViMFR có Recall@10 = 0
- **Kết quả (broad):** 11/200 truy vấn (5,5%) có Recall@10 = 0, và đây cũng là 11 truy vấn có NDCG@10 = 0 của ViMFR. Ở bản chặt là 34/189. Dual-encoder có 14/200 truy vấn bằng 0, BM25 có 1/200.
- **Theo số thuộc tính:** n = 1: 3/64; n = 2: 2/73; n ≥ 3: 6/63. **Theo danh mục:** áo 6/80, quần 2/60, phụ kiện 3/60.
- **Phân loại sơ bộ (độ phủ, chưa phải nguyên nhân):** 9 truy vấn có sản phẩm liên quan theo qrels trong top-50 của dual-encoder nhưng không vào top-10 ViMFR (nghi mất ở bước rerank); 2 truy vấn (Q031, Q097) không có sản phẩm liên quan nào trong top-50. Vì `judged_10` = 1 nên cả 10 sản phẩm đầu của ViMFR ở mọi truy vấn lỗi đều đã có nhãn (số sản phẩm chưa nhãn bằng 0).

| Truy vấn | Danh mục | `n_attrs` | Liên quan trong dual top-50 | Truy vấn |
|---|---|---|---:|---|
| Q011 | áo | 1 | 6 | áo polo cotton màu trắng |
| Q031 | áo | 3+ | 0 | áo sơ mi nhung tăm nâu dáng rộng phong cách trẻ trung |
| Q044 | áo | 3+ | 1 | áo sơ mi màu cà phê vải gân phong cách cổ điển |
| Q057 | phụ kiện | 2 | 10 | túi đeo bụng vải dù phong cách thể thao |
| Q059 | quần | 3+ | 3 | quần khaki cotton dáng ôm phong cách cổ điển |
| Q061 | quần | 3+ | 4 | quần thun lạnh dáng suông phong cách thể thao |
| Q097 | phụ kiện | 1 | 0 | dép da màu đen |
| Q104 | áo | 2 | 2 | áo polo thun cá sấu màu rêu |
| Q135 | áo | 3+ | 1 | blazer wool màu xanh navy dáng slim |
| Q157 | phụ kiện | 1 | 1 | dép da bò |
| Q176 | áo | 3+ | 7 | áo khoác da lộn màu xám dáng rộng |

- **Nguyên nhân ghi tay (`manual_cause`, đã điền đủ 11 dòng):** script chỉ đo độ phủ ứng viên và qrels; cột này do người đọc top-10 và sản phẩm đúng điền, chưa đối chiếu lại với `test.jsonl` trong lần rà này (điểm 24; id ở Q044 đã sửa thành `lazada_13355483236`). Q031 và Q097 không có sản phẩm liên quan trong dual top-50, chưa đủ kết luận Test không có sản phẩm đúng. Lý do lặp lại: lệch đồng nghĩa chất liệu hoặc màu (cotton, vải dù, thun lạnh, wool và len, 'Coffee' và 'cà phê', 'Xanh rêu'), mô tả rỗng hoặc trường màu thiếu, nhầm loại (dép với giày, ví, túi), và sản phẩm đúng loại nhưng nhãn 0 nghi sai chất liệu hoặc phong cách. Q157 (BM25 NDCG = 1,0, ViMFR = 0) và Q031 (chênh −0,92) nằm trong ba truy vấn ViMFR kém BM25 nhất.

| Truy vấn | Nguyên nhân ghi tay (`manual_cause`) |
|---|---|
| Q011 | Đúng loại (polo) và chất liệu cotton, nhưng top-10 toàn sản phẩm đa màu hoặc màu 'phối màu', trường màu có khi chỉ ghi 'Nam/Nữ'; nghi nhãn MAU không khớp 'trắng'. Sản phẩm đúng ở dual top-50 bị đẩy xuống. |
| Q031 | Không thấy sản phẩm liên quan trong dual top-50 (có thể Test không có sơ mi nhung tăm màu nâu). Top-10 lẫn áo khoác (sai loại) và sơ mi caro flannel (sai chất liệu); 3 thuộc tính hiếm + phong cách khó khớp. |
| Q044 | Sản phẩm đúng (lazada_13355483236) có mô tả rỗng, màu chỉ ghi tiếng Anh 'Coffee' còn truy vấn dùng 'cà phê', 'vải gân' không có trong text; top-10 là sơ mi caro/sọc, polo cổ sơ mi, set đồ không có màu cà phê. |
| Q057 | Đúng loại túi đeo hông/bụng nhưng chất liệu 'vải dù' không khớp: sản phẩm đúng ghi 'vải Oxford', 'chiến thuật', mô tả ngắn hoặc rỗng (lệch đồng nghĩa chất liệu). Top-10 còn lẫn ba lô và áo tank top (sai loại). |
| Q059 | Top-10 lẫn quần jeans (sai loại); hai quần khaki form ôm đúng loại và dáng vẫn nhãn 0, nghi sai chất liệu cotton hoặc phong cách cổ điển (sản phẩm anh em cùng dòng khác thuộc tính). Sản phẩm đúng ở dual top-50 bị đẩy xuống. |
| Q061 | Chất liệu 'thun lạnh' hiếm: top-10 là quần short, quần nỉ, quần ống rộng và một áo thun (sai loại). Sản phẩm đúng ở dual top-50 ghi chất liệu bằng từ khác (lyocell, lưng thun, jogger). |
| Q097 | Không thấy sản phẩm liên quan trong dual top-50. Mô hình khớp 'da' và 'đen' nhưng bỏ qua loại 'dép': top-10 là ví, túi da, giày da, quần jeans đen. |
| Q104 | Đúng loại polo nhưng không có màu rêu: nhiều polo Tiki Novelty không có trường màu. Sản phẩm đúng ghi 'Xanh rêu' nằm trong danh sách màu dài, mô tả ngắn (25 từ) hoặc rỗng nên bị xếp dưới. |
| Q135 | Hai blazer johnhenry navy form ôm đúng loại, màu, dáng nhưng nhãn 0, nghi chất liệu wool không xác nhận được; suit wool navy sai loại. Sản phẩm đúng ghi 'pha len' (lệch đồng nghĩa wool và len), trường màu rỗng. |
| Q157 | Nhầm loại: top-10 là giày da bò, loafer, giày lười (không phải dép) và một quần short jean. Sản phẩm đúng là 'Dép Moccasin' mô tả rỗng, tên không có 'da bò', nên bị xếp dưới giày ghi rõ 'da bò'. |
| Q176 | Đúng loại áo khoác và có màu xám nhưng chất liệu 'da lộn' không có ở top-10 (wool, áo gió, blazer; thiên về shop Heboz). Sản phẩm đúng ghi 'da giả', vest, măng tô, một số mô tả rỗng (lệch đồng nghĩa chất liệu). |

#### 9.11.2 Bảng 4.12: kiểm định hoán vị có cặp
Lật dấu chênh lệch theo truy vấn, hai phía, 100.000 lần, seed 42, p Monte Carlo cộng một, Bonferroni theo 6 so sánh (α' = 0,008333; chia theo `len(COMPARISONS)`). Số dưới đây lấy từ `pairwise_permutation_tests.csv` (trùng số tính lại độc lập):

| So sánh | Chỉ số | n | Δ trung bình (A − B) | p hai phía | Kết luận (α' = 0,008333) |
|---|---|---:|---:|---:|---|
| ViMFR so với BM25 | Recall@10 (rộng) | 200 | −0,0703 | 0,00002 | BM25 cao hơn, có ý nghĩa |
| ViMFR so với BM25 | NDCG@10 | 200 | −0,1294 | ≤ 0,00001 | BM25 cao hơn, có ý nghĩa |
| ViMFR so với BM25 | MRR@10 (rộng) | 200 | −0,0964 | 0,00033 | BM25 cao hơn, có ý nghĩa |
| ViMFR so với dual-encoder | NDCG@10 | 200 | +0,1495 | ≤ 0,00001 | ViMFR cao hơn, có ý nghĩa |
| Dual-encoder so với CLIP gốc + dịch máy | NDCG@10 | 200 | −0,0027 | 0,88441 | Không có ý nghĩa |
| ViMFR so với BM25 (n ≥ 3) | NDCG@10 | 63 | −0,1092 | 0,01062 | **Không có ý nghĩa** ở α' này |

`analysis_plan.md` mục 5 định trước bốn so sánh NDCG@10 với hiệu chỉnh **Holm**. Script chỉ có ba trong bốn; so sánh (4) ViMFR với bi-encoder văn bản tính riêng ngoài script (seed 42 độc lập): Δ = +0,0706, p = 0,00446. Holm trên bốn p-value (≤ 0,00001; ≤ 0,00001; 0,00446; 0,88441; ngưỡng 0,0125, 0,0167, 0,025, 0,05): (1) ViMFR so với BM25, (2) ViMFR so với dual-encoder và (4) ViMFR so với bi-encoder văn bản có ý nghĩa; (3) dual-encoder so với CLIP gốc không. Thăm dò (ngoài plan, không dùng để kết luận): ViMFR so với TF-IDF Δ = +0,0213, p = 0,35; ViMFR so với FashionCLIP Δ = +0,0665, p = 0,003. Với 0 hoán vị cực đoan thì p = 1/100.001, là giá trị p nhỏ nhất phép kiểm có thể cho. Cột `significant` trong CSV chỉ nói "có khác biệt", hướng nằm ở dấu của Δ. Dòng nhóm n ≥ 3 (p = 0,01062) không có ý nghĩa ở α' = 0,008333.

#### 9.11.3 Bảng 4.13: danh sách rút gọn (kiểm tra pool bias)
Bảng này loại sản phẩm chưa gán nhãn khỏi run rồi chấm lại. Vì `judged_10` = 1,0 ở cả tám hệ thống, danh sách rút gọn trùng danh sách gốc (mọi truy vấn đều có đủ 10 mục đã nhãn) nên NDCG@10 và Recall@10 rút gọn bằng giá trị gốc ở Bảng 4.7. `condensed_list_metrics.csv` xác nhận: cả tám hệ thống có `ndcg_10_condensed` = `ndcg_10_original` và 0 truy vấn có dưới 10 mục đã nhãn. **Bảng 4.13 không còn thông tin; đề nghị bỏ khỏi Chương 4** (và bỏ `condensed_list_metrics.py` khỏi luồng báo cáo). Việc kiểm tra pool bias thay bằng độ thiếu hụt pool: `ctrl_miss` nhãn ≥ 1 là 6,3% (9.9). Mục "độ thiếu hụt pool khi bỏ từng hệ thống" của plan mục 6 vẫn chưa có.

#### 9.11.4 Bảng 4.14: khảo sát K1 (số ứng viên đưa qua cross-encoder)

Đã có kết quả (lượt chạy trên run và qrels mới; CSV không ghi ngày chạy). Quy trình:
1. Tạo `vimfd-k-sweep.zip` bằng `python make_k_sweep_colab_zip.py` (3.2) rồi tải lên Drive; tạo lại khi qrels hoặc file truy vấn đổi.
2. `evaluation/colab/k_sweep.ipynb` chạy `run_vimfr.py --top-k K --output-dir results/v8_k_sweep/<thiết bị>/k_<K>` cho K = 10, 20, 30, 50 (K = 10 thêm `--rebuild-index`), rồi `k_sweep_summary.py`; hai lượt riêng (Tesla T4 và CPU), mỗi cấu hình đo một lần.
3. `k_sweep_summary.py` kiểm đủ 200 truy vấn, đúng K ứng viên, đúng 195 mẫu độ trễ; chấm theo broad; mẫu số Recall và IDCG theo toàn bộ qrels (không truy vấn nào bị bỏ).

**Kết quả** (`results/v8_k_sweep/k_sweep_table.csv`; chất lượng lấy từ lượt GPU T4 fp16, độ trễ lấy từ cả hai lượt; 200 truy vấn, 195 mẫu độ trễ mỗi cấu hình):

| K1 | Recall@10 (rộng) | NDCG@10 | MRR@10 (rộng) | GPU trung vị / P95 (ms) | CPU trung vị / P95 (giây) |
|---:|---:|---:|---:|---|---|
| 10 | 0,2880 | 0,4233 | 0,7286 | 38,4 / 59,6 | 4,733 / 6,510 |
| 20 | 0,2673 | 0,4408 | 0,7455 | 64,3 / 87,8 | 10,950 / 15,448 |
| 30 | 0,2981 | 0,4956 | 0,7850 | 87,0 / 123,1 | 16,191 / 23,617 |
| 50 | 0,3087 | 0,5142 | 0,7726 | 147,0 / 187,6 | 27,747 / 39,724 |

Chất lượng của lượt CPU (fp32, `k_sweep_summary.csv` thư mục `cpu`): K1 = 10, 20, 30, 50 cho NDCG@10 0,4224 / 0,4403 / 0,4922 / 0,5104, Recall@10 rộng 0,2869 / 0,2663 / 0,2949 / 0,3054, MRR@10 rộng 0,7335 / 0,7474 / 0,7857 / 0,7708. Lệch so với GPU tối đa 0,004 ở NDCG@10 (K1 = 50: 0,0038), do fp32 so với fp16; nên ghi chú dưới Bảng 4.14.

Kiểm tra: ở K1 = 50 lượt GPU trùng ViMFR ở Bảng 4.7 (NDCG@10 0,5142, Recall@10 rộng 0,3087, MRR@10 rộng 0,7726).

Cách đọc:
- NDCG@10 tăng đơn điệu theo K1: +0,0723 từ K1 = 10 đến 30, chỉ +0,0186 từ 30 đến 50. Recall@10 rộng **không đơn điệu** (tụt ở K1 = 20) và MRR@10 đạt đỉnh ở K1 = 30 (0,7850) rồi giảm 0,0124 ở K1 = 50; khi nói "lợi ích giảm dần sau K1 = 30" phải nêu rõ chỉ số.
- Độ trễ tăng gần tuyến tính theo K1: khoảng 2,7 ms mỗi ứng viên trên GPU ((147,0 − 38,4)/40) và 0,57 giây mỗi ứng viên trên CPU. Trên CPU không cấu hình nào đạt < 2 giây; K1 = 10 có trung vị 4,73 giây (dưới 5 giây) nhưng P95 6,51 giây.
- Trung vị GPU ở K1 = 50 (147,0 ms) gần lần V8 01/12/2026 (148,8 ms, 9.7.4); hai lần là hai lượt chạy riêng.
- Giới hạn: mỗi cấu hình đo một lần; lượt GPU và CPU ở hai phiên khác nhau, không phải cùng một máy; FAISS trên gallery Test 1.449 vector.

#### 9.11.5 Hình 4.1 đến 4.4

Bốn script ở `evaluation/figures/`, ghi vào `results/report/figures/`. Ba hình 4.1 đến 4.3 mặc định không chèn caption (bật bằng `--with-caption`); Hình 4.4 luôn chèn chú thích vào ảnh. Hằng `SYSTEMS` của Hình 4.2 và 4.3 giống nhau. Bốn PNG đã có: Hình 4.1 (epoch 16, R@10 nhóm 0,717, 21 epoch), Hình 4.2 và 4.3 khớp Bảng 4.7 và 4.8; Hình 4.4 chọn Q004 và Q157 (Q157: top-5 BM25 đều nhãn 2, top-5 ViMFR đều nhãn 0; Q004: BM25 nhãn 1, 0, 0, 0, 0, ViMFR 2, 1, 0, 0, 0). Còn hai việc: (1) vẽ lại Hình 4.4 bằng `plot_bm25_vs_vimfr_cases.py` (bản 02/12/2026 chỉ giải thích viền theo qrels_graded) trên máy có `.run`, qrels, `test.jsonl` và ảnh; (2) nhãn hệ thống "Bộ mã hóa kép" ở Hình 4.2, 4.3, Bảng 4.8 và 4.12 không khớp thuật ngữ "Dual-encoder" ở 1.1 (điểm 56).

| Hình | Script | Đầu vào | Ghi chú |
|---|---|---|---|
| 4.1 | `plot_training_curve.py` | `results/train_loss_log.csv` (mặc định của script vẫn là `results/loss_log.csv`, nên **truyền `--log`**) | Không đổi: epoch chọn 16, R@10 nhóm 0,717; 21 epoch |
| 4.2 | `plot_system_comparison.py [--ci]` | `metrics_summary.csv` | Recall@5, Recall@10, NDCG@10, MRR@10 (Recall, MRR dạng rộng); khớp Bảng 4.7; `--ci` chỉ cho Recall@10 và NDCG@10 |
| 4.3 | `plot_ndcg_by_num_attrs.py` | `table_4_8.csv`, đối chiếu `metrics_summary.csv` (lệch > 0,0005 thì cảnh báo) | Khớp Bảng 4.8 (`table_4_8.csv` khớp `metrics_summary.csv` ở cả tám hệ thống) |
| 4.4 | `plot_bm25_vs_vimfr_cases.py` | `bm25.run`, `vimfr.run`, `qrels_graded.txt`, truy vấn, `test.jsonl`, ảnh đại diện | Tự chọn truy vấn có chênh NDCG@10 lớn nhất. Viền: đỏ nhãn 0, cam nhãn 1, xanh nhãn 2, xám: sản phẩm không có trong qrels (không xảy ra với bộ nhãn hiện hành) |

**Hai truy vấn được chọn tự động trong Hình 4.4** (tính từ `metrics_per_query.csv`; ViMFR hơn BM25 ở 66 truy vấn, kém ở 130, bằng ở 4): thành công là **Q004** (ViMFR hơn BM25 +0,577), thất bại là **Q157** "dép da bò" (BM25 NDCG@10 = 1,0, ViMFR = 0, chênh −1,0). Vì `judged_10` = 1,0 nên đây là thất bại thật của ViMFR, không phải thiếu nhãn. Hình 4.4 vẫn để script tự chọn, không truyền `--failure-query`.

### 9.12 CH3: so sánh Cấu hình A và B (Bảng 4.11)

#### 9.12.1 Hai cấu hình, mã nguồn, quy trình

Chọn bằng `train.py --freeze-config {A,B,C}` (hàm `apply_freeze_config`, gọi sau khi tạo model và trước khi tạo optimizer):

| Cấu hình | Phần được cập nhật | Cách thực hiện |
|---|---|---|
| **A** | Hai projection head và `logit_scale`; CLIP và PhoBERT đóng băng toàn bộ | `requires_grad = False` cho mọi tham số hai encoder |
| **B** (mặc định) | A, cộng `UNFREEZE_LAST_N = 2` block cuối mỗi backbone và layer-norm liên quan | **Không đụng `requires_grad`**, nên B luôn trùng hành vi do `encoders.py` dựng |
| C | Tinh chỉnh toàn bộ hai backbone | `requires_grad = True` |

CH3 chỉ so A với B; **C chưa chạy**. `get_optimizer` bỏ nhóm backbone khi rỗng (cấu hình A). `run_meta.json` (cạnh `loss_log.csv`) gồm `freeze_config`, `n_trainable`, `n_total`, `select`, `epochs_run`, `best_epoch`, `best_score`, `train_sec_avg`, `val_sec_avg`; ghi ngay từ đầu và ghi lại đầy đủ khi kết thúc (còn lại nếu Colab ngắt). Thành phần: `src/training/train.py`; notebook `src/training/train_colab_CH3.ipynb` (train A, đọc log của B, dựng Bảng 4.11, vẽ đường cong, tùy chọn NDCG@10); `make_train_ch3_colab_zip.py` đóng gói zip cho notebook (3.2; nên chạy với `-o vimfd-train-ch3.zip` và đặt `ZIP_PATH` ở ô 3 tương ứng).

**Notebook `train_colab_CH3.ipynb` (Colab T4, 22 ô; đã bỏ mục NDCG@10):** (1) gắn Drive và cấu hình (`ZIP_PATH = MyDrive/thesis/vimfd-train.zip`, `RUN_NAME_A = configA_29112026`, `RUN_NAME_B = short_29112026`, `B_LOG_CSV` = `.../B_short_29112026/results/train_loss_log.csv`, `B_CKPT`, `B_EXPECT`, `NUM_EPOCHS = 30`, `SHORT_TEXT_PROB = 0,5`, `TRAIN_PY_ON_DRIVE`); (2) giải nén, cài `py_vncorenlp`, bảo đảm `train.py` có `apply_freeze_config` (không thì chép bản đã sửa từ `TRAIN_PY_ON_DRIVE`, sao lưu bản đang có); (3) ghi đè `NUM_EPOCHS`, `SHORT_TEXT_PROB` **trước** khi import `train.py`, so 12 siêu tham số với `EXPECT_B_HP`, lệch thì dừng; (4) kiểm dữ liệu (11.571 / 1.450 / 1.449 sản phẩm, 9.282 nhóm, không thiếu ảnh); (5) đếm tham số cập nhật của A và B bằng `apply_freeze_config`, chạy thử A một batch (`--max-train-batches 1`, thư mục tạm, in `run_meta.json`); (6) `train(output_dir=.../configA_29112026, freeze_config='A')` với mọi tham số khác như B (batch 64, patience 5, `select = mix`, `GroupBatchSampler`); (7) đọc `loss_log.csv` của A và `train_loss_log.csv` của B, chặn nhầm file B bằng `B_EXPECT` (21 epoch, tốt nhất 16, train loss 0,9166, val loss 2,1563, T→I nhóm R@10 0,7166) và đối chiếu epoch với `B_CKPT` (khớp: epoch 16, val loss 2,1563), kiểm `run_meta.json` của A khớp log, ghi `bang_4_11_A_vs_B.csv`, vẽ `A_vs_B_curves.png` (ba panel: loss train/val, T→I nhóm R@10, `mix`).

**Điều kiện so sánh được:** cùng split và `group_id`; cùng siêu tham số (batch 64, 30 epoch, LR 1e-5 / 1e-4, weight decay 0,01, warmup 2, text ngắn 0,5, `GroupBatchSampler`, patience 5); cùng `train.py`; cùng tiêu chí `mix` (6.2); notebook tính lại `mix` từ `loss_log.csv` và lấy epoch đầu khi bằng điểm. **Đầu ra** (Colab: `MyDrive/vimfd-train/configA_29112026/`; repo: `checkpoints/configA_29112026/`, điểm 30): `best.pt`, `latest.pt` (với `--output-dir` checkpoint mang tên cố định này), `loss_log.csv`, `run_meta.json`, `bang_4_11_A_vs_B.csv`, `A_vs_B_curves.png`.

#### 9.12.2 Số tham số cập nhật

Tổng **222.980.609** tham số (hai backbone, hai head, `logit_scale`).

| | Cấu hình A | Cấu hình B |
|---|---:|---:|
| Tham số cập nhật | **526.337** (0,24%) | **28.880.897** (12,95%) |
| Hai head và `logit_scale` | 526.337 | 526.337 |
| Backbone | 0 | 28.354.560 |

Mỗi head 263.168 tham số (`Linear(768, 256)` 196.864, `LayerNorm` 512, `Linear(256, 256)` 65.792); hai head + `logit_scale` = 526.337. Mỗi block CLIP ViT-B/32 và PhoBERT-base 7.087.872 tham số, hai block cuối của hai backbone = 28.351.488, cộng hai layer-norm (`post_layernorm` CLIP và layer-norm `embeddings` PhoBERT, mỗi cái 1.536) = 28.354.560.

#### 9.12.3 Kết quả huấn luyện (Bảng 4.11)

Recall là **Recall@10 mức nhóm trên val** tại epoch chọn theo `mix`. A chạy đủ 30 epoch (tốt nhất epoch 27); B dừng sớm ở epoch 21 (tốt nhất epoch 16).

| Chỉ số | Cấu hình A | Cấu hình B | B − A |
|---|---:|---:|---:|
| Số epoch đã chạy | 30 | 21 | −9 |
| Epoch tốt nhất | 27 | 16 | −11 |
| Điểm `mix` tại epoch tốt nhất | 0,4961 | 0,6190 | +0,1229 |
| T→I, text đầy đủ | 0,5545 | 0,7166 | +0,1621 |
| T→I, `name` | 0,5745 | 0,6697 | +0,0952 |
| T→I, `head4` | 0,3786 | 0,4655 | +0,0869 |
| T→I, `head3_color` | 0,3600 | 0,4290 | +0,0690 |
| I→I | 0,9305 | 0,9206 | −0,0099 |
| Train loss tại epoch tốt nhất | 1,8852 | 0,9166 | −0,9686 |
| Val loss tại epoch tốt nhất | 2,7218 | 2,1563 | −0,5655 |
| Val loss − train loss | 0,8366 | 1,2397 | +0,4031 |
| Train mỗi epoch, trung bình (giây) | 68,3 | 99,4 | +31,1 |
| Tổng train + val (phút) | 47,5 | 43,7 | −3,8 |
| Tham số cập nhật | 526.337 (0,24%) | 28.880.897 (12,95%) | +28.354.560 |

Thêm hai nhóm số từ log huấn luyện (không có trong `bang_4_11_A_vs_B.csv`; A đã đối chiếu với `loss_log.csv` của Cấu hình A, B từ 6.3), val tại epoch tốt nhất:

| | Cấu hình A | Cấu hình B |
|---|---:|---:|
| T→I text đầy đủ, nhóm Recall@1 / 5 / 10 | 0,231 / 0,450 / 0,554 | 0,322 / 0,595 / 0,717 |
| T→I text đầy đủ, sản phẩm Recall@1 / 5 / 10 | 0,060 / 0,227 / 0,353 | 0,126 / 0,370 / 0,515 |
| I→I, nhóm Recall@1 / 5 / 10 | 0,726 / 0,887 / 0,931 | 0,701 / 0,881 / 0,921 |
| I→I, sản phẩm Recall@1 / 5 / 10 | 0,565 / 0,816 / 0,868 | 0,533 / 0,803 / 0,864 |
| Đúng danh mục P@10 (`name` / `head4` / `head3_color`) | 0,954 / 0,941 / 0,936 | 0,967 / 0,952 / 0,945 |

**Đối chiếu với `loss_log.csv` của Cấu hình A** (30 dòng, 24 cột). Tính lại `mix` (6.2) cho 30 epoch: cực đại duy nhất ở epoch 27 (0,4961), không có epoch hòa điểm, ba epoch sau thấp hơn (0,4938; 0,4941; 0,4940). Mọi số cột A trong hai bảng trên khớp log: train loss 1,8852, val loss 2,7218, T→I và I→I, các biến thể ngắn, P@10 theo danh mục, train trung bình 68,3 giây, val 26,6 giây, tổng 47,5 phút; val loss 2,7314 ở epoch 22 và 2,7213 ở epoch 30. Hai số lệch quy ước làm tròn ở chữ số thứ ba vì log chỉ lưu bốn chữ số (I→I sản phẩm R@1 0,5645 ghi 0,565; R@10 0,8685 ghi 0,868). Lịch learning rate với warmup 308 và tổng 4.620 bước cho hệ số khoảng 2,8% đỉnh ở cuối epoch 27, nhất quán với "dưới 3%" ở mục Hội tụ. `run_meta.json` của A khớp: 30 epoch, tốt nhất epoch 27, `best_score` 0,49609, 526.337/222.980.609 tham số, train 68,32 giây và val 26,64 giây mỗi epoch. `bang_4_11_A_vs_B.csv` khớp bảng chỉ số ở mọi dòng; `A_vs_B_curves.png` (ba panel loss, T→I nhóm R@10, `mix`) đánh dấu best ở epoch 27 (A) và 16 (B).

Cách đọc:
- **Nhánh text hưởng lợi nhiều nhất khi mở backbone.** B vượt A ở mọi chỉ số T→I, tăng lớn nhất ở text đầy đủ (+0,1621), rồi `name` (+0,0952), `head4` (+0,0869), `head3_color` (+0,0690). Ở A text `name` (0,5745) cao hơn text đầy đủ (0,5545), ở B thì ngược lại (0,6697 so với 0,7166): PhoBERT đóng băng không khai thác được mô tả dài.
- **I→I gần như không đổi.** A hơn B 0,0099 ở nhóm R@10 (và nhỉnh ở R@1, R@5); với 806 truy vấn và một lần chạy mỗi cấu hình, không nên diễn giải. CLIP ảnh đã tốt từ epoch 1 (6.3) nên mở hai block cuối chưa cho lợi ích ở I→I.
- **Loss.** B có train loss và val loss thấp hơn rõ (val 2,1563 so với 2,7218) nhưng val − train của B (1,2397) lớn hơn A (0,8366). Hai loss đo theo hai điều kiện (train có 50% text ngắn và dropout; val text đầy đủ, không dropout), cùng cách đo cho hai cấu hình nên so sánh được, nhưng không đọc như độ lệch tổng quát hóa tuyệt đối.
- **Hội tụ.** A không bị early stopping (tốt nhất epoch 27, ba epoch cuối không cải thiện nhưng chưa đủ `patience = 5`), scheduler chạy hết kế hoạch và learning rate xuống dưới 3% đỉnh ở epoch 27 (154 bước/epoch, warmup 308, tổng 4.620 bước). Val loss A gần phẳng (2,7314 ở epoch 22, 2,7213 ở epoch 30), một phần do learning rate gần 0, nên chưa kết luận A chạm trần dung lượng. B dừng ở epoch 21, learning rate chưa giảm hết (cùng lý do 6.1).
- **Thời gian.** A nhanh hơn B ≈ 31 giây/epoch (68,3 so với 99,4) vì không lan truyền gradient qua backbone, nhưng chạy nhiều epoch hơn nên tổng train + val của A (47,5 phút) **lớn hơn** B (43,7 phút). "Tổng" trong CSV là tổng `train_sec + val_sec`, không gồm khởi tạo và lưu checkpoint; dòng cuối log `train.py` đo thời gian thực cả vòng lặp: 53,9 phút (A) và 49,1 phút (B). Phần chênh 6,4 phút (A: 53,9 − 47,5) và 5,4 phút (B: 49,1 − 43,7) nhiều khả năng là chi phí lưu hai checkpoint (≈ 892 MB/file) mỗi epoch (chưa kiểm bằng thí nghiệm riêng); notebook không in tên GPU ở các ô đã lưu nên chênh thời gian chỉ gần đúng.

#### 9.12.4 NDCG@10 trên 200 truy vấn: không đánh giá cho Cấu hình A

Quyết định 02/12/2026: **bỏ NDCG@10 của Cấu hình A** và so A với B bằng Recall nhóm trên val (9.12.3).
- Lý do: pool gán nhãn (9.8) lập từ tám run đã đóng băng; run của A là hệ thống thứ chín, không được gán nhãn, nên `judged@10` của A nhỏ hơn 1 và NDCG@10 của A không so được với B.
- Không chạy lại V8 cho B: run của B là bộ đã đóng băng (9.8), chạy lại trên GPU khác sẽ khác hash. NDCG@10 của B (dual-encoder 0,3647; ViMFR 0,5142) nằm ở Bảng 4.7 (9.10).
- `bang_4_11_ndcg.csv` bỏ khỏi báo cáo.
- Mã đã sửa theo: `train_colab_CH3.ipynb` bỏ mục NDCG@10 (không còn `RUN_NDCG`, không gọi V8/V11, không ghi vào `results/runs/`); `make_train_ch3_colab_zip.py` chỉ gói phần eval khi có `--with-eval` (mặc định tắt, không gói file `.run` nào). Việc này cũng làm hết điểm 50.

#### 9.12.5 Giới hạn

- **Một lần chạy mỗi cấu hình, không seed toàn cục** (chỉ `GroupBatchSampler` có seed; khởi tạo head, dropout, augment ảnh, thứ tự lấy mẫu vẫn ngẫu nhiên). Chênh nhỏ (I→I −0,0099) không diễn giải được; chênh +0,07 đến +0,16 ở T→I lớn hơn nhiều mức nhiễu có thể có, nhưng chưa có số đo nhiễu để khẳng định.
- Số Recall đều trên val, cũng là tập chọn epoch, nên hơi lạc quan cho cả hai; val nhiều cụm anh em (4.3) nên không so trực tiếp với test ở mục 8. Chưa có `evaluate.py` trên test cho checkpoint A.
- Hai cấu hình dừng ở hai điểm khác nhau của lịch learning rate nên "A kém hơn" lẫn một phần chi tiết lịch huấn luyện.
- Không có NDCG@10 cho A (9.12.4): so sánh A và B chỉ bằng Recall nhóm trên val.
- Chưa chạy Cấu hình C.

## 10. Độ trễ và vận hành

### 10.1 Độ trễ của V8 và khảo sát K1 (Colab T4 và CPU)

`run_vimfr.py` ghi `latency.csv` từng truy vấn một (batch 1, như phục vụ thật): 195 dòng sau khi bỏ 5 truy vấn đầu làm nóng GPU, có `torch.cuda.synchronize()` trước khi bấm giờ ở bước chạy GPU. Cột: `t_encode_ms` (chuẩn hóa, tách từ VnCoreNLP, mã hóa truy vấn bằng nhánh text), `t_faiss_ms` (top-K trong `IndexFlatIP`; số vector = số sản phẩm Test có ảnh, 1.449 nếu không thiếu ảnh, `log_A.md` ghi `index.ntotal`), `t_rerank_ms` (cross-encoder chấm K cặp trong một batch), `total_ms`. Lần V8 01/12/2026 13:43 (Colab T4, fp16, K1 = 50, 195 mẫu) cho trung vị 148,8 ms, P95 191,3 ms (9.7.4). Khảo sát K1 (Bảng 4.14, 9.11.4) đo lại bốn giá trị K1; ở K1 = 50 (mặc định ViMFR): GPU T4 trung vị **147,0 ms**, P95 **187,6 ms**; CPU (fp32) trung vị **27,7 giây**, P95 **39,7 giây**.

Độ trễ do cross-encoder quyết định, tăng gần tuyến tính theo K1: khoảng 2,7 ms mỗi ứng viên trên GPU và 0,57 giây mỗi ứng viên trên CPU (9.11.4). P95 ở K1 = 50 (187,6 ms) đạt yêu cầu < 2 giây/truy vấn trên GPU; trên CPU không cấu hình K1 nào đạt (K1 = 10: trung vị 4,7 giây, P95 6,5 giây).

**Giới hạn khi dẫn số.** Đo trên Colab T4, chạy trực tiếp trong Python, chưa phải cấu hình triển khai và chưa qua API: không gồm HTTP, đọc và mã hóa ảnh truy vấn, nối danh mục, lọc, phân trang. FAISS đo trên gallery Test 1.449 vector, chưa đo trên 14.470 vector của serving. Số đầu cuối qua API: mục 10.2. Mỗi cấu hình K1 chỉ đo một lần; lượt GPU và CPU chạy ở hai phiên khác nhau.

### 10.2 Vận hành và kiểm tra serving

```powershell
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
python data/annotation/check_serving_parity.py --n 200 --expect-run-sha 974c006e90a7
python data/annotation/measure_api_latency.py --n 100     # cửa sổ khác, sau khi API đã báo "Engine ready"
```

**`check_serving_parity.py`.** Tùy chọn `--queries` (mặc định `queries_200_checked.csv` nếu có, cùng quy tắc `queries_path()`), `--test`, `--run` (mặc định `results/runs/vimfr.run`), `--n` (mặc định 5), `--tol` (mặc định 1e-2), `--expect-run-sha` (tiền tố sha256 mong đợi của file `.run`; lệch thì tính là lệch). Script in tên file `.run` kèm sha256 và tên file truy vấn. Bước 1 so `seg_utils.segment_text` với `preprocess_query` trên mọi truy vấn. Bước 2 chấm lại `n` truy vấn đầu, đạt khi |Δscore| ≤ `tol` và top-10 giữ thứ tự. Có lệch thì thoát mã 1. Script import `seg_utils` từ cùng thư mục `data/annotation/`.

**`measure_api_latency.py`.** Chỉ dùng thư viện chuẩn. Tùy chọn `--url`, `--queries` (mặc định bản `_checked` nếu có), `--n` (100), `--warmup` (5), `--out` (mặc định `results/logs/api_latency.csv`, **bị ghi đè mỗi lần chạy**). Ghi thêm `<out>.health.json` (kết quả `/api/health`, ghi lại điều kiện đo). Chạy kịch bản `rerank` rồi `no_rerank` trên cùng truy vấn, báo trung vị, P95, lớn nhất phía client và trung vị, P95 phía server. Thoát mã 1 nếu API không phản hồi ở `/api/health` hoặc không truy vấn nào được rerank.

**Notebook và đóng gói Colab.** `make_parity_colab_zip.py` tạo `vimfd-parity.zip` (3.2). `data/annotation/parity_latency_colab.ipynb` (15 ô, gồm ô markdown; Colab T4) chạy: cấu hình (`ZIP_PATH`, `OUT_DIR = MyDrive/thesis/parity_out`, `TAG`, `EXPECT_RUN = 974c006e90a7`, `N_PARITY = 200`, `N_LAT = 100`); kiểm GPU; giải nén; cài `transformers==4.57.6`, `fastapi`, `uvicorn`, `faiss-cpu`, `py_vncorenlp`, Java 17; ghi `env_<TAG>.json` (hash `vimfr.run`, fingerprint checkpoint và index); chạy parity; khởi động API bằng `subprocess.Popen` và chờ `/api/health`; đo độ trễ; tóm tắt ra `api_latency_summary_<TAG>.csv`; lưu log server và dừng API. Quy tắc đo sạch: khởi động API mới trước mỗi lần đo (bộ nhớ đệm cross-encoder trống) và đổi `TAG` để không ghi đè. Kết quả nằm ở `MyDrive/thesis/parity_out/`: `parity_<TAG>.log`, `latency_<TAG>.log`, `api_latency_<TAG>.csv`, `api_latency_summary_<TAG>.csv`, `api_latency_<TAG>.health.json`, `env_<TAG>.json`, `api_server_<TAG>.log`.

**Log khởi động đã ghi nhận (30/11/2026).** Máy local Windows, CPU: `cross_encoder_best (epoch 5, val_loss=0.1572), fp16=False`, `Engine ready: 14470 products (image index), pipeline=ViMFR 2 giai đoạn, K1=50`, khởi động khoảng 18 giây. Colab T4: cùng kết quả với `fp16=True, max_length=256`.

**Kiểm tra khớp V8** (`check_serving_parity.py --n 200 --expect-run-sha 974c006e90a7`, Colab T4, fp16, 02/12/2026 lúc 09:18 theo log; `parity_gpu_t4.log`):
- `vimfr.run` có sha256 `974c006e90a7`, đúng bản đóng băng (9.8); file truy vấn là `queries_200_checked.csv`; fingerprint checkpoint và index cùng là `0577536cbc278a14f0402225ab8b572b` (`env_gpu_t4.json`).
- Bước 1: tách từ của V8 (`seg_utils`) và của API (`preprocess_query`) lệch **0/200** truy vấn.
- Bước 2: `Reranker` của serving chấm lại cả 200 truy vấn (50 ứng viên mỗi truy vấn, fp16): 200/200 dòng OK, |Δscore| tối đa 0,00000 (làm tròn 5 chữ số), top-10 giữ nguyên thứ tự, dịch hạng tối đa 0. Kết luận của script: khớp V8.
- Đây là lần parity duy nhất đối chiếu với đúng `vimfr.run` đóng băng (hash được kiểm bằng `--expect-run-sha`).
- Phạm vi: xác nhận **giai đoạn 2** và **bộ tách từ**. Chưa kiểm giai đoạn 1 (`_enc_text` của engine so với V8, điểm 31b). Mức lệch bằng 0 là do cùng loại GPU và thư viện với lần tạo `vimfr.run`; trên GPU khác có thể lệch cỡ 1e-3 mà thứ hạng vẫn đúng.

**Môi trường đo GPU** (`env_gpu_t4.json`, 02/12/2026): Tesla T4 (15.360 MiB, driver 580.82.07), Python 3.13.16, torch 2.14.1+cu130, CUDA 13.0, transformers 4.57.6, faiss 1.16.0, `CE_ENABLED = true`, `CE_TOP_K = 50`, `CE_FP16 = true` (khớp `config.py`: `CE_MAX_LENGTH = 256`, `CE_BATCH_SIZE = 50`). `api_server_gpu_t4.log` có dòng TensorFlow "Could not find cuda drivers": dòng này do một thư viện phụ in ra, không phải PyTorch; `/api/health` báo `device = cuda` và cross-encoder `fp16 = true`. Log ghi 200 lệnh `POST /api/search` đều trả 200 OK.

**Độ trễ end-to-end qua API, lần đo trên GPU** (`measure_api_latency.py`, Colab Tesla T4, fp16, 02/12/2026 khoảng 09:20, ngay sau parity trong cùng phiên): API và script đo chạy trên cùng máy Colab, gọi qua `127.0.0.1:8000` (không có độ trễ mạng); API khởi động mới (bộ nhớ đệm trống); `/api/health` báo `cuda`, 14.470 sản phẩm, checkpoint `best_short_29112026.pt`, pipeline 2 giai đoạn, `rerank_top_k` 50. 100 truy vấn đầu của `queries_200_checked.csv`, bỏ 5 lần đầu (95 mẫu), trang 1, 12 sản phẩm.

| Kịch bản | Mẫu | Truy vấn được rerank | Client trung vị / P95 / lớn nhất (ms) | Server (`took_ms`) trung vị / P95 (ms) |
|---|---:|---:|---|---|
| `rerank` (ViMFR 2 giai đoạn) | 95 | 100/100 | 187,5 / 253,8 / 285,7 | 184,1 / 248,6 |
| `no_rerank` (chỉ dual-encoder) | 95 | 0/100 | 21,5 / 49,7 / 55,3 | 18,6 / 41,1 |

- **Đạt yêu cầu < 2 giây/truy vấn trên GPU** ở cả hai kịch bản, biên rộng (lớn nhất 285,7 ms khi có rerank).
- Rerank chiếm khoảng 166 ms ở trung vị (187,5 trừ 21,5), tức ≈ 3,3 ms mỗi cặp trong 50 cặp qua API, cao hơn độ dốc ≈ 2,7 ms mỗi ứng viên của khảo sát K1 (9.11.4); hai lần đo thuộc hai phiên và hai cách tính (hiệu hai trung vị so với độ dốc theo K), nên chỉ coi là cùng bậc độ lớn.
- Trung vị phía server khi có rerank (184,1 ms, gallery 14.470, qua API) cao hơn K1 = 50 của khảo sát K1 (147,0 ms, gallery 1.449, chưa qua HTTP) khoảng 37 ms; hai phiên Colab T4 khác nhau, mỗi cấu hình đo một lần, nên không suy ra nguyên nhân.
- Phạm vi: một máy Colab T4, localhost, một client tuần tự, truy vấn thuần chữ.

**Độ trễ end-to-end qua API, lần đo trên CPU** (`measure_api_latency.py`, `api_latency.csv`, `api_latency.health.json`; ngày chạy không ghi trong file): API chạy trên máy local, **CPU, fp32** (`/api/health`: `device = cpu`, `fp16 = false`), 14.470 sản phẩm; **200 truy vấn mỗi kịch bản** (bỏ 5 lần đầu, còn 195 mẫu), gọi `POST /api/search` bằng HTTP (trang 1, 12 sản phẩm), API khởi động mới để bộ nhớ đệm trống; kịch bản `rerank` chạy trước.

| Kịch bản | Mẫu | Truy vấn được rerank | Client trung vị / P95 / lớn nhất | Server (`took_ms`) trung vị / P95 |
|---|---:|---:|---|---|
| `rerank` (ViMFR 2 giai đoạn) | 195 | 200/200 | 14,28 / 23,90 / 33,32 giây | 14,27 / 23,82 giây |
| `no_rerank` (chỉ dual-encoder) | 195 | 0/200 | 302,7 / 505,5 / 1.062,0 ms | 294,4 / 498,7 ms |

- **Không đạt yêu cầu < 2 giây khi có rerank trên CPU:** trung vị 14,3 giây, P95 23,9 giây, lớn nhất 33,3 giây. Giai đoạn 1 một mình đạt (lớn nhất 1,06 giây, trung vị 0,30 giây); phần rerank chiếm khoảng 14 giây (hiệu hai trung vị), tức ≈ 0,28 giây mỗi cặp trong 50 cặp.
- Chi phí HTTP và FastAPI nhỏ: client trừ server khoảng 9 ms ở trung vị (rerank) và 8 ms (no_rerank).
- Chưa ghi cấu hình CPU, tải máy và phiên bản thư viện của lần đo này (điểm 3, 45), nên khi dẫn số phải nêu rõ đây là một lần đo trên một máy. Khảo sát K1 trên CPU Colab ở K1 = 50 cho trung vị 27,7 giây (9.11.4): cùng bậc chục giây, hai CPU khác nhau.
- So GPU: trung vị có rerank nhanh khoảng 76 lần (14.277 ms so với 187,5 ms) và không rerank khoảng 14 lần (302,7 ms so với 21,5 ms).
- Số CPU chỉ nêu để cho thấy cross-encoder cần GPU. Khi báo cáo cần nêu điều kiện đo (CPU, fp32).
- Cả hai lần đo chỉ gồm truy vấn thuần chữ, một client tuần tự: chưa đo truy vấn có ảnh, nhiều client đồng thời (khóa luồng của reranker xếp hàng các request) và truy vấn lặp (có bộ nhớ đệm).

**Trạng thái:** API chạy trên máy local và truy cập được từ máy khác cùng mạng qua `http://<ip>:8000` (bind `0.0.0.0`); chưa triển khai production. Khi báo cáo ghi "API REST bằng FastAPI, chạy local, chưa triển khai production". Để lên môi trường thật cần (theo đánh giá, chưa kiểm chứng trong mã): hosting chạy liên tục có tên miền và HTTPS (Nginx/Caddy); môi trường có Java (VnCoreNLP), `vncorenlp/`, checkpoint dual-encoder, cross-encoder, index, ảnh và **GPU**; giới hạn CORS (hiện `allow_origins=["*"]`); xác thực và rate limit (endpoint tìm kiếm có xử lý ảnh và rerank, nặng; tham số `rerank` hiện mở cho mọi client); **một worker** (mỗi worker nạp model, embedding, cross-encoder và JVM riêng, bộ nhớ đệm cũng riêng từng worker); tự khởi động lại và theo dõi `/api/health` (systemd hoặc Docker); build lại index và khởi động lại API mỗi khi đổi checkpoint hoặc split.

## 11. Hạn chế và việc còn mở

Các mục khác dẫn tới đây bằng "điểm N". **Hạn chế xuyên suốt:** 75,4% nhãn chỉ một người gán và hướng dẫn gán đổi từ v1 đến v1.3 trong lúc gán (9.9); mỗi cấu hình mô hình chỉ chạy một lần, không seed toàn cục; hệ thống chạy local, chưa triển khai production. Chỉ số benchmark đã tính lại trên bộ nhãn mới (02/12/2026); khảo sát K1, đo độ trễ API và kiểm khớp serving đã chạy lại (02/12/2026).

**Cách phân loại các điểm.** Lỗi đã biết: 32 đến 34 (serving) và 35, 36 (đóng gói). Docstring và comment lỗi thời: 5, 13, 15, 16, 25(b). Điểm 41 đến 50 bổ sung sau rà soát 01/12/2026; điểm 51 đến 56 bổ sung khi làm lại benchmark (02/12/2026: cài đặt BM25, hướng dẫn gán nhãn, dọn file, README `evaluation/`, kế hoạch phân tích, nhãn hệ thống); điểm 57 và 58 là comment và log của lần đo 02/12/2026. Điểm 28, 48 và 50 đã giải quyết. Các điểm còn lại là việc còn mở hoặc điều cần ghi khi báo cáo.

**Dữ liệu và dual-encoder (mục 4 đến 8)**
1. Soát 54 nhãn category nghi sai (`validation_flags.csv`); quyết định có dùng mean/std riêng của bộ dữ liệu (nếu đổi phải train lại và build lại index); ghi rõ val có 27,4% sản phẩm chỉ có tên và màu (train 21,7%). Số 387 sản phẩm test chỉ có tên và màu (4.3) và 309 sản phẩm mô tả rỗng (9.2) đo theo hai định nghĩa khác nhau.
2. Giá rỗng hoặc không hợp lệ: xử lý tường minh, hoặc ghi rõ mức tin cậy của lọc và sắp xếp theo giá (kiểm định không có mục nào về giá). Số đã đếm: `price.current` rỗng ở 19 sản phẩm val và 13 sản phẩm test; chưa đếm train.
3. `requirements.txt`: có dòng `Callable` (không phải thư viện), `openpyxl` khai báo hai lần, không ghim phiên bản, thiếu `numpy` (engine nhân ma trận bằng numpy) và gói của V7, V8 (`rank_bm25`, `sentence-transformers`, `timm`; `underthesea` chỉ cần nếu chạy phần so sánh của `check_segmentation.py`); `measure_api_latency.py` không cần `requests`. Ràng buộc phiên bản của ViCLIP-OT: mục 12. Phiên bản đã dùng: `transformers` 4.57.6 (9.7.2), `huggingface-hub` 0.36.2 (9.11.4); ghim bản local bằng `pip freeze`. Phiên Colab T4 ngày 02/12/2026 đã ghi (`env_gpu_t4.json`): Python 3.13.16, torch 2.14.1+cu130, CUDA 13.0, driver 580.82.07, transformers 4.57.6, faiss 1.16.0, huggingface-hub 0.36.2 (xung đột phiên bản với gradio, diffusers của Colab, không ảnh hưởng chạy). Chưa ghi phiên bản Python, torch và cấu hình CPU của máy local (cần cho số đo CPU ở 10.2).
4. Số đo độ dài token của ô kiểm tra trong `train_colab.ipynb` (p50 132, p90 150, p99 164, max 197) lấy từ 1.000 sản phẩm **đầu** của `train.jsonl` (không ngẫu nhiên), còn `data_validation.py` đo toàn bộ train (p50 118, p99 174, max 253; 4.3); hai số không so trực tiếp. Cả hai đều không có text vượt 256 token.
5. Docstring và comment lỗi thời: `evaluate.py` (dòng chạy `python -m <đường.dẫn.module>.evaluate` là chỗ giữ chỗ, lệnh thực tế `python src/training/evaluate.py`); `train.py` (comment chọn epoch còn ghi "mặc định T→I mức nhóm" trong khi mặc định là `mix`; `log_path` mặc định `results/loss_log.csv` tính theo thư mục hiện hành; `AltImageDataset` dùng `T.Resize` mặc định bilinear còn `dataset.py` dùng BICUBIC, không ảnh hưởng vì ảnh đã 224×224; khóa checkpoint `val_recall10` thực chất là điểm của `--select`); `evaluation_metrics.py` (docstring còn nhắc V11 và các script `t4_*`, nay là `evaluation/tables/*`); `cross_encoder.py` (nhắc `v8_run_vimfr.py`, nay `run_vimfr.py`); `build_index.py` (ví dụ lệnh còn `best_short_24112026.pt`; câu "engine/evaluate dùng fp16 lúc truy vấn" sai, cả hai chạy fp32); `engine.py` (comment còn số 14.470 cố định); `data_validation.py` còn ghi `python data_validation.py`. Câu "seed cố định 42 xuyên suốt" chỉ đúng cho `GroupBatchSampler` (seed 42 cộng số epoch).
6. Chưa có log `build_index` của lần build hiện hành (thời gian, smoke test); log lần train B không in dòng `freeze_config`.
7. Manifest tái lập (nguồn, hash dữ liệu, thời điểm crawl, split seed, phiên bản preprocessing, hash checkpoint, lệnh build) để tránh index lệch checkpoint (mục 7); kiểm thử tự động cho catalog, fingerprint, index, API, evaluator, metadata thiếu.
8. Mục 8: khi báo cáo dùng gallery full và mức nhóm làm số chính, kèm mức sản phẩm và test-only (ghi cỡ gallery 1.449), và ghi rõ I→I chỉ có 766/1.449 sản phẩm test có ảnh phụ. Chênh lệch giữa các biến thể text đọc theo CI riêng từng số.
9. `dataset.py`: `make_short_text` luôn gọi `rng.randint(2, 7)` kể cả với biến thể tất định (`name`, `head4`, `head3_color`), nên mỗi lần validate tiêu thụ trạng thái của `random` toàn cục; không đổi kết quả validate nhưng làm dòng số ngẫu nhiên lúc train phụ thuộc số lần validate (không có seed toàn cục, 6.1). `load_jsonl` đọc bằng `utf-8` còn các script `make_*_zip` đọc `utf-8-sig`; `train/val/test.jsonl` không có BOM.
10. `data_validation.py`: docstring nói `common.py` không còn xuất `phash` và kiểm định tính pHash từ file ảnh, nhưng mọi ảnh trong jsonl vẫn có trường `phash` (5.267/5.267 val, 3.857/3.857 test); xác nhận `build_splits.py` dùng pHash từ trường này hay từ file ảnh, và cập nhật docstring. Ngưỡng cảnh báo trong mã: ảnh gần trùng WARN 0,5% và FAIL 3%, ảnh hoặc text trùng hệt WARN 2%, tên trùng split trước WARN 10%, text chỉ có tên và màu WARN 25%, có `colors` nhưng text không có màu WARN 15%.

**Cross-encoder (mục 9.3 đến 9.5)**
11. Log V3, V4, V5 và V8 gom vào `results/logs/log_A.md`; `log_v5.md` và `log_v6.md` là bản sao do notebook chép cả `results/logs` (chi tiết: 9.5.1; log V6 là `ce_train.md`). Nên mỗi bước ghi log riêng.
12. `make_cross_encoder_colab_zip.py` đóng gói cả `ce_pairs_*_DRYRUN.csv` (≈ 15 MB); xóa trước khi đóng gói (về `.gitignore`: điểm 36).
13. Docstring lỗi thời: `pseudo_queries/check_segmentation.py` (lệnh đúng `python -m data.annotation.pseudo_queries.check_segmentation`), `mine_hard_negatives.py` (còn ghi `best_short_24112026.pt`), `make_cross_encoder_colab_zip.py` (ví dụ `--ckpt` còn `best_24112026.pt` và tham số này không có tác dụng; zip đặt ở `MyDrive/vimfd/` trong khi notebook đọc `MyDrive/thesis/vimfd-cross-encoder.zip`), notebook `vimfd_cross_encoder_colab.ipynb` ô 6 và 12 (checkpoint dự phòng; `VIMFD_DE_CKPT` không còn được đọc), docstring V3 đến V6 còn nhắc "kế hoạch 5.x", "mục 12".
14. `pseudo_queries/` và `cross_encoder_training/` cần `__init__.py` để `python -m` chạy được.

**Baseline, V8 và độ trễ (mục 9.7, 10)**
15. V7 và V7b ghi `results/logs/log_B.md`; V8 ghi `latency.csv` và nối mục V8 vào `log_A.md` (đã đối chiếu mã); docstring `run_vimfr.py` không nhắc việc ghi `log_A.md`; docstring ba script cần sửa cho khớp.
16. Docstring lỗi thời ở `run_baselines.py`, `run_vimfr.py`, `audit_translation_loss.py` (còn nhắc `queries_200.csv`, `v8_run_vimfr_1.py`, "kế hoạch mục 6", `data/annotation/seg_utils.py`; riêng `run_vimfr.py` còn ghi "mục 12 / log", "mục 3.2, 7" và liệt kê đầu vào `queries_200.csv` trong khi mã dùng `U.queries_path()`) và notebook `vimfd_benchmark_colab.ipynb` ô 3 (yêu cầu torch khác môi trường đã chạy).
17. `--sample5` của `run_baselines` có thể ghi đè `translations.csv`; chưa thấy cơ chế bảo vệ ở phần mã đã đọc, cần đọc hàm dịch trước khi đóng.
18. V7b là phép kiểm từ điển; 98 thuộc tính `unchecked` và 42 truy vấn có cờ cần rà trước khi dẫn số (9.7.3).
19. V8 chỉ ghi vào `log_A.md` thiết bị, GPU, torch, `index.ntotal`, fp16, số truy vấn và độ trễ; không ghi tên hay sha256 checkpoint dual-encoder, cũng không ghi `best_epoch`, `val_loss` của cross-encoder (chỉ in ra màn hình). sha256 checkpoint chỉ có trong `index/experiments/test/ckpt_fingerprint.json`.
20. `run_vimfr.py` định nghĩa lại lớp `CrossEncoder` trong file và chạy ở mức module (không có `main()`), nên không import để kiểm thử và dễ lệch ngầm với `src/models/cross_encoder.py` và `src/serving/reranker.py`; serving rerank khớp V8 ở giai đoạn 2 (`check_serving_parity.py`, mục 10.2; cùng K = 50, chỉ dùng điểm cross-encoder). V5 và V8 cùng đọc `config.CHECKPOINT_BEST` nên chỉ nhất quán nếu `config.py` không đổi giữa hai lần chạy. `reranker.py` dùng `load_cross_encoder` của `src/models/cross_encoder.py`; `run_vimfr.py` đã đối chiếu: lớp trong file có cùng cấu trúc như mục 5, `max_length = 256`, `truncation=True`.
21. `viclip_ot` tập trung bất thường (792 sản phẩm khác nhau; một sản phẩm đứng top-50 của 126/200 truy vấn). Chưa chạy đối chứng (`--viclip-seg`, torch trong khoảng model card); ghi nhận như hạn chế, không quy nguyên nhân.
22. Thiết kế cần nêu ở phần hạn chế của báo cáo: `bienc_text` tách từ truy vấn bằng `pyvi` còn văn bản sản phẩm là `text_seg` (VnCoreNLP), theo hướng dẫn của model; `make_benchmark_colab_zip.py` cố ý không gói `translations.csv` nên mỗi lần chạy Colab dịch mới.

**Chỉ số và phân tích Chương 4 (mục 9.8 đến 9.11)**
23. `compute_benchmark_metrics.py`: `worst30.csv` gồm 30 truy vấn ViMFR thấp nhất (11 truy vấn điểm 0 và 19 truy vấn thấp nhất tiếp theo); cần lưu ý nếu số truy vấn điểm 0 vượt 30. So sánh có cặp trong script chỉ kiểm `ci[0] > 0` (một phía).
24. `manual_cause` của Bảng 4.10 đã điền đủ 11 dòng (9.11.1); còn việc đối chiếu các khẳng định về nội dung sản phẩm với `test.jsonl` trước khi dẫn (id ở Q044 đã sửa thành `lazada_13355483236`). Log huấn luyện của B là `results/train_loss_log.csv`, của A là `checkpoints/configA_29112026/loss_log.csv`; `plot_training_curve.py` đặt mặc định `results/loss_log.csv` nên phải truyền `--log`.
25. Khảo sát K1 và `evaluation/`: (a) `k_sweep.ipynb` có hai cặp ô trùng (ô 8 và 9, ô 11 và 12) mang output của lượt GPU và CPU, giữ nếu cố ý lưu cả hai output; hai file `k_sweep_summary.csv` không phân biệt thiết bị theo tên, chỉ theo cột `device` (`gpu_t4`/`cpu`); (b) docstring `k_sweep_summary.py` ghi tập truy vấn lấy từ `queries_200.csv` trong khi mã ưu tiên `queries_200_checked.csv`; (c) `CE_TOP_K` phải khớp K1 được chọn; (d) `evaluation/README.md` ghi "chỉ cần numpy, matplotlib, pillow" nhưng K1 cần dữ liệu từ lượt Colab; nên tách nhóm chạy local và nhóm chạy Colab; (e) `k_sweep_table.csv` lấy chất lượng từ lượt GPU (fp16) và độ trễ từ cả hai lượt, lượt CPU (fp32) lệch chất lượng tối đa 0,004 NDCG@10: cần ghi chú dưới Bảng 4.14.
26. `lint_queries.py`: `labeling.md` không có mục lint, nên chưa có số lỗi, cảnh báo trên bản `_checked`; chạy lại và ghi kết quả. `skipped_reason` rỗng ở cả hai file `seeds_*.xlsx` (không còn việc rà).
27. Khi báo cáo, nêu rõ sản phẩm Test mô tả rỗng bị loại khỏi hạt giống nhưng vẫn nằm trong corpus xếp hạng, và hạt giống lệch về nội địa (40% so với 27,0% của Test).
28. (Đã giải quyết 02/12/2026) Pool nay lập từ đúng tám run đã đóng băng; `judged@10` = 1,0 ở mọi hệ thống (9.8). Recall vẫn là tương đối theo pool. Đã tính lại V11 và các bảng (02/12/2026).
29. Dùng `qrels_graded.txt` cho NDCG@10 chính (gain 2^nhãn − 1), `qrels_strict.txt` và `qrels_broad.txt` cho Recall/MRR; gắn tên phiên bản qrels và cột `judged@10` vào mọi bảng.

**CH3 (mục 9.12)**
30. Chưa có số test cho checkpoint A; chưa chạy Cấu hình C. Notebook ghi kết quả A vào `MyDrive/vimfd-train/configA_29112026/` còn repo đặt ở `checkpoints/configA_29112026/`; `checkpoints/A_s42/` và `B_s42/` (chỉ có `loss_log.csv` và `summary.json`, trong khi `train.py` ghi `run_meta.json`) không do luồng này tạo ra, cần xác nhận nguồn gốc. `make_train_ch3_colab_zip.py`: tên zip mặc định `vimfd-train.zip` trùng zip của `make_train_colab_zip.py`; chạy với `-o vimfd-train-ch3.zip` và đổi `ZIP_PATH` ở ô 3 (zip đã gồm ảnh, `IMAGES_ZIP_PATH = None`). Notebook lưu nhiều output "LOAD REPORT" lặp lại (xóa trước khi đưa vào repo) và `FutureWarning` ở ô 20 (dùng `.iloc[0]`).

**Serving (mục 2, 10.2)**
31. Việc còn lại: (a) đo độ trễ với truy vấn có ảnh và nhiều client đồng thời; (b) kiểm khớp giai đoạn 1 (embedding truy vấn của engine so với V8; V8 mã hóa bằng `autocast` fp16 với `padding=True`, engine chạy fp32 và pad đến 256, nên top-50 có thể lệch nhẹ); (c) đếm số sản phẩm thiếu giá (điểm 2); (d) kiểm thử tự động cho engine, API, catalog (điểm 7) và thử giao diện trên trình duyệt; (e) `_enc_text` pad đến 256 token cho truy vấn ngắn, nếu đổi phải chạy lại parity; (f) dọn hằng số không dùng trong `config.py` (`BATCH_SIZE_CPU`, `GALLERY_MODE`, `RANDOM_SEED`, `API_HOST`, `API_PORT`, `TOP_K`, `MAX_TOP_K`, `PRODUCT_META_FIELDS`; `grep` trước khi xóa); (g) API chưa có xác thực, rate limit; CORS mở.

**Lỗi phát hiện khi đọc mã serving (chưa sửa)**
32. `ui.js`/`main.js`: thẻ từ `/similar` có `score_image` nên khi mở chi tiết hiện "Hình ảnh sản phẩm gần với ảnh mẫu bạn đã tải lên" dù người dùng không tải ảnh. `sim.forEach(... S.byId.set)` còn ghi đè điểm của sản phẩm đã có trong kết quả tìm. Hướng sửa: không ghi đè mục đã có, và đánh dấu thẻ tương tự để dùng câu giải thích riêng.
33. `engine.py`: sắp xếp "Giá tăng dần" không có bộ lọc giá đưa sản phẩm giá 0 ("Liên hệ") lên đầu. Hướng sửa: luôn xếp giá 0 xuống cuối.
34. `catalog.extract_colors` không chuẩn hóa Unicode, mà `engine` gọi nó trên truy vấn thô (trước `clean_text`): chữ tiếng Việt dạng tổ hợp (NFD) không được nhận màu (đã chạy thử: "áo khoác trắng" NFC ra `trắng`, NFD ra rỗng). Hướng sửa: chuẩn hóa NFKC trong `extract_colors` và `strip_colors`.

**Đóng gói và repo (mục 3.1)**
35. Quy tắc chọn ảnh đại diện lặp ở năm script với ba cách khác nhau: `make_k_sweep_colab_zip.py` đúng quy tắc (lọc ảnh có `local_path`, rồi `is_featured`, rồi `position` nhỏ nhất); `make_train_colab_zip.py` và `make_train_ch3_colab_zip.py` bỏ tiền tố `images/` nhưng gói mọi ảnh; `make_benchmark_colab_zip.py` và `make_cross_encoder_colab_zip.py` sắp xếp rồi lấy phần tử đầu mà không lọc `local_path` trước, và dùng `x.get("position", 9999)` (lỗi nếu `position` là `None`); `make_parity_colab_zip.py` đã sửa (02/12/2026): bỏ tiền tố `images/`, mặc định chỉ gói ảnh đại diện (`--all-images` gói mọi ảnh); còn lại các script khác. `run_vimfr.py` và `queries_utils.py` cũng có bản riêng: sắp xếp không lọc `local_path`; `run_vimfr.py` thử `local_path`, `ROOT/local_path`, `PROCESSED_DIR/local_path` mà không bỏ tiền tố `images/` (đúng chỉ khi `PROCESSED_DIR` là thư mục chứa `images/`, chưa kiểm `config.py`); `position = None` có thể gây lỗi so sánh. Nên gom vào một module dùng chung dựa trên `catalog.py`.
36. `.gitignore` không loại `*.zip` và `ce_pairs_*_DRYRUN.csv`; checkpoint dual-encoder và cross-encoder bị loại (`*.pt`, `model.safetensors`) nên cần ghi nơi lưu (Drive) trong tài liệu; cây thư mục local có `index/experiments/{train,val}/` (đã xác nhận); `index/experiments/test/` do `run_vimfr.py` tạo khi chạy và chưa có local (V8/K1 chạy trên Colab, chưa chép về); chạy lại V8 local sẽ tự dựng lại chỉ mục Test. Checkpoint dual-encoder (892.102.101 byte) chỉ có trọng số (khớp 222.980.609 tham số fp32), nên `--slim-ckpt` không làm nhẹ thêm.

**Đối chiếu với kế hoạch phân tích và hướng dẫn gán nhãn (mục 9.9, 9.11)**
37. Khoảng cách thời gian gán nhãn: `timestamp` trong `labels_long.csv` là `mtime` của file (cùng ngày 02/12/2026), không chứng minh được khoảng cách ≥ 7 ngày (plan mục 7). Cần nhật ký giao và nộp lô, hoặc ghi rõ "không đo được" ở phần hạn chế. Mốc ngày các run đã thống nhất là 01/12/2026 (9.7.5).
38. Kiểm định có cặp lệch plan: `pairwise_permutation_tests.py` dùng Bonferroni 6 so sánh và thiếu so sánh (4) ViMFR với bi-encoder văn bản. Kết luận không đổi dưới Holm (9.11.2, p của (4) = 0,00446 tính riêng ngoài script). Cần thêm (4) vào `COMPARISONS` hoặc ghi lệch plan; các dòng Recall@10, MRR@10 và n ≥ 3 ghi là thăm dò (dòng n ≥ 3 không còn ý nghĩa ở α' = 0,008333).
39. `vimfr_failure_analysis.py`: phần phân loại sơ bộ dùng cứng nhãn ≥ 1 trong khi tập truy vấn lỗi theo `RECALL_COL`; nếu báo cáo bản strict phải đổi cả hai chỗ (9.11).
40. Bổ sung các mục còn thiếu so với plan (9.9, đoạn "Đối chiếu `analysis_plan.md`"); nêu rõ ai tham gia phát triển hệ thống; ghi ngày khóa hướng dẫn (hash đã có ở 9.9); viết mô tả riêng cho `labeling_utils.py` (`HEADERS`, `label_from`, `image_paths`, `queries_path`; `image_paths` còn dùng `x.get("position", 9999)`).

**Bổ sung sau rà soát (01/12/2026)**
41. Rò rỉ theo pHash: split và `data_validation.py` cùng dùng ngưỡng 4 bit nên số 0 là hệ quả cấu trúc. Chạy `data_validation.py --near-hamming 8` (hoặc 10), ghi số ảnh gần trùng val→train, test→train+val rồi mới kết luận; ngưỡng rộng hơn sẽ tăng số ảnh gần trùng, cần đọc mắt mẫu để biết có phải rò rỉ có hại.
42. Cắt cụt ở cross-encoder: V6, V8 và serving đều dùng `max_length = 256` cho cả cặp (truy vấn + sản phẩm) với `truncation=True`, trong khi text sản phẩm riêng đã tới 253 token (4.3). Chưa đếm số cặp bị cắt ở `ce_pairs_*.csv`, V8 và serving.
43. Chưa có khuyến nghị cấu hình chạy CPU: `CE_ENABLED` bật mặc định, giao diện luôn gửi `rerank=true`, rerank trên CPU mất khoảng 14 giây/truy vấn qua API (trung vị, 200 truy vấn) và K1 = 10 vẫn 4,7 giây (trung vị; P95 6,5 giây) (9.11.4, 10.2). Cần ghi rõ: rerank cần GPU, hoặc demo CPU đặt `CE_ENABLED = False` (giao diện chưa có công tắc tắt rerank).
44. Pháp lý và giấy phép: chưa nêu điều khoản sử dụng và quyền ảnh của dữ liệu crawl (Tiki, Lazada, các shop nội địa), khoảng thời gian `crawl_date`, cũng như giấy phép của PhoBERT, CLIP, VnCoreNLP và các model baseline; cần kiểm trước khi công bố mã, dữ liệu hay checkpoint.
45. Môi trường tái lập: phần Colab T4 đã ghi (điểm 3); còn thiếu cấu hình máy local (CPU, RAM, Python, torch) và ngày chạy của lần đo CPU qua API.
46. File truy vấn không thống nhất: `check_serving_parity.py`, `measure_api_latency.py` và `make_parity_colab_zip.py` nay dùng bản `_checked` nếu có (đã sửa, 02/12/2026); còn rà các script khác trước khi báo cáo (V8, V11, K1, CH3 dùng `queries_path()`). `query_text` giống 200/200 nên chưa ảnh hưởng, nhưng `n_attrs` có thể khác sau `merge`.
47. Colab V3/V4 (9.5.3): zip không gói `vncorenlp/` và notebook không cài `py_vncorenlp`/Java, nên `RUN_V3_V4 = True` có nguy cơ lỗi ở V4; cần bổ sung bước cài hoặc ghi rõ chỉ chạy V3/V4 trên máy local.
48. (Đã giải quyết) MRR tính trên top-10 (`mrr_at_k(..., k=10)`); tên cột "MRR@10" đúng.
49. Phạm vi đối chiếu 9.11: đã đọc mã `vimfr_failure_analysis.py`, `pairwise_permutation_tests.py`, `build_table_4_8.py`, `condensed_list_metrics.py`, `k_sweep_summary.py`, `plot_*.py`; đã có CSV chính thức của Bảng 4.10, 4.12, 4.13 và bốn ảnh PNG, khớp 9.11.1 đến 9.11.3 và 9.11.5; đã có `k_sweep_table.csv` và hai `k_sweep_summary.csv` (9.11.4).
50. (Đã giải quyết 02/12/2026) CH3 không còn chạy V8/V11 nên không ghi đè `dual_encoder.run`, `vimfr.run` (9.12.4); vẫn nên chạy `freeze_systems.py --verify` trước khi báo cáo.
51. BM25: `log_B.md` ghi `rank_bm25 không có` nhưng vẫn ghi `BM25Okapi(k1=1,2, b=0,75)`; đọc `run_baselines.py` để xác nhận cài đặt BM25 trước khi mô tả (BM25 là hệ thống dẫn đầu ở benchmark hiện hành, nên cài đặt phải được mô tả chính xác).
52. Hướng dẫn gán nhãn: `guideline_v1_3.md` vẫn ghi "bản nháp, chưa khóa"; ghi ngày khóa, hash (9.9), danh sách điều khoản đổi sau lô và số cặp đã gán lại theo từng phiên bản; thu thập các file được nhắc nhưng chưa có (`attr_dictionary_v1.2.xlsx`, `type_hierarchy_v1.1.csv`, `adjudicate_queue.csv`, `seed_triage.csv`); sửa `build_guideline_tables.py` để kiểm `type_hierarchy_v1_3.csv`.
53. Dọn file: xóa `adjudication_todo.csv` cũ (còn 13 dòng); xóa `frozen_systems_cu_2911.json` và pool, nhãn của lần trước (11.681 cặp) nếu còn trong repo; đổi mặc định `--guideline-version` của `build_qrels.py` thành `v1.3`; chuẩn hóa đường dẫn trong `frozen_systems.json` (đang dùng `\\`); sửa docstring `freeze_systems.py`, `labeling_utils.py` (nhắc `check_queries.py`).
54. `evaluation/README.md` còn nói `judged@10` 0,15 đến 0,20, "61/200", Q021 và `worst30.csv` là mẫu không tệ nhất; cập nhật theo 9.10 và 9.11. Bỏ Bảng 4.13 khỏi README và bảng ánh xạ (9.11.3).
55. Plan mục 6 còn thiếu: Kendall theo người gán trên phần chồng, độ thiếu hụt pool khi bỏ từng hệ thống, phân tầng theo mô tả đầy đủ so với chỉ tên và màu.
56. Nhất quán nhãn và chú thích: đổi "Bộ mã hóa kép" thành "Dual-encoder" trong `SYSTEMS` của `build_table_4_8.py`, `plot_system_comparison.py`, `plot_ndcg_by_num_attrs.py`, `condensed_list_metrics.py` và `COMPARISONS` của `pairwise_permutation_tests.py` (hoặc đổi mục 1.1); vẽ lại Hình 4.4 bằng `plot_bm25_vs_vimfr_cases.py` bản hiện hành (tùy chọn thêm cảnh báo khi sản phẩm top-5 không có trong qrels).4 trên máy có `.run`, qrels, `test.jsonl` và ảnh.
57. `config.py`: comment của `CE_TOP_K` ghi "CPU ~21 giây (K1=50, Bảng 4.14)" không khớp số mới (27,7 giây trung vị ở khảo sát K1 trên CPU Colab, 14,3 giây qua API trên CPU local; 9.11.4, 10.2); docstring đầu file còn nhắc `rule_code_writing.txt` và `PROJECT_OVERVIEW.md` (nay `PROJECT_OVERVIEW_NEW.md`). Chỉ là comment, không đổi hành vi.
58. `api_server_gpu_t4.log` có dòng TensorFlow "Could not find cuda drivers" (thư viện phụ kéo TensorFlow vào, không phải PyTorch; GPU vẫn dùng được, 10.2). Có thể gỡ TensorFlow khỏi môi trường Colab để log sạch.

## 12. Lệnh thường dùng

Chạy từ thư mục gốc dự án (PowerShell). Script trong `evaluation/`, `src/training/`, `data/`, các `make_*_zip.py`, `check_serving_parity.py` và `measure_api_latency.py` chạy bằng đường dẫn file; các module còn lại trong `data/annotation/` và `src/indexing` chạy bằng `python -m`.

| Việc | Lệnh | Mục |
|---|---|---|
| Kiểm định dữ liệu | `python data/data_validation.py` | 4.3 |
| Train dual-encoder | `python src/training/train.py` (cờ: 6.1) | 6 |
| Build index (sau mỗi checkpoint mới) | `python -m src.indexing.build_index` | 7 |
| Đánh giá dual-encoder | `python src/training/evaluate.py --bootstrap 2000` (cờ: 8.1) | 8 |
| V0, V1, gộp, lint, kiểm định | `python -m data.annotation.benchmark_queries.bad_products`, `...make_seeds`, `...build_queries`, `...lint_queries`, `...review_queries export --round 1` / `merge --round 1` | 9.2, 9.6 |
| V3, V4, kiểm tra tách từ | `python -m data.annotation.pseudo_queries.extract_product_attributes`, `python -m data.annotation.pseudo_queries.generate_pseudo_queries`, `python -m data.annotation.pseudo_queries.check_segmentation` | 9.3, 9.4 |
| V5, V6 | `python -m data.annotation.cross_encoder_training.mine_hard_negatives` (thử: `--dry-run`), `python -m data.annotation.cross_encoder_training.train_cross_encoder` (thử: `--smoke`) | 9.5 |
| V7, V7b, V8 | `python -m data.annotation.benchmark_runs.run_baselines --only clip_vi2en`, rồi `...audit_translation_loss`, rồi `...run_baselines` (các hệ thống còn lại), `viclip_ot` riêng, rồi `...run_vimfr`; không chạy V7 và V8 cùng lúc | 9.7 |
| Đóng băng, pool, lô, QC, qrels | `python -m data.annotation.benchmark_labeling.freeze_systems --verify`, rồi `...build_pool`, `...make_batches`, `...check_label_quality [--sample-third]`, `...build_qrels`; bảng hướng dẫn: `...build_guideline_tables` | 9.8, 9.9 |
| V11 | `python -m data.annotation.benchmark_analysis.compute_benchmark_metrics` | 9.10 |
| Train Cấu hình A (CH3) | `python src/training/train.py --freeze-config A --output-dir checkpoints/configA_29112026` (thư mục phải rỗng), hoặc notebook `train_colab_CH3.ipynb` | 9.12 |
| Bảng 4.8 | `python evaluation/tables/build_table_4_8.py` | 9.11.0 |
| Bảng và hình Chương 4 | `python evaluation/tables/vimfr_failure_analysis.py`, `pairwise_permutation_tests.py`, `condensed_list_metrics.py`; `python evaluation/figures/plot_training_curve.py --log results/train_loss_log.csv`, `plot_system_comparison.py [--ci]`, `plot_ndcg_by_num_attrs.py`, `plot_bm25_vs_vimfr_cases.py` (mặc định tự chọn truy vấn; `--failure-query` chỉ khi muốn ép) | 9.11 |
| Khảo sát K1 | `python make_k_sweep_colab_zip.py`, notebook `evaluation/colab/k_sweep.ipynb`, `python evaluation/tables/k_sweep_summary.py --root results/v8_k_sweep/gpu_t4 --device gpu_t4` (và `cpu`) | 9.11.4 |
| Đóng gói Colab | `python make_<tên>_colab_zip.py` cho sáu zip (tên script, tùy chọn và nội dung gói: 3.2) | 3.2 |
| Chạy API | `uvicorn src.api.main:app --host 0.0.0.0 --port 8000` | 2, 10.2 |
| Kiểm khớp V8 của serving và đo API trên GPU | `python make_parity_colab_zip.py`, rồi chạy notebook `data/annotation/parity_latency_colab.ipynb` trên Colab T4 (parity `--n 200 --expect-run-sha 974c006e90a7`, khởi động API, đo độ trễ) | 10.2 |
| Đo độ trễ API | API đang chạy (khởi động lại trước mỗi lần đo), rồi `python data/annotation/measure_api_latency.py --n 100` | 10.2 |

Các lệnh mô tả entry point trong repository; chạy được còn phụ thuộc thư viện: `transformers` (đo token thật), Java và `py_vncorenlp` cùng thư mục model VnCoreNLP (tiền xử lý truy vấn), `pandas` và `openpyxl` (V3 đến V5, `build_queries.py`), `rank_bm25`, `scikit-learn`, `sentence-transformers`, `pyvi`, `sentencepiece`, `faiss-cpu`, `timm` (V7, V8; ViCLIP-OT cần `transformers>=4.57,<5` và `torch>=2.8,<2.10` theo model card), `underthesea` (chỉ để so sánh trong `check_segmentation.py`). Script annotation chạy từ thư mục gốc vì `seg_utils` import `src.serving.text_utils`. Sau mỗi lần đổi split hoặc checkpoint phải build lại index trước khi đánh giá hay chạy API.

## 13. Kết luận

Repository hiện có một nguyên mẫu retrieval đa phương thức ở mức nghiên cứu (thành phần: mục 1): serving hai giai đoạn chạy local, chưa triển khai production, khớp V8 ở giai đoạn 2 (10.2). Số liệu chi tiết nằm ở các mục dẫn kèm.

- **Dữ liệu (mục 4).** Qua kiểm định, không phát hiện rò rỉ giữa các split theo các khóa dùng để chia (điểm 41). Còn văn bản nghèo thông tin và 54 nhãn category nghi sai.
- **Dual-encoder (mục 6, 8).** Dùng mức nhóm và gallery full làm số chính; gallery full khó hơn nhiều test-only, và text ngắn (`head4`, `head3_color`) giảm rõ chất lượng.
- **Cấu hình A và B (mục 9.12).** Mở hai block cuối backbone (B) tốt hơn đóng băng (A) ở mọi chỉ số T→I, còn I→I ngang nhau; đo trên val, mỗi cấu hình chỉ một lần chạy, không có NDCG@10 cho A.
- **Benchmark (mục 9.5 đến 9.11).** BM25 dẫn đầu ở mọi chỉ số và hơn ViMFR có ý nghĩa thống kê; ViMFR hơn dual-encoder có ý nghĩa, hơn TF-IDF thì không. Thứ hạng từ hạng 2 trở xuống đổi theo chỉ số. `judged@10` = 1,0; 11 truy vấn không có nhãn 2.
- **Cross-encoder và K1.** K1 = 50 là mặc định: NDCG@10 tăng đơn điệu theo K1 (0,4233; 0,4408; 0,4956; 0,5142 ở K1 = 10, 20, 30, 50) nhưng Recall@10 rộng không đơn điệu và MRR@10 đạt đỉnh ở K1 = 30 (0,7850), trong khi độ trễ tăng gần tuyến tính (9.11.4).
- **Độ trễ (mục 10).** Qua API, ViMFR có rerank trên GPU T4 trung vị 187,5 ms, P95 253,8 ms (đạt < 2 giây/truy vấn); trên CPU trung vị 14,3 giây, P95 23,9 giây (không đạt). Parity serving khớp V8 ở giai đoạn 2 với đúng `vimfr.run` hiện hành (200/200 truy vấn).

**Việc cần làm trước:** chạy `freeze_systems.py --verify`; ghi khoảng cách thời gian gán nhãn và trạng thái khóa hướng dẫn (điểm 37, 52); xác nhận cài đặt BM25 (điểm 51); chạy lại `lint_queries.py` (điểm 26); đối chiếu `manual_cause` với `test.jsonl` (điểm 24); vẽ lại Hình 4.4 (điểm 56); ghi cấu hình máy local và ngày của lần đo CPU qua API (điểm 45).
