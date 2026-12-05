<div align="center">

# ViMFD Retrieval

**Tìm kiếm sản phẩm thời trang nam bằng tiếng Việt, theo văn bản, ảnh hoặc kết hợp cả hai**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CLIP%20%2B%20PhoBERT-ee4c2c)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)
![License](https://img.shields.io/badge/license-TBD-lightgrey)

<!-- Thêm ảnh chụp giao diện vào docs/images/demo.png rồi bỏ comment dòng dưới -->
<img src="docs/images/demo.png" alt="Giao diện ViMFD Retrieval" width="80%">

</div>

Nguyên mẫu retrieval đa phương thức cho sản phẩm thời trang nam gồm áo, quần và phụ kiện, xây dựng trong khóa luận tốt nghiệp tại IUH. Hệ thống mã hóa truy vấn và ảnh sản phẩm thành vector, tìm theo cosine, rồi lọc metadata và rerank bằng cross-encoder.

> **Trạng thái:** nguyên mẫu nghiên cứu. API chạy local, chưa triển khai production.

## Mục lục

- [Tính năng](#tính-năng)
- [Quick Start](#quick-start)
- [Kiến trúc](#kiến-trúc)
- [Kết quả chính](#kết-quả-chính)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Cài đặt](#cài-đặt)
- [Sử dụng](#sử-dụng)
- [API](#api)
- [Huấn luyện và đánh giá](#huấn-luyện-và-đánh-giá)
- [Benchmark và Colab](#benchmark-và-colab)
- [Hạn chế](#hạn-chế)
- [Tài liệu](#tài-liệu)
- [Ghi nhận](#ghi-nhận)
- [Giấy phép](#giấy-phép)

## Tính năng

- Tìm kiếm bằng chữ, ảnh hoặc kết hợp cả hai, trộn điểm theo trọng số `w`.
- Lọc giá và màu, sắp xếp, phân trang, facet màu.
- Rerank hai giai đoạn bằng cross-encoder, chỉ áp dụng cho truy vấn thuần chữ.
- Gợi ý sản phẩm tương tự theo ảnh.
- Giao diện web một trang, HTML/CSS/JS thuần, không cần build.
- Pipeline dữ liệu, huấn luyện, đánh giá và benchmark 200 truy vấn có nhãn.

## Quick Start

Yêu cầu: Python 3.10+, Java, checkpoint và ảnh đã có sẵn (xem [Cài đặt](#cài-đặt)).

```bash
pip install -r requirements.txt
cp config.example.py config.py
python -m src.indexing.build_index
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Mở <http://localhost:8000/>. Không có GPU thì đặt `CE_ENABLED = False` trong `config.py` để tắt rerank.

## Kiến trúc

```text
Truy vấn chữ ─ preprocess ─ PhoBERT ─ projection ─┐
                                                  ├─ cosine ─ lọc giá/màu ─ [rerank top-50] ─ sắp xếp ─ phân trang
Truy vấn ảnh ─ to_square ─ CLIP ViT-B/32 ─ projection ─┘
```

| Thành phần | Chi tiết |
|---|---|
| Dual-encoder, lớp `ViMFRModel` | CLIP ViT-B/32 cho ảnh và `vinai/phobert-base` cho văn bản, hai projection head về 256 chiều, loss InfoNCE đối xứng |
| Chỉ mục | FAISS `IndexFlatIP` trên 14.470 vector ảnh đã L2-normalize |
| Cross-encoder | PhoBERT + `Linear(768, 1)`, rerank top-50 |
| Serving | FastAPI + frontend tĩnh |

Trong benchmark, **ViMFR** = Dual-encoder lấy top-K1 + cross-encoder rerank.

## Kết quả chính

Benchmark gồm 200 truy vấn và 8 hệ thống, chỉ số NDCG@10:

| Hệ thống | NDCG@10 |
|---|---:|
| BM25 | 0,6436 |
| **ViMFR** | 0,5142 |
| TF-IDF | 0,4929 |
| FashionCLIP + dịch máy | 0,4477 |
| Bi-encoder văn bản | 0,4436 |
| CLIP gốc + dịch máy | 0,3673 |
| Dual-encoder | 0,3647 |
| ViCLIP-OT | 0,1181 |

- BM25 dẫn đầu; ViMFR hơn Dual-encoder có ý nghĩa thống kê, hơn TF-IDF thì không.
- Độ trễ qua API khi có rerank: trung vị ~188 ms trên GPU T4 và ~14,3 giây trên CPU. Cross-encoder cần GPU.

Chi tiết: [`PROJECT_OVERVIEW_NEW.md`](PROJECT_OVERVIEW_NEW.md).

## Cấu trúc thư mục

```text
.
├── config.py                  # cấu hình chung, chép từ config.example.py
├── requirements.txt
├── data/
│   ├── dataset.py             # Dataset, sampler theo nhóm, transform
│   ├── data_validation.py     # kiểm định dữ liệu
│   ├── splits/                # train/val/test.jsonl, split.json
│   └── annotation/            # truy vấn, cross-encoder, benchmark
├── src/
│   ├── models/                # encoders, projection, ViMFRModel, loss, CrossEncoder
│   ├── training/              # train.py, evaluate.py
│   ├── indexing/build_index.py
│   ├── serving/               # catalog, engine, reranker, text_utils
│   └── api/                   # FastAPI
├── frontend/                  # index.html, css/, js/
├── evaluation/                # bảng, hình, khảo sát K1
├── checkpoints/  index/  results/  vncorenlp/
└── make_*_colab_zip.py        # đóng gói chạy trên Colab
```

## Cài đặt

Yêu cầu: Python 3.10+, GPU CUDA khuyến nghị, và **Java** để chạy VnCoreNLP.

```bash
git clone <repo-url>
cd <repo>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp config.example.py config.py
```

Các tài nguyên sau **không nằm trong repo** do bị `.gitignore`, cần lấy từ nơi lưu trữ riêng:

| Tài nguyên | Vị trí |
|---|---|
| Checkpoint dual-encoder | `checkpoints/best_short_29112026.pt` |
| Cross-encoder | `checkpoints/cross_encoder_best/`, gồm `model.safetensors` và `linear_head.pt` |
| Ảnh sản phẩm, 43.536 ảnh | `data/processed/images/` |
| VnCoreNLP | `vncorenlp/` hoặc biến môi trường `VNCORENLP_DIR` |

Phải build lại index bằng `python -m src.indexing.build_index` mỗi khi đổi split, checkpoint hoặc transform.

> `requirements.txt` còn thiếu gói và chưa ghim phiên bản. Phiên bản đã dùng: `transformers==4.57.6`, `torch` 2.14.1, `faiss` 1.16.0.

## Sử dụng

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

- Giao diện: <http://localhost:8000/>
- Tài liệu API: <http://localhost:8000/docs>
- Kiểm tra trạng thái: `GET /api/health`

## API

| Endpoint | Mô tả |
|---|---|
| `GET /api/health` | Trạng thái engine, checkpoint, index |
| `POST /api/search` | `multipart/form-data`: `q`, `image`, `w`, `colors`, `price_min`, `price_max`, `sort`, `page`, `page_size`, `rerank` |
| `GET /api/products/{pid}` | Chi tiết sản phẩm |
| `GET /api/products/{pid}/similar` | Sản phẩm tương tự theo ảnh |

```bash
curl -X POST http://localhost:8000/api/search \
  -F "q=áo polo cotton màu trắng" \
  -F "page_size=12"
```

Ảnh upload: JPG/PNG/WEBP, tối đa 5 MB.

## Huấn luyện và đánh giá

```bash
python src/training/train.py                       # cờ: --freeze-config {A,B,C}, --epochs, --patience
python src/training/evaluate.py --bootstrap 2000   # đánh giá trên test
python data/data_validation.py                     # kiểm định dữ liệu
```

Cấu hình đóng băng: **A** chỉ train head, **B** mở 2 block cuối mỗi backbone và là mặc định, **C** tinh chỉnh toàn bộ và chưa chạy.

## Benchmark và Colab

Pipeline annotation và benchmark từ V0 đến V11 nằm ở `data/annotation/`; bảng và hình báo cáo ở `evaluation/`. Các bước nặng như huấn luyện, benchmark và khảo sát K1 chạy trên Colab T4 qua các script đóng gói:

```bash
python make_train_colab_zip.py
python make_benchmark_colab_zip.py
```

Danh sách lệnh đầy đủ và thứ tự chạy: mục 12 của [`PROJECT_OVERVIEW_NEW.md`](PROJECT_OVERVIEW_NEW.md).

## Hạn chế

- Mỗi cấu hình mô hình chỉ chạy một lần; nhãn benchmark phần lớn do một người gán.
- Rerank trên CPU quá chậm, không đạt mức dưới 2 giây mỗi truy vấn.
- API chưa có xác thực, rate limit; CORS đang mở.
- Chưa có kiểm thử tự động; chưa rà quyền sử dụng dữ liệu crawl.

Danh sách đầy đủ: mục 11 của [`PROJECT_OVERVIEW_NEW.md`](PROJECT_OVERVIEW_NEW.md).

## Tài liệu

- [`PROJECT_OVERVIEW_NEW.md`](PROJECT_OVERVIEW_NEW.md): tổng quan kỹ thuật, số liệu, việc còn mở.
- [`evaluation/README.md`](evaluation/README.md): ánh xạ bảng/hình với script.

## Ghi nhận

Dự án dựa trên: [CLIP](https://github.com/openai/CLIP), [PhoBERT](https://github.com/VinAIResearch/PhoBERT), [VnCoreNLP](https://github.com/vncorenlp/VnCoreNLP), [FAISS](https://github.com/facebookresearch/faiss), [FastAPI](https://fastapi.tiangolo.com/), cùng các baseline: FashionCLIP, ViCLIP-OT, `vietnamese-bi-encoder`.

## Giấy phép

Xem file [`LICENSE`](LICENSE). Cần kiểm tra thêm giấy phép của các model và dữ liệu bên thứ ba trước khi công bố.