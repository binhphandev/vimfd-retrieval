# ViMFD Retrieval

Tìm kiếm sản phẩm thời trang nam bằng tiếng Việt, qua văn bản, ảnh hoặc kết hợp cả hai.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CLIP%20%2B%20PhoBERT-ee4c2c)

![Giao diện ViMFD Retrieval](docs/images/demo.png)

## Giới thiệu

ViMFD Retrieval là nguyên mẫu nghiên cứu tìm kiếm đa phương thức. Hệ thống cung cấp API FastAPI và giao diện web để truy xuất sản phẩm, lọc theo metadata và rerank kết quả bằng cross-encoder.

Trạng thái hiện tại: chạy local, chưa triển khai production. Dữ liệu sản phẩm, ảnh và checkpoint không được lưu trong repository.

## Tính năng

- Tìm kiếm bằng văn bản, ảnh hoặc kết hợp cả hai.
- Lọc theo giá và màu; hỗ trợ sắp xếp, phân trang và tìm sản phẩm tương tự.
- API FastAPI và giao diện web tĩnh.
- Notebook tái lập thực nghiệm và mã nguồn pipeline dữ liệu.

## Cài đặt

### Yêu cầu

- Python 3.10 trở lên.
- Java để chạy VnCoreNLP.
- File cấu hình `config.py`, checkpoint và ảnh sản phẩm. Các tài nguyên này cần được chuẩn bị riêng.
- GPU CUDA được khuyến nghị. Để chạy không có GPU, đặt `CE_ENABLED = False` trong `config.py`.

### Windows PowerShell

Tạo môi trường và cài dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item config.example.py config.py
```

### Linux hoặc macOS

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp config.example.py config.py
```

### Build index và khởi động API

Chạy từ thư mục gốc repository sau khi đã đặt dữ liệu và checkpoint đúng vị trí:

```bash
python -m src.indexing.build_index
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Chi tiết về vị trí tài nguyên và cấu hình nằm trong [tài liệu tổng quan dự án](docs/project_overview.md#3-cấu-trúc-repository).

## Sử dụng

- Giao diện: <http://localhost:8000/>
- Tài liệu API: <http://localhost:8000/docs>
- Kiểm tra trạng thái: `GET /api/health`

## Tái lập thực nghiệm

Chạy notebook [`ViMFD_Reproduce.ipynb`](ViMFD_Reproduce.ipynb). Notebook cần dữ liệu và checkpoint không có sẵn trong repository. Xem [tài liệu tổng quan](docs/project_overview.md) để biết thông tin về môi trường, thí nghiệm và các lệnh liên quan.

## Dữ liệu

Mã thu thập và xử lý dữ liệu nằm trong `data/pipeline/`. Dữ liệu thu thập không được phân phối kèm repository. Người chạy pipeline cần tự chuẩn bị dữ liệu đầu vào và tuân thủ điều khoản của từng nguồn. Quy trình và các script được mô tả trong [phần dữ liệu](docs/project_overview.md#4-dữ-liệu-và-chất-lượng).

## Kết quả

Benchmark gồm 200 truy vấn có nhãn và 8 hệ thống. Một số kết quả NDCG@10:

| Hệ thống | NDCG@10 |
|---|---:|
| BM25 | 0,6436 |
| ViMFR | 0,5142 |
| Dual-encoder | 0,3647 |

BM25 đạt kết quả cao nhất. Chi tiết phương pháp và kết quả có trong [tài liệu tổng quan dự án](docs/project_overview.md).

## Tài liệu

- [Tổng quan dự án](docs/project_overview.md): kiến trúc, dữ liệu, huấn luyện, benchmark và vận hành.
- [Tài liệu evaluation](evaluation/README.md): đầu vào, script và cách tạo bảng, hình báo cáo.

## Giấy phép

Repository chưa công bố giấy phép. Cần xác nhận quyền sử dụng dữ liệu và model bên thứ ba trước khi sử dụng hoặc phân phối lại.
