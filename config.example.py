"""
config.py — Cấu hình trung tâm của ViMFR (dual-encoder + cross-encoder rerank).

Đầu vào: biến môi trường tùy chọn `VNCORENLP_DIR` (đường dẫn tới thư mục VnCoreNLP
nếu không đặt ở gốc dự án). Không đọc file cấu hình nào khác.

Đầu ra: các hằng số đường dẫn/tham số được mọi module khác import trực tiếp
(data/dataset.py, src/training/*, src/serving/*, src/indexing/build_index.py,
data/annotation/*). Nhóm CE_* ở cuối file (giai đoạn 2 cross-encoder) do
src/serving/engine.py, reranker.py và check_serving_parity.py đọc. Side effect duy nhất: tạo các thư mục dữ liệu/checkpoint/index
nếu chưa tồn tại (xem vòng lặp os.makedirs bên dưới).

Lưu ý nhất quán (mục 5, rule_code_writing.txt): mỗi khi đổi CHECKPOINT_BEST sang
một checkpoint mới train, PHẢI build lại FAISS index (python -m src.indexing.build_index)
trước khi chạy evaluate.py hoặc API — nếu không fingerprint sẽ lệch và SearchEngine
từ chối khởi động (trừ khi ALLOW_STALE_INDEX = True).
"""
import os

# --- Paths ---
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
IMAGE_DIR = os.path.join(PROCESSED_DIR, "images")
# train/val/test.jsonl + split.json (split có gom nhóm theo ảnh gần trùng; group_id nằm trong split.json).
SPLIT_DIR = os.path.join(DATA_DIR, "splits")
CHECKPOINT_DIR = os.path.join(ROOT_DIR, "checkpoints")
INDEX_DIR = os.path.join(ROOT_DIR, "index")
# Model VnCoreNLP (VnCoreNLP-1.2.jar + models/) để tách từ truy vấn trong API.
# Mặc định là thư mục vncorenlp ở gốc dự án; đặt biến môi trường VNCORENLP_DIR để dùng nơi khác.
VNCORENLP_DIR = os.environ.get("VNCORENLP_DIR") or os.path.join(ROOT_DIR, "vncorenlp")

for _dir in [DATA_DIR, IMAGE_DIR, PROCESSED_DIR, SPLIT_DIR, CHECKPOINT_DIR, INDEX_DIR]:
    os.makedirs(_dir, exist_ok=True)

# --- Product schema ---
PRODUCT_ID_FIELD = "id"
BRAND_FIELD = "shop"          # engine.py: trường hiển thị là "brand" trong kết quả
CATEGORY_FIELD = "category"   # engine.py: áo / quần / phụ kiện

# --- Image ---
IMAGE_SIZE = 224
IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)  # CLIP ViT-B/32 — đổi nếu dùng encoder khác
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)

IMAGE_PRIMARY_FIELD = "is_featured"   # dữ liệu mới không có trường này -> dùng position nhỏ nhất (từ 1)
IMAGE_POSITION_FIELD = "position"
IMAGE_LIST_FIELD = "images"
IMAGE_PATH_FIELD = "local_path"

# --- Text / PhoBERT ---
PHOBERT_MODEL = "vinai/phobert-base"  # hoặc phobert-large
MAX_TEXT_LENGTH = 256
# Text sản phẩm đã tách từ VnCoreNLP, chữ thường. Truy vấn API đi qua src/serving/text_utils.preprocess_query.
MODEL_TEXT_FIELD = "text_seg"

# --- Model architecture ---
CLIP_MODEL = "openai/clip-vit-base-patch32"
VISUAL_BACKBONE_DIM = 768
TEXT_BACKBONE_DIM = 768
EMBED_DIM = 256  # ProjectionHead output, L2-normalized
UNFREEZE_LAST_N = 2  # thử 4, 6 sau khi smoke test ổn
PROJECTION_DROPOUT = 0.1
LOGIT_SCALE_INIT = 2.65926  # log(1/0.07); model.exp() gives an initial scale near 14.29
LOGIT_SCALE_MAX = 100.0

# --- Training ---
# train.py: early stopping (patience 5, --patience 0 để tắt); checkpoint tốt nhất theo --select (mặc định `mix`:
# trung bình T→I R@10 mức nhóm của text đầy đủ và text ngắn); train loader dùng GroupBatchSampler.
# train_colab.ipynb đặt NUM_EPOCHS = 30 (khớp giá trị dưới đây).
BATCH_SIZE = 64
NUM_EPOCHS = 30
NUM_WORKERS = 2
WARMUP_EPOCHS = 2
LR_BACKBONE = 1e-5
LR_HEAD = 1e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP_NORM = 1.0
# Xác suất thay text đầy đủ bằng text ngắn (tên / vài từ đầu / + màu) khi train, để khớp truy vấn thật.
# 0 = tắt. dataset.build_dataloaders đọc giá trị này; best checkpoint chọn theo train.py --select mix.
SHORT_TEXT_PROB = 0.5

# --- Evaluation ---
EVAL_BATCH_SIZE = 64
EVALUATION_SPLIT = "test"   # evaluate.py luôn chấm cả gallery "full" và "test-only"

# --- Checkpoint ---
# Format: { "model_state_dict", "logit_scale", "epoch", "val_loss" }
# ⚠️ Đổi CHECKPOINT_BEST xong phải build lại index (python -m src.indexing.build_index)
# rồi mới evaluate/chạy API — tránh lặp lại lỗi index lệch checkpoint (mục 7, PROJECT_OVERVIEW.md).
CHECKPOINT_BEST = os.path.join(CHECKPOINT_DIR, "best_short_29112026.pt")
CHECKPOINT_LATEST = os.path.join(CHECKPOINT_DIR, "latest.pt")
CKPT_MODEL_KEY = "model_state_dict"
CKPT_LOGIT_SCALE_KEY = "logit_scale"
CKPT_EPOCH_KEY = "epoch"
CKPT_VAL_LOSS_KEY = "val_loss"

# --- FAISS index ---
# id_mapping.json format: { "0": "id_A", "1": "id_B", ... }
# Index text: build_index.py vẫn tạo, nhưng API KHÔNG dùng.
FAISS_INDEX_FILE = os.path.join(INDEX_DIR, "product.index")
FAISS_MAPPING_FILE = os.path.join(INDEX_DIR, "id_mapping.json")
# Index ảnh (chỉ ảnh đại diện): API và evaluate.py dùng cho mọi truy vấn (Text→Image, Image→Image).
FAISS_IMAGE_INDEX_FILE = os.path.join(INDEX_DIR, "product_image.index")
FAISS_IMAGE_MAPPING_FILE = os.path.join(INDEX_DIR, "id_mapping_image.json")

# --- API ---
# True = cho phép khởi động khi index lệch checkpoint/dữ liệu (chỉ cảnh báo). Mặc định từ chối.
ALLOW_STALE_INDEX = False

# --- Hiện KHÔNG được mã nguồn đã kiểm tra sử dụng (giữ lại để tương thích, không có hiệu lực) ---
# Cảnh báo: đổi các giá trị trong nhóm này KHÔNG ảnh hưởng hành vi thật của hệ thống.
# Mỗi dòng ghi rõ nơi giá trị thật đang được dùng, để tránh hiểu lầm khi đối chiếu báo cáo.
BATCH_SIZE_CPU = 4        # không có fallback CPU tự động trong train.py; không dùng ở đâu
GALLERY_MODE = "test-only"  # evaluate.py tự chấm cả hai gallery "full" và "test-only", không đọc cờ này
RANDOM_SEED = 42           # chỉ mang tính tham khảo tại đây — seed chia split thật nằm trong
                           # build_splits.py (không đọc config này); train.py không đặt seed nào
API_HOST = "0.0.0.0"       # uvicorn nhận host/port từ dòng lệnh khi chạy uvicorn, không đọc từ đây
API_PORT = 8000
TOP_K = 10
MAX_TOP_K = 50             # engine.py không dùng hằng số này — dùng trực tiếp CANDIDATES = 200 khai báo riêng
PRODUCT_META_FIELDS = ["id", "name", "price", "images"]


# ViMFR đầy đủ = giai đoạn 1 (dual-encoder + FAISS, lấy K1 ứng viên) + giai đoạn 2 (cross-encoder xếp lại).
# Các giá trị dưới đây trùng với thực nghiệm V5/V6/V8; đổi chúng thì số liệu Chương 4 không còn áp dụng.

CE_ENABLED = True                                  # False = chỉ dual-encoder (engine ghi cảnh báo khi khởi động)
CE_CHECKPOINT_DIR = "checkpoints/cross_encoder_best"   # thư mục V6: model.safetensors, tokenizer, linear_head.pt
CE_TOP_K = 50          # K1: V5 huấn luyện trên top-50 của dual-encoder, V8 đánh giá với top-50.
                       # Cũng là số cặp cross-encoder chấm mỗi truy vấn thuần chữ: CPU ~21 giây (K1=50, Bảng 4.14),
                       # nên API cần GPU để đạt < 2 giây/truy vấn.
CE_CACHE_SIZE = 64     # số truy vấn giữ điểm cross-encoder trong bộ nhớ (đổi trang không phải chấm lại); 0 = tắt
CE_MAX_LENGTH = 256    # = MAX_LEN lúc huấn luyện V6 và lúc chạy V8
CE_BATCH_SIZE = 50     # = CE_TOP_K: một lô, như V8. Giảm xuống (25, 10) nếu thiếu VRAM
CE_FP16 = True         # chỉ có tác dụng trên GPU (V8 chạy FP16 trên T4)