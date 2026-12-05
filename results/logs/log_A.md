
## V8 — chạy dual-encoder và ViMFR (2026-12-01 13:43)
- thiết bị: cuda, GPU Tesla T4, VRAM 15.6 GB
- torch 2.14.1+cu130; chỉ mục Test 1449/1449 sản phẩm (thiếu ảnh 0); fp16=True
- 200 truy vấn, top_k=50; thứ tự giữ nguyên sau rerank: 0/200
- độ trễ (bỏ 5 truy vấn đầu; gồm tách từ + mã hóa + FAISS + rerank): trung vị 148.8 ms, P95 191.4 ms
