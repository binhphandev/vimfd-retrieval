[04:57:19] === Bắt đầu V6 (SMOKE TEST) ===
[04:57:19] Model: vinai/phobert-base, MAX_LEN=128, BATCH=32
[04:57:19] LR_phobert=2e-05, LR_linear=0.0001, WD=0.01, lịch=warmup 10% + cosine
[04:57:19] MAX_EPOCHS=1, PATIENCE=3, trần thời gian=2.25h
[04:57:19] FP16=True, seed=42, device=cuda
[04:57:19] GPU: Tesla T4, VRAM 15.6 GB
[04:57:19] Train: 200 cặp, Val: 100 cặp
[04:57:20] Tách token (một lần)...
[04:57:20]   tách token train: 200/200
[04:57:20]   tách token val: 100/100
[04:57:21] Total steps=7, warmup=0, steps/epoch=7
[04:57:24] Epoch 1/1 | train_loss=0.5570 | val_loss=0.4966 | val_acc=0.8000 | val_auc=0.5763 | val_top1=0.2500 | time=3s
[04:57:30]   → Lưu checkpoint tốt nhất (epoch 1, val_loss=0.4966)
[04:57:30] 
=== Kết thúc V6 ===
[04:57:30] Epoch tốt nhất: 1, val_loss=0.4966
[04:57:30] Lý do dừng: max epochs
[04:57:30] Tổng thời gian: 0.2 phút
[04:57:30] Checkpoint lưu tại: /content/vimfd-retrieval/checkpoints/cross_encoder_best_smoke
[04:57:30] Lưu ý: val_auc/val_top1 trên truy vấn giả thường rất cao; chất lượng thật chỉ đo được trên 200 truy vấn kiểm thử.
