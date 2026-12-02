[04:57:54] === Bắt đầu V6 ===
[04:57:54] Model: vinai/phobert-base, MAX_LEN=256, BATCH=32
[04:57:54] LR_phobert=2e-05, LR_linear=0.0001, WD=0.01, lịch=warmup 10% + cosine
[04:57:54] MAX_EPOCHS=10, PATIENCE=3, trần thời gian=2.25h
[04:57:54] FP16=True, seed=42, device=cuda
[04:57:54] GPU: Tesla T4, VRAM 15.6 GB
[04:57:54] Train: 25831 cặp, Val: 4300 cặp
[04:57:55] Tách token (một lần)...
[04:57:56]   tách token train: 2000/25831
[04:57:57]   tách token train: 4000/25831
[04:57:58]   tách token train: 6000/25831
[04:57:59]   tách token train: 8000/25831
[04:58:00]   tách token train: 10000/25831
[04:58:00]   tách token train: 12000/25831
[04:58:01]   tách token train: 14000/25831
[04:58:02]   tách token train: 16000/25831
[04:58:03]   tách token train: 18000/25831
[04:58:04]   tách token train: 20000/25831
[04:58:05]   tách token train: 22000/25831
[04:58:06]   tách token train: 24000/25831
[04:58:07]   tách token train: 25831/25831
[04:58:08]   tách token val: 2000/4300
[04:58:09]   tách token val: 4000/4300
[04:58:09]   tách token val: 4300/4300
[04:58:11] Total steps=8080, warmup=808, steps/epoch=808
[04:58:36]   epoch 1 step 100/808 loss=0.5659 (0.7 phút từ lúc khởi chạy)
[04:59:02]   epoch 1 step 200/808 loss=0.5214 (1.1 phút từ lúc khởi chạy)
[04:59:29]   epoch 1 step 300/808 loss=0.5127 (1.6 phút từ lúc khởi chạy)
[04:59:56]   epoch 1 step 400/808 loss=0.5042 (2.0 phút từ lúc khởi chạy)
[05:00:24]   epoch 1 step 500/808 loss=0.4940 (2.5 phút từ lúc khởi chạy)
[05:00:51]   epoch 1 step 600/808 loss=0.4708 (2.9 phút từ lúc khởi chạy)
[05:01:18]   epoch 1 step 700/808 loss=0.4477 (3.4 phút từ lúc khởi chạy)
[05:01:46]   epoch 1 step 800/808 loss=0.4293 (3.9 phút từ lúc khởi chạy)
[05:01:57] Epoch 1/10 | train_loss=0.4276 | val_loss=0.2918 | val_acc=0.8949 | val_auc=0.9301 | val_top1=0.8081 | time=227s
[05:02:00]   → Lưu checkpoint tốt nhất (epoch 1, val_loss=0.2918)
[05:02:27]   epoch 2 step 100/808 loss=0.2457 (4.6 phút từ lúc khởi chạy)
[05:02:55]   epoch 2 step 200/808 loss=0.2359 (5.0 phút từ lúc khởi chạy)
[05:03:22]   epoch 2 step 300/808 loss=0.2261 (5.5 phút từ lúc khởi chạy)
[05:03:49]   epoch 2 step 400/808 loss=0.2164 (5.9 phút từ lúc khởi chạy)
[05:04:17]   epoch 2 step 500/808 loss=0.2101 (6.4 phút từ lúc khởi chạy)
[05:04:44]   epoch 2 step 600/808 loss=0.2015 (6.8 phút từ lúc khởi chạy)
[05:05:11]   epoch 2 step 700/808 loss=0.1962 (7.3 phút từ lúc khởi chạy)
[05:05:38]   epoch 2 step 800/808 loss=0.1925 (7.7 phút từ lúc khởi chạy)
[05:05:50] Epoch 2/10 | train_loss=0.1923 | val_loss=0.2160 | val_acc=0.9214 | val_auc=0.9687 | val_top1=0.8930 | time=229s
[05:05:52]   → Lưu checkpoint tốt nhất (epoch 2, val_loss=0.2160)
[05:06:20]   epoch 3 step 100/808 loss=0.1350 (8.4 phút từ lúc khởi chạy)
[05:06:47]   epoch 3 step 200/808 loss=0.1290 (8.9 phút từ lúc khởi chạy)
[05:07:14]   epoch 3 step 300/808 loss=0.1236 (9.3 phút từ lúc khởi chạy)
[05:07:41]   epoch 3 step 400/808 loss=0.1229 (9.8 phút từ lúc khởi chạy)
[05:08:09]   epoch 3 step 500/808 loss=0.1209 (10.2 phút từ lúc khởi chạy)
[05:08:36]   epoch 3 step 600/808 loss=0.1196 (10.7 phút từ lúc khởi chạy)
[05:09:03]   epoch 3 step 700/808 loss=0.1175 (11.2 phút từ lúc khởi chạy)
[05:09:30]   epoch 3 step 800/808 loss=0.1167 (11.6 phút từ lúc khởi chạy)
[05:09:42] Epoch 3/10 | train_loss=0.1162 | val_loss=0.1653 | val_acc=0.9516 | val_auc=0.9824 | val_top1=0.9337 | time=229s
[05:09:44]   → Lưu checkpoint tốt nhất (epoch 3, val_loss=0.1653)
[05:10:11]   epoch 4 step 100/808 loss=0.0932 (12.3 phút từ lúc khởi chạy)
[05:10:39]   epoch 4 step 200/808 loss=0.0882 (12.7 phút từ lúc khởi chạy)
[05:11:06]   epoch 4 step 300/808 loss=0.0828 (13.2 phút từ lúc khởi chạy)
[05:11:33]   epoch 4 step 400/808 loss=0.0841 (13.6 phút từ lúc khởi chạy)
[05:12:00]   epoch 4 step 500/808 loss=0.0829 (14.1 phút từ lúc khởi chạy)
[05:12:27]   epoch 4 step 600/808 loss=0.0816 (14.6 phút từ lúc khởi chạy)
[05:12:54]   epoch 4 step 700/808 loss=0.0801 (15.0 phút từ lúc khởi chạy)
[05:13:21]   epoch 4 step 800/808 loss=0.0791 (15.5 phút từ lúc khởi chạy)
[05:13:33] Epoch 4/10 | train_loss=0.0791 | val_loss=0.1608 | val_acc=0.9547 | val_auc=0.9871 | val_top1=0.9488 | time=229s
[05:13:44]   → Lưu checkpoint tốt nhất (epoch 4, val_loss=0.1608)
[05:14:11]   epoch 5 step 100/808 loss=0.0564 (16.3 phút từ lúc khởi chạy)
[05:14:39]   epoch 5 step 200/808 loss=0.0563 (16.8 phút từ lúc khởi chạy)
[05:15:06]   epoch 5 step 300/808 loss=0.0547 (17.2 phút từ lúc khởi chạy)
[05:15:33]   epoch 5 step 400/808 loss=0.0583 (17.7 phút từ lúc khởi chạy)
[05:16:00]   epoch 5 step 500/808 loss=0.0593 (18.1 phút từ lúc khởi chạy)
[05:16:27]   epoch 5 step 600/808 loss=0.0589 (18.6 phút từ lúc khởi chạy)
[05:16:55]   epoch 5 step 700/808 loss=0.0589 (19.0 phút từ lúc khởi chạy)
[05:17:22]   epoch 5 step 800/808 loss=0.0593 (19.5 phút từ lúc khởi chạy)
[05:17:33] Epoch 5/10 | train_loss=0.0590 | val_loss=0.1572 | val_acc=0.9607 | val_auc=0.9859 | val_top1=0.9547 | time=229s
[05:17:35]   → Lưu checkpoint tốt nhất (epoch 5, val_loss=0.1572)
[05:18:03]   epoch 6 step 100/808 loss=0.0423 (20.1 phút từ lúc khởi chạy)
[05:18:30]   epoch 6 step 200/808 loss=0.0410 (20.6 phút từ lúc khởi chạy)
[05:18:57]   epoch 6 step 300/808 loss=0.0406 (21.1 phút từ lúc khởi chạy)
[05:19:24]   epoch 6 step 400/808 loss=0.0423 (21.5 phút từ lúc khởi chạy)
[05:19:51]   epoch 6 step 500/808 loss=0.0417 (22.0 phút từ lúc khởi chạy)
[05:20:18]   epoch 6 step 600/808 loss=0.0418 (22.4 phút từ lúc khởi chạy)
[05:20:45]   epoch 6 step 700/808 loss=0.0418 (22.9 phút từ lúc khởi chạy)
[05:21:12]   epoch 6 step 800/808 loss=0.0408 (23.3 phút từ lúc khởi chạy)
[05:21:24] Epoch 6/10 | train_loss=0.0405 | val_loss=0.1921 | val_acc=0.9623 | val_auc=0.9866 | val_top1=0.9547 | time=228s
[05:21:24]   → Không cải thiện (1/3)
[05:21:51]   epoch 7 step 100/808 loss=0.0373 (23.9 phút từ lúc khởi chạy)
[05:22:18]   epoch 7 step 200/808 loss=0.0321 (24.4 phút từ lúc khởi chạy)
[05:22:45]   epoch 7 step 300/808 loss=0.0305 (24.8 phút từ lúc khởi chạy)
[05:23:12]   epoch 7 step 400/808 loss=0.0299 (25.3 phút từ lúc khởi chạy)
[05:23:39]   epoch 7 step 500/808 loss=0.0298 (25.8 phút từ lúc khởi chạy)
[05:24:06]   epoch 7 step 600/808 loss=0.0294 (26.2 phút từ lúc khởi chạy)
[05:24:33]   epoch 7 step 700/808 loss=0.0286 (26.7 phút từ lúc khởi chạy)
[05:25:00]   epoch 7 step 800/808 loss=0.0288 (27.1 phút từ lúc khởi chạy)
[05:25:11] Epoch 7/10 | train_loss=0.0289 | val_loss=0.2036 | val_acc=0.9600 | val_auc=0.9862 | val_top1=0.9488 | time=228s
[05:25:11]   → Không cải thiện (2/3)
[05:25:38]   epoch 8 step 100/808 loss=0.0205 (27.7 phút từ lúc khởi chạy)
[05:26:05]   epoch 8 step 200/808 loss=0.0201 (28.2 phút từ lúc khởi chạy)
[05:26:32]   epoch 8 step 300/808 loss=0.0214 (28.6 phút từ lúc khởi chạy)
[05:26:59]   epoch 8 step 400/808 loss=0.0206 (29.1 phút từ lúc khởi chạy)
[05:27:26]   epoch 8 step 500/808 loss=0.0217 (29.5 phút từ lúc khởi chạy)
[05:27:54]   epoch 8 step 600/808 loss=0.0218 (30.0 phút từ lúc khởi chạy)
[05:28:20]   epoch 8 step 700/808 loss=0.0217 (30.4 phút từ lúc khởi chạy)
[05:28:47]   epoch 8 step 800/808 loss=0.0205 (30.9 phút từ lúc khởi chạy)
[05:28:59] Epoch 8/10 | train_loss=0.0203 | val_loss=0.2260 | val_acc=0.9600 | val_auc=0.9854 | val_top1=0.9453 | time=228s
[05:28:59]   → Không cải thiện (3/3)
[05:28:59] ⏹  Early stopping tại epoch 8.
[05:28:59] 
=== Kết thúc V6 ===
[05:28:59] Epoch tốt nhất: 5, val_loss=0.1572
[05:28:59] Lý do dừng: early stopping (patience=3)
[05:28:59] Tổng thời gian: 31.1 phút
[05:28:59] Checkpoint lưu tại: /content/vimfd-retrieval/checkpoints/cross_encoder_best
[05:28:59] Lưu ý: val_auc/val_top1 trên truy vấn giả thường rất cao; chất lượng thật chỉ đo được trên 200 truy vấn kiểm thử.
