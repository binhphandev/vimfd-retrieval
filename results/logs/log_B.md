
## V7 — baseline (2026-12-01 13:35) [SAMPLE 5 – không dùng]
- 5 truy vấn, corpus 1449, device=cuda, seed=42, top_k=50
- thư viện: sklearn 1.6.1, rank_bm25 không có, torch 2.14.1+cu130, transformers 4.57.6, sentence_transformers 5.7.0, timm 1.0.31, tách từ truy vấn: src.serving.text_utils.preprocess_query (VnCoreNLP, đúng pipeline serving)
- tfidf: TfidfVectorizer(token_pattern=\S+, ngram=(1,2), sublinear_tf); 0s; {'vocab_size': 38727}
- bm25: BM25Okapi(k1=1.2, b=0.75); 0s; {'k1': 1.2, 'b': 0.75}
- clip_vi2en: vinai/vinai-translate-vi2en (beam 4) + openai/clip-vit-base-patch32; 100s; {'model': 'openai/clip-vit-base-patch32', 'commit': '3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268', 'translation': 'dịch mới bằng vinai/vinai-translate-vi2en', 'n_images': 1449, 'n_missing_images': 0}
- bienc_text: bkai-foundation-models/vietnamese-bi-encoder; 23s; {'query_segmenter': 'pyvi', 'max_seq_length': 256}
- fashionclip_vi2en: vinai/vinai-translate-vi2en (beam 4) + patrickjohncyh/fashion-clip; 19s; {'model': 'patrickjohncyh/fashion-clip', 'commit': '7e3ba62ce16b379a1ab479346b66f192e76f51b7', 'translation': 'đọc từ file', 'n_images': 1449, 'n_missing_images': 0}
- viclip_ot: minhnguyent546/ViCLIP-OT (truy vấn tiếng Việt, không tách từ); 67s; {'model': 'minhnguyent546/ViCLIP-OT', 'commit': '5a4b59089007fc4943811c368dd44c12cf780988', 'query_segmented': False, 'dim': 768, 'n_images': 1449, 'n_missing_images': 0}

## V7 — baseline (2026-12-01 13:39)
- 200 truy vấn, corpus 1449, device=cuda, seed=42, top_k=50
- thư viện: sklearn 1.6.1, rank_bm25 không có, torch 2.14.1+cu130, transformers 4.57.6, sentence_transformers 5.7.0, timm 1.0.31, tách từ truy vấn: src.serving.text_utils.preprocess_query (VnCoreNLP, đúng pipeline serving)
- clip_vi2en: vinai/vinai-translate-vi2en (beam 4) + openai/clip-vit-base-patch32; 24s; {'model': 'openai/clip-vit-base-patch32', 'commit': '3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268', 'translation': 'dịch mới bằng vinai/vinai-translate-vi2en', 'n_images': 1449, 'n_missing_images': 0}

## V7b — kiểm tra mất ngữ nghĩa khi dịch (2026-12-01 13:40)
- 200 truy vấn, 325 thuộc tính đã kiểm (chưa có trong từ điển: 98)
- thuộc tính giữ nguyên nghĩa: 85.2%; chỉ gần nghĩa: 1.5%; sai nghĩa: 1.2%; mất: 12.0%
- truy vấn giữ đủ mọi thuộc tính: 96/200; truy vấn có cờ mt_loss_flag=1: 42/200 (mất/sai thuộc tính, mất danh từ chính hoặc còn chữ Việt chưa dịch)
- danh từ chính trong bản dịch: giữ 189, mất 4, không có luật 7

## V7 — baseline (2026-12-01 13:40)
- 200 truy vấn, corpus 1449, device=cuda, seed=42, top_k=50
- thư viện: sklearn 1.6.1, rank_bm25 không có, torch 2.14.1+cu130, transformers 4.57.6, sentence_transformers 5.7.0, timm 1.0.31, tách từ truy vấn: src.serving.text_utils.preprocess_query (VnCoreNLP, đúng pipeline serving)
- tfidf: TfidfVectorizer(token_pattern=\S+, ngram=(1,2), sublinear_tf); 1s; {'vocab_size': 38727}
- bm25: BM25Okapi(k1=1.2, b=0.75); 1s; {'k1': 1.2, 'b': 0.75}
- bienc_text: bkai-foundation-models/vietnamese-bi-encoder; 15s; {'query_segmenter': 'pyvi', 'max_seq_length': 256}
- fashionclip_vi2en: vinai/vinai-translate-vi2en (beam 4) + patrickjohncyh/fashion-clip; 10s; {'model': 'patrickjohncyh/fashion-clip', 'commit': '7e3ba62ce16b379a1ab479346b66f192e76f51b7', 'translation': 'đọc từ file', 'n_images': 1449, 'n_missing_images': 0}

## V7 — baseline (2026-12-01 13:41)
- 200 truy vấn, corpus 1449, device=cuda, seed=42, top_k=50
- thư viện: sklearn 1.6.1, rank_bm25 không có, torch 2.14.1+cu130, transformers 4.57.6, sentence_transformers 5.7.0, timm 1.0.31, tách từ truy vấn: src.serving.text_utils.preprocess_query (VnCoreNLP, đúng pipeline serving)
- viclip_ot: minhnguyent546/ViCLIP-OT (truy vấn tiếng Việt, không tách từ); 31s; {'model': 'minhnguyent546/ViCLIP-OT', 'commit': '5a4b59089007fc4943811c368dd44c12cf780988', 'query_segmented': False, 'dim': 768, 'n_images': 1449, 'n_missing_images': 0}
