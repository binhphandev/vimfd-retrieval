"""Kiểm tra giai đoạn 2 lúc phục vụ KHỚP thực nghiệm V8 (chạy từ thư mục gốc dự án, cần checkpoint + VnCoreNLP).

  python data/annotation/check_serving_parity.py            # 5 truy vấn đầu
  python data/annotation/check_serving_parity.py --n 20

Bước 1: seg_utils.segment_text (V8) == text_utils.preprocess_query (API) trên cả 200 truy vấn.
Bước 2: Reranker (serving) chấm lại các cặp (truy vấn, sản phẩm) trong results/runs/vimfr.run, so với điểm
        trong file: top-10 giữ nguyên thứ tự (tiêu chí chính) và lệch điểm tối đa <= --tol (mặc định 1e-2;
        FP32 so với FP16 lệch cỡ 1e-3). Để so chính xác nhất, chạy trên GPU (fp16=True) như lúc tạo vimfr.run.
Thoát mã 1 nếu có lệch.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

import config
from seg_utils import segment_text
from src.serving.reranker import Reranker
from src.serving.text_utils import preprocess_query


def default_queries() -> Path:
    """Cùng quy tắc labeling_utils.queries_path(): bản _checked nếu có."""
    d = ROOT / "data/annotation/benchmark"
    return d / "queries_200_checked.csv" if (d / "queries_200_checked.csv").exists() else d / "queries_200.csv"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=Path, default=default_queries())
    ap.add_argument("--expect-run-sha", default="", help="tiền tố sha256 mong đợi của file .run (vd 974c006e90a7); lệch thì tính là LỆCH")
    ap.add_argument("--test", type=Path, default=ROOT / "data/splits/test.jsonl")
    ap.add_argument("--run", type=Path, default=ROOT / "results/runs/vimfr.run")
    ap.add_argument("--n", type=int, default=5, help="số truy vấn chấm lại ở bước 2")
    ap.add_argument("--tol", type=float, default=1e-2,
                    help="ngưỡng |Δscore|. Chạy FP32 (CPU) so với run tạo ở FP16 (GPU) có thể lệch vài 1e-3; "
                         "tiêu chí chính là thứ hạng, điểm chỉ để cảnh báo lệch lớn (sai checkpoint/tách từ/max_length).")
    args = ap.parse_args()

    import hashlib
    run_sha = hashlib.sha256(args.run.read_bytes()).hexdigest()
    print(f"run: {args.run.name} sha256 {run_sha[:12]} | truy vấn: {args.queries.name}")
    sha_ok = (not args.expect_run_sha) or run_sha.startswith(args.expect_run_sha)
    if not sha_ok:
        print(f"  LỆCH hash: mong đợi {args.expect_run_sha}")
    with open(args.queries, encoding="utf-8-sig", newline="") as f:
        queries = [(r["query_id"].strip(), r["query_text"]) for r in csv.DictReader(f)]

    bad = [(qid, raw) for qid, raw in queries if segment_text(raw) != preprocess_query(raw)]
    print(f"Bước 1: tách từ V8 vs API lệch {len(bad)}/{len(queries)} truy vấn")
    for qid, raw in bad[:5]:
        print(f"  {qid}: V8={segment_text(raw)!r}  API={preprocess_query(raw)!r}")
    ok = (not bad) and sha_ok

    products = {}
    with open(args.test, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                p = json.loads(line)
                products[p["id"]] = p
    run: dict[str, list[tuple[str, float]]] = {}
    for line in args.run.read_text(encoding="utf-8").splitlines():
        t = line.split()
        if len(t) >= 6:
            run.setdefault(t[0], []).append((t[2], float(t[4])))

    field = getattr(config, "MODEL_TEXT_FIELD", "text_seg")
    ce_dir = Path(getattr(config, "CE_CHECKPOINT_DIR", "checkpoints/cross_encoder_best"))
    ce_dir = ce_dir if ce_dir.is_absolute() else ROOT / ce_dir
    rr = Reranker(ce_dir, torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                  max_length=int(getattr(config, "CE_MAX_LENGTH", 256)),
                  batch_size=int(getattr(config, "CE_BATCH_SIZE", 50)),
                  fp16=bool(getattr(config, "CE_FP16", True)))
    print(f"Bước 2: chấm lại {args.n} truy vấn (fp16={rr.fp16})")
    for qid, raw in queries[: args.n]:
        cands = run[qid]
        texts = [(products[p].get(field) or products[p].get("text") or products[p].get("name", "")) for p, _ in cands]
        s = rr.score(preprocess_query(raw), texts)
        diff = max(abs(float(a) - b) for a, (_, b) in zip(s, cands))
        order_idx = sorted(range(len(cands)), key=lambda i: (-s[i], i))  # chỉ số cũ theo thứ hạng mới
        order = [cands[i][0] for i in order_idx]
        same_top10 = order[:10] == [p for p, _ in cands[:10]]
        shift = max(abs(new - old) for new, old in enumerate(order_idx))  # dịch hạng lớn nhất trong 50 ứng viên
        flag = "OK " if diff <= args.tol and same_top10 else "LỆCH"
        ok &= flag == "OK "
        print(f"  {flag} {qid}: |Δscore| tối đa {diff:.5f}, top-10 giữ thứ tự: {same_top10}, dịch hạng tối đa: {shift}")
    print("KẾT LUẬN:", "khớp V8" if ok else "CÓ LỆCH — kiểm tra bộ tách từ, MODEL_TEXT_FIELD, CE_MAX_LENGTH, checkpoint")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())