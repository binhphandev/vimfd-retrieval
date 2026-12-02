"""Đo độ trễ END-TO-END của POST /api/search trên API đang chạy (gồm HTTP, tách từ, mã hóa, tìm kiếm trên
toàn gallery, rerank, lọc, phân trang). Không phụ thuộc thư viện ngoài (chỉ urllib).

Cách dùng (khởi động API trước, ở cửa sổ khác; chạy từ gốc dự án):
    python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
    python data/annotation/measure_api_latency.py                 # 100 truy vấn đầu của queries_200.csv
    python data/annotation/measure_api_latency.py --n 200 --url http://127.0.0.1:8000

Vào : API đang chạy; data/annotation/benchmark/queries_200.csv (cột query_id, query_text).
Ra  : results/logs/api_latency.csv (mỗi dòng một lần gọi: kịch bản, query_id, client_ms, server_ms, reranked, rerank_k);
      bảng tóm tắt trung vị / P95 / lớn nhất theo kịch bản in ra màn hình.

Hai kịch bản trên CÙNG tập truy vấn:
    rerank     : rerank=true  (ViMFR 2 giai đoạn, truy vấn thuần chữ)
    no_rerank  : rerank=false (chỉ dual-encoder)
Bộ nhớ đệm điểm cross-encoder sẽ làm lần gọi lặp lại rất nhanh, nên script chạy kịch bản `rerank` trước trên
truy vấn chưa từng gặp; muốn số sạch hãy KHỞI ĐỘNG LẠI API trước mỗi lần đo.
Bỏ --warmup truy vấn đầu mỗi kịch bản khỏi thống kê (làm nóng GPU).
Thoát mã 1 nếu API không phản hồi, hoặc kịch bản `rerank` không thực sự rerank (CE tắt / sai điều kiện).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _multipart(fields: dict[str, str]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    body = b""
    for k, v in fields.items():
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n').encode("utf-8")
    body += f"--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def call(url: str, q: str, rerank: bool) -> tuple[float, dict]:
    body, ctype = _multipart({"q": q, "rerank": str(rerank).lower(), "page": "1", "page_size": "12"})
    req = urllib.request.Request(url + "/api/search", data=body, headers={"Content-Type": ctype}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read())
    return (time.perf_counter() - t0) * 1000, data


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]  # cùng cách tính P95 với latency V8


def default_queries() -> Path:
    """Cùng quy tắc labeling_utils.queries_path(): bản _checked nếu có."""
    d = ROOT / "data/annotation/benchmark"
    return d / "queries_200_checked.csv" if (d / "queries_200_checked.csv").exists() else d / "queries_200.csv"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--queries", type=Path, default=default_queries())
    ap.add_argument("--n", type=int, default=100, help="số truy vấn mỗi kịch bản")
    ap.add_argument("--warmup", type=int, default=5, help="số truy vấn đầu bỏ khỏi thống kê")
    ap.add_argument("--out", type=Path, default=ROOT / "results/logs/api_latency.csv")
    a = ap.parse_args()

    try:
        with urllib.request.urlopen(a.url + "/api/health", timeout=10) as r:
            health = json.loads(r.read())
    except (urllib.error.URLError, OSError) as e:
        print(f"Không gọi được {a.url}/api/health: {e}")
        return 1

    with open(a.queries, encoding="utf-8-sig", newline="") as f:
        queries = [(r["query_id"].strip(), r["query_text"]) for r in csv.DictReader(f)][: a.n]

    print(f"API {a.url} | thiết bị {health.get('device')} | sản phẩm {health.get('products')} | "
          f"checkpoint {health.get('checkpoint')} | pipeline {health.get('pipeline')}")
    print(f"Truy vấn: {len(queries)} từ {a.queries.name}, bỏ {a.warmup} lần đầu mỗi kịch bản")

    rows, summary = [], []
    for name, rr in (("rerank", True), ("no_rerank", False)):
        client, server, n_reranked = [], [], 0
        for i, (qid, q) in enumerate(queries):
            ms, d = call(a.url, q, rr)
            rows.append([name, qid, round(ms, 1), d["took_ms"], d["reranked"], d["rerank_k"]])
            n_reranked += bool(d["reranked"])
            if i >= a.warmup:
                client.append(ms)
                server.append(d["took_ms"])
        summary.append((name, len(client), n_reranked, client, server))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    (a.out.with_suffix(".health.json")).write_text(json.dumps(health, ensure_ascii=False, indent=2), encoding="utf-8")  # ghi lại điều kiện đo
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "query_id", "client_ms", "server_ms", "reranked", "rerank_k"])
        w.writerows(rows)

    print(f"\n{'kịch bản':<10} {'n':>4} {'rerank':>7} | {'client trung vị':>15} {'P95':>8} {'max':>8} | "
          f"{'server trung vị':>15} {'P95':>8}  (ms)")
    for name, n, nr, c, s in summary:
        print(f"{name:<10} {n:>4} {nr:>7} | {statistics.median(c):>15.1f} {pct(c, .95):>8.1f} {max(c):>8.1f} | "
              f"{statistics.median(s):>15.1f} {pct(s, .95):>8.1f}")
    print(f"\nĐã ghi {a.out}")

    rr_row = summary[0]
    if rr_row[2] == 0:
        print("CẢNH BÁO: kịch bản `rerank` không có truy vấn nào được rerank (CE_ENABLED=False hoặc sai điều kiện).")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())