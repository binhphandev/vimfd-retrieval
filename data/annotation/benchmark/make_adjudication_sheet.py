"""Ghép adjudication_todo.csv với thông tin sản phẩm để người phân xử đọc.
Chạy từ gốc dự án:
  python make_adjudication_sheet.py --todo data/annotation/benchmark/adjudication_todo.csv \
      --pool data/annotation/benchmark/_private/pool_sources.csv --test data/splits/test.jsonl
Ra: adjudication_review.csv (đã sắp: LOAI trước, rồi theo truy vấn) + cột value để trống.
Sau khi điền, chạy với --export để ghi adjudication.csv (chỉ pair_id, field, value)."""
import argparse, json, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--todo"); ap.add_argument("--pool"); ap.add_argument("--test")
ap.add_argument("--out", default="adjudication_review.csv")
ap.add_argument("--export"); a = ap.parse_args()

if a.export:
    d = pd.read_csv(a.export, dtype=str).fillna("")
    d = d[d.value.str.strip() != ""][["pair_id", "field", "value"]]
    assert d.value.str.upper().isin(list("KMX")).all(), "value chỉ được K/M/X"
    d.to_csv("adjudication.csv", index=False, encoding="utf-8")
    print(len(d), "dòng -> adjudication.csv"); raise SystemExit

t = pd.read_csv(a.todo, dtype=str).fillna("")
p = pd.read_csv(a.pool, dtype=str)[["pair_id", "product_id"]]
prod = {}
for line in open(a.test, encoding="utf-8"):
    r = json.loads(line); prod[r["id"]] = r
t = t.merge(p, on="pair_id", how="left")
t["name"] = t.product_id.map(lambda i: prod.get(i, {}).get("name", ""))
t["colors"] = t.product_id.map(lambda i: ";".join(prod.get(i, {}).get("colors") or []))
t["description"] = t.product_id.map(lambda i: (prod.get(i, {}).get("description") or "")[:1500])
t["order"] = t.field.ne("LOAI")          # LOAI trước: chốt M thì thuộc tính tự bỏ
t = t.sort_values(["order", "query_id", "pair_id"]).drop(columns="order")
t["clause_final"] = ""; t["note"] = ""
t.to_csv(a.out, index=False, encoding="utf-8-sig")
print(len(t), "dòng ->", a.out)