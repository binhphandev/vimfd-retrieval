"""
Gộp phán đoán thành nhãn và qrels (phương pháp mục 3, 9); chạy sau khi MỌI lô và phân xử đã khóa

Đầu vào : benchmark/filled/batch_*.xlsx, benchmark/_private/pool_sources.csv, benchmark/queries_200_checked.csv
          (hoặc queries_200.csv), benchmark/adjudication.csv (phân xử; cột pair_id, field, value)
Đầu ra  : benchmark/labels_long.csv     mỗi phán đoán một dòng (mọi người, mọi vai trò, cả lô gán lại)
          benchmark/labels_final.csv    mỗi cặp một dòng: giá trị cuối từng trường, nhãn, nguồn (single|agree|adjudicated)
          benchmark/qrels_graded.txt    qid 0 product_id nhãn(0/1/2): NDCG@10 chính, gain 2^nhãn - 1
          benchmark/qrels_strict.txt    liên quan = nhãn 2 (1 nếu nhãn 2, còn lại 0): Recall/MRR chặt
          benchmark/qrels_broad.txt     liên quan = nhãn >= 1: Recall/MRR rộng
          benchmark/adjudication_todo.csv  (chỉ khi còn bất đồng chưa phân xử; điền cột value rồi lưu thành adjudication.csv)
Chạy    : python -m data.annotation.benchmark_labeling.build_qrels [--guideline-version v1]

Quy ước loại M: nếu giá trị cuối của LOAI là M thì nhãn = 0 và các thuộc tính để trống (None), không cần phân xử.
Giá trị cuối của một trường: chỉ có một người gán thì lấy của người đó; hai người giống nhau thì giữ; khác nhau thì BẮT BUỘC
có dòng trong adjudication.csv (không tự lấy nhãn thấp hơn như V10 cũ, vì quy tắc đó từng gây lệch một chiều).
Lô gán lại (regrade) chỉ dùng để đo tự nhất quán, không vào nhãn cuối.
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict

from data.annotation.benchmark_labeling import labeling_utils as U


def write_csv(path, fields, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guideline-version", default="v1")
    a = ap.parse_args()

    queries = {q["query_id"]: q for q in U.read_queries()}
    pool = U.read_pool()
    judg, problems = U.load_judgments(list(queries.values()))
    if problems:
        print(f"{len(problems)} LỖI trong filled/ (chạy check_label_quality để xem), chưa ghi gì:")
        for p in problems[:15]:
            print("  ", p)
        sys.exit(1)

    adj = {}
    adj_path = U.BENCH / "adjudication.csv"
    if adj_path.exists():
        with open(adj_path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                v = (r.get("value") or "").strip().upper()
                if v:
                    assert v in U.VALUES, f"adjudication: giá trị sai {v!r} ở {r['pair_id']}/{r['field']}"
                    adj[(r["pair_id"], r["field"])] = v

    def fields_of(pair_id):
        q = pool[pair_id]["query_id"]
        return ["LOAI"] + [U.FIELD_NAME.get(k, k) for k, _ in U.parse_attrs(queries[q]["attrs_in_query"])]

    def vals(j):
        return [j["loai"]] + j["v"]

    primaries = {w: d for (w, role), d in judg.items() if role == "primary"}
    seconds = [d for (w, role), d in judg.items() if role == "second"]

    final, todo, missing = [], [], []
    for pid, info in pool.items():
        pj = next((d[pid] for d in primaries.values() if pid in d), None)
        if pj is None:
            missing.append(pid)
            continue
        sj = next((d[pid] for d in seconds if pid in d), None)
        names = fields_of(pid)
        out_vals, src, unresolved = [], "single", False
        for i, (name, v1) in enumerate(zip(names, vals(pj))):
            v = v1
            if i > 0 and out_vals[0] == "M":
                v = None                  # loại đã chốt M: nhãn 0, thuộc tính không còn ý nghĩa
            elif sj is not None:
                v2 = vals(sj)[i]
                if v1 == v2:
                    src = "agree" if src != "adjudicated" else src
                elif (pid, name) in adj:
                    v, src = adj[(pid, name)], "adjudicated"
                else:
                    todo.append({"pair_id": pid, "query_id": info["query_id"], "field": name,
                                 "ask": queries[info["query_id"]]["query_text"], "primary": v1, "second": v2,
                                 "clause_primary": pj["clause_id"], "clause_second": sj["clause_id"], "value": ""})
                    unresolved = True
            out_vals.append(v)
        if not unresolved:
            final.append({"pair_id": pid, "query_id": info["query_id"], "product_id": info["product_id"],
                          "item_type": info["item_type"], "is_seed": info["is_seed"], "names": names,
                          "vals": out_vals, "source": src})

    if missing:
        print(f"CHƯA ĐỦ NHÃN: {len(missing)} cặp trong pool chưa có phán đoán của người chính, ví dụ {missing[:5]}")
    if todo:
        write_csv(U.BENCH / "adjudication_todo.csv", list(todo[0]), todo)
        print(f"CÒN {len(todo)} bất đồng chưa phân xử ({len({t['pair_id'] for t in todo})} cặp) -> adjudication_todo.csv."
              " Họp, điền cột value (K/M/X) kèm điều khoản, lưu thành adjudication.csv rồi chạy lại.")
    if missing or todo:
        print("Chưa ghi labels_long.csv, labels_final.csv và qrels.")
        sys.exit(1)

    # labels_long.csv: mọi phán đoán, kể cả người thứ hai và lô gán lại (cần cho phân tích sau gán)
    long_rows = []
    for (who, role), d in sorted(judg.items()):
        for pid, j in sorted(d.items()):
            info = pool[pid]
            for name, v in zip(fields_of(pid), vals(j)):
                long_rows.append({"query_id": info["query_id"], "product_id": info["product_id"], "pair_id": pid,
                                  "item_type": info["item_type"], "annotator": who, "role": role,
                                  "guideline_version": a.guideline_version, "field": name, "value": v,
                                  "evidence": j["evidence"], "clause_id": j["clause_id"], "flags": j["flags"],
                                  "timestamp": j["mtime"]})
    for (pid, name), v in sorted(adj.items()):
        if pid in pool:
            long_rows.append({"query_id": pool[pid]["query_id"], "product_id": pool[pid]["product_id"], "pair_id": pid,
                              "item_type": pool[pid]["item_type"], "annotator": "ADJ", "role": "adjudication",
                              "guideline_version": a.guideline_version, "field": name, "value": v, "evidence": "",
                              "clause_id": "", "flags": "", "timestamp": ""})
    write_csv(U.BENCH / "labels_long.csv", list(long_rows[0]), long_rows)

    final.sort(key=lambda r: (U.qnum(r["query_id"]), r["pair_id"]))
    for r in final:
        r["label"] = U.label_from(r["vals"][0], r["vals"][1:])
    write_csv(U.BENCH / "labels_final.csv",
              ["query_id", "pair_id", "product_id", "item_type", "is_seed", "fields", "values", "label", "source"],
              [{"query_id": r["query_id"], "pair_id": r["pair_id"], "product_id": r["product_id"],
                "item_type": r["item_type"], "is_seed": r["is_seed"], "fields": ";".join(r["names"]),
                "values": ";".join(v or "" for v in r["vals"]), "label": r["label"], "source": r["source"]} for r in final])
    for fname, f in (("graded", lambda l: l), ("strict", lambda l: int(l == 2)), ("broad", lambda l: int(l >= 1))):
        with open(U.BENCH / f"qrels_{fname}.txt", "w", encoding="utf-8") as fh:
            for r in final:
                fh.write(f"{r['query_id']} 0 {r['product_id']} {f(r['label'])}\n")

    dist = Counter(r["label"] for r in final)
    n_q = len({r["query_id"] for r in final})
    rel2, rel1 = defaultdict(int), defaultdict(int)
    for r in final:
        rel2[r["query_id"]] += r["label"] == 2
        rel1[r["query_id"]] += r["label"] >= 1
    print(f"Đã lưu labels_long.csv ({len(long_rows)} dòng), labels_final.csv và 3 file qrels: {len(final)} cặp, {n_q} truy vấn")
    print(f"  phân bố nhãn 0/1/2     : {dist[0]} / {dist[1]} / {dist[2]}  ({dist[0] / len(final):.1%} / {dist[1] / len(final):.1%} / {dist[2] / len(final):.1%})")
    print(f"  nguồn giá trị cuối     : {dict(Counter(r['source'] for r in final))}")
    print(f"  truy vấn R_q = 0       : chặt (nhãn 2) {sum(1 for q in queries if rel2[q] == 0)}, rộng (nhãn >= 1) {sum(1 for q in queries if rel1[q] == 0)}")
    print("  theo loại cặp (nhãn 0/1/2): " + "; ".join(
        f"{t} {[sum(1 for r in final if r['item_type'] == t and r['label'] == l) for l in (0, 1, 2)]}"
        for t in ("pool", "ctrl_pos", "ctrl_miss", "ctrl_neg")))
    U.log(f"\n## build_qrels\n- {len(final)} cặp, nhãn {dict(dist)}, guideline {a.guideline_version}\n")


if __name__ == "__main__":
    main()