"""
Đóng băng hệ thống cho benchmark gán nhãn (phương pháp mục 1.1)

Đầu vào : results/runs/<hệ thống>.run          tám hệ thống chính (thêm bằng --extra tên=đường_dẫn.run)
          data/annotation/benchmark/queries_200.csv   (chỉ để kiểm đủ truy vấn và ghi hash)
          data/splits/test.jsonl                (kiểm product_id thuộc Test)
          config.CHECKPOINT_BEST                (dual-encoder; đổi bằng --de-ckpt)
          checkpoints/cross_encoder_best/       (model.safetensors, linear_head.pt, config.json; đổi bằng --ce-dir)
Đầu ra  : data/annotation/benchmark/frozen_systems.json
          log nối vào results/logs/labeling.md
Chạy    : python -m data.annotation.benchmark_labeling.freeze_systems            # đóng băng
          python -m data.annotation.benchmark_labeling.freeze_systems --verify   # kiểm lại, thoát mã 1 nếu lệch
          (--force để ghi đè file đã đóng băng; chỉ dùng khi chủ ý chạy lại hệ thống)
    
Thứ tự: khóa queries_200.csv (check_queries.py) TRƯỚC, rồi mới đóng băng. Các baseline và V8 đọc query_text
nên sửa truy vấn sau khi đã chạy hệ thống làm run lệch; hash truy vấn ghi ở đây để build_pool.py phát hiện.
"""

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BENCH = ROOT / "data/annotation/benchmark"
RUNS_DIR = ROOT / "results/runs"
TEST_PATH = ROOT / "data/splits/test.jsonl"
_CHK = BENCH / "queries_200_checked.csv"
# Truy vấn khóa là bản đã kiểm định nếu có; không thì bản gốc (trường hợp không sửa gì).
QUERIES_CSV = _CHK if _CHK.exists() else BENCH / "queries_200.csv"
OUT_JSON = BENCH / "frozen_systems.json"
LOG_PATH = ROOT / "results/logs/labeling.md"

MAIN_SYSTEMS = ["tfidf", "bm25", "clip_vi2en", "bienc_text", "fashionclip_vi2en",
                "viclip_ot", "dual_encoder", "vimfr"]
# Hệ thống nào phụ thuộc checkpoint cục bộ nào; baseline chỉ dùng model tải sẵn nên không có.
DEPENDS = {"dual_encoder": ["dual_encoder"], "vimfr": ["dual_encoder", "cross_encoder"]}
CE_FILES = ["model.safetensors", "linear_head.pt", "config.json"]
MIN_DEPTH = 10          # độ sâu pool = độ sâu chỉ số (@10), nên run phải có ít nhất 10 hạng


def sha256_file(path):
    # Đọc theo khối 16 MB để không nạp cả checkpoint (~890 MB) vào RAM; cùng cách với run_vimfr.py.
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def read_run(path):
    """{qid: [(rank, score, pid)] theo thứ tự dòng trong file}; lỗi định dạng trả riêng."""
    rows, bad = {}, 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            if len(p) < 6:
                bad += 1
                continue
            rows.setdefault(p[0], []).append((int(p[3]), float(p[4]), p[2]))
    return rows, bad


def check_run(name, path, qids, test_ids):
    """Trả (thông tin, danh sách lỗi). Kiểm: đủ truy vấn, hạng liên tục từ 1, điểm không tăng,
    không trùng sản phẩm, sản phẩm thuộc Test, độ sâu đồng đều và >= MIN_DEPTH."""
    errs = []
    rows, bad = read_run(path)
    if bad:
        errs.append(f"{name}: {bad} dòng không đủ 6 cột")
    if set(rows) != qids:
        errs.append(f"{name}: lệch tập truy vấn (thiếu {sorted(qids - set(rows))[:3]}, thừa {sorted(set(rows) - qids)[:3]})")
    depths = set()
    for q, lst in rows.items():
        depths.add(len(lst))
        if [r for r, _, _ in lst] != list(range(1, len(lst) + 1)):
            errs.append(f"{name}/{q}: hạng không liên tục từ 1")
        if any(lst[i][1] < lst[i + 1][1] for i in range(len(lst) - 1)):
            errs.append(f"{name}/{q}: điểm tăng theo hạng")
        pids = [p for _, _, p in lst]
        if len(set(pids)) != len(pids):
            errs.append(f"{name}/{q}: trùng product_id")
        if any(p not in test_ids for p in pids):
            errs.append(f"{name}/{q}: có product_id ngoài Test")
    depth = min(depths) if depths else 0
    if len(depths) > 1:
        errs.append(f"{name}: độ sâu không đồng đều {sorted(depths)}")
    if depth < MIN_DEPTH:
        errs.append(f"{name}: độ sâu {depth} < {MIN_DEPTH}")
    info = {"path": str(Path(path).relative_to(ROOT)) if Path(path).is_relative_to(ROOT) else str(path),
            "sha256": sha256_file(path), "n_queries": len(rows), "depth": depth,
            "n_lines": sum(len(v) for v in rows.values())}
    return info, errs


def resolve_de_ckpt(arg):
    if arg:
        return Path(arg)
    sys.path.insert(0, str(ROOT))
    import config
    p = Path(config.CHECKPOINT_BEST)
    return p if p.is_absolute() else ROOT / p


def snapshot(args):
    """Dựng nội dung frozen_systems.json từ trạng thái đĩa hiện tại. Dùng chung cho freeze và verify
    để hai chế độ không thể lệch nhau."""
    errs = []
    with open(QUERIES_CSV, encoding="utf-8-sig", newline="") as f:
        qids = {r["query_id"] for r in csv.DictReader(f)}
    test_ids = set()
    with open(TEST_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                test_ids.add(json.loads(line)["id"])

    runs = {n: RUNS_DIR / f"{n}.run" for n in (args.only.split(",") if args.only else MAIN_SYSTEMS)}
    for spec in args.extra or []:
        name, _, p = spec.partition("=")
        if not name or not p:
            raise SystemExit(f"--extra cần dạng tên=đường_dẫn, nhận được {spec!r}")
        runs[name] = Path(p)

    ckpts = {}
    de = resolve_de_ckpt(args.de_ckpt)
    ce_dir = Path(args.ce_dir) if args.ce_dir else ROOT / "checkpoints/cross_encoder_best"
    if de.exists():
        ckpts["dual_encoder"] = {"file": de.name, "sha256": sha256_file(de)}
    else:
        errs.append(f"Không thấy checkpoint dual-encoder: {de}")
    ce = {}
    for fn in CE_FILES:
        if (ce_dir / fn).exists():
            ce[fn] = sha256_file(ce_dir / fn)
        else:
            errs.append(f"Không thấy {ce_dir / fn}")
    if ce:
        ckpts["cross_encoder"] = {"dir": ce_dir.name, "files": ce}

    systems = {}
    for name, path in runs.items():
        if not Path(path).exists():
            errs.append(f"Không thấy file run: {path}")
            continue
        info, e = check_run(name, path, qids, test_ids)
        info["report"] = True                       # hệ thống ngoài danh sách này không được báo cáo điểm
        info["depends_on"] = DEPENDS.get(name, [])
        systems[name] = info
        errs += e
    data = {"queries_sha256": sha256_file(QUERIES_CSV), "test_sha256": sha256_file(TEST_PATH),
            "n_queries": len(qids), "checkpoints": ckpts, "systems": systems}
    return data, errs


def log(text):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="So trạng thái đĩa với frozen_systems.json")
    ap.add_argument("--force", action="store_true", help="Ghi đè frozen_systems.json đã có")
    ap.add_argument("--extra", action="append", help="Thêm hệ thống: tên=đường_dẫn.run (K1, Cấu hình A...)")
    ap.add_argument("--only", help="Chỉ đóng băng các hệ thống này (tên cách nhau dấu phẩy); dùng để thử, không dùng cho bản chính")
    ap.add_argument("--de-ckpt", help="Đường dẫn checkpoint dual-encoder (mặc định config.CHECKPOINT_BEST)")
    ap.add_argument("--ce-dir", help="Thư mục cross-encoder (mặc định checkpoints/cross_encoder_best)")
    args = ap.parse_args()

    data, errs = snapshot(args)
    print(f"Truy vấn : {QUERIES_CSV.name}  sha256 {data['queries_sha256'][:12]}  ({data['n_queries']} truy vấn)")
    for k, v in data["checkpoints"].items():
        print(f"Checkpoint {k}: {v.get('file', v.get('dir'))}")
    print(f"\n{'hệ thống':<20}{'truy vấn':>9}{'độ sâu':>8}{'dòng':>8}  sha256")
    for n, s in data["systems"].items():
        print(f"{n:<20}{s['n_queries']:>9}{s['depth']:>8}{s['n_lines']:>8}  {s['sha256'][:12]}")
    if errs:
        print(f"\n{len(errs)} LỖI:")
        for e in errs[:30]:
            print("  ", e)
        sys.exit(1)

    if args.verify:
        if not OUT_JSON.exists():
            raise SystemExit(f"Chưa có {OUT_JSON}; chạy không --verify để đóng băng trước.")
        old = json.load(open(OUT_JSON, encoding="utf-8"))
        old.pop("created_at", None)
        if old != json.loads(json.dumps(data)):
            diff = [k for k in data if old.get(k) != data[k]]
            print(f"\nLỆCH so với frozen_systems.json ở: {diff}. Không dựng pool trên trạng thái này.")
            sys.exit(1)
        print("\nKHỚP frozen_systems.json")
        return

    if OUT_JSON.exists() and not args.force:
        raise SystemExit(f"\n{OUT_JSON.name} đã tồn tại. Dùng --verify để kiểm, hoặc --force nếu chủ ý đóng băng lại.")
    out = {"created_at": datetime.now().isoformat(timespec="seconds"), **data}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nĐã lưu {OUT_JSON} ({len(data['systems'])} hệ thống)")
    log(f"\n## freeze_systems {out['created_at']}\n- {len(data['systems'])} hệ thống, "
        f"queries sha256 {data['queries_sha256'][:12]}\n")


if __name__ == "__main__":
    main()