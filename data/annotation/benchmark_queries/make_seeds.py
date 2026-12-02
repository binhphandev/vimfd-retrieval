"""
V1: Chọn hạt giống truy vấn kiểm thử (kế hoạch mục 4.1–4.2)
Đầu vào : data/splits/test.jsonl, data/annotation/benchmark/bad_products.txt (từ v0_bad_products.py), attr_utils.py
Đầu ra  : data/annotation/benchmark/seeds_A.xlsx, seeds_B.xlsx      (mỗi file 100 slot chính + hạt giống dự phòng)
          data/annotation/benchmark/_private/seeds_meta.csv          (siêu dữ liệu để kiểm tra; không mở khi viết/gán nhãn)
          results/logs/log_seeds.md                                       (tham số thật, kết quả, cảnh báo)
Chạy    : python make_seeds.py

Quy trình:
  1. Ứng viên = test.jsonl trừ bad_products.txt. Với mỗi sản phẩm, xác định các nhóm thuộc tính mà người viết CÓ THỂ
     xác nhận trên thẻ hạt giống, bằng đúng bộ trích của V3 (attr_utils.py):
       màu (colors có ít nhất một màu chuẩn hóa được), chất liệu (dò trong name + mô tả; test.jsonl KHÔNG có trường material),
       kiểu dáng, phong cách
       (kiểu dáng/phong cách dò trong name + 300 ký tự đầu của description, vì thẻ chỉ hiện 300 ký tự).
  2. n_target = 1/2/≥3 cần ít nhất 1/2/3 nhóm; n_target ≥ 3 chỉ cho Áo/Quần (và kiểu dáng chỉ dò cho Áo/Quần như V3).
  3. Chia lớp (danh mục × nhóm shop), lấy mẫu ngẫu nhiên không hoàn lại (seed 42) cho từng người, rồi thêm 20% dự phòng
     cho mỗi lớp. Danh sách A và B không có sản phẩm chung.
  4. Hạt giống phải xác minh được bằng ĐÚNG những gì người gán nhãn thấy (tên + mô tả tối đa ANNOT_DESC_LIMIT ký tự + ảnh):
     loại (map_type) phải có bằng chứng trong tên/mô tả, chất liệu phải có chữ trong tên/mô tả. Cột `type` KHÔNG hiện
     trên thẻ người viết nữa. `python make_seeds.py --audit` kiểm 200 truy vấn hiện có (queries_200.csv) theo cùng tiêu chí.
Chỉ tiêu mỗi người (4.1): 100 truy vấn; n_attrs 35/35/30; Áo/Quần/Phụ kiện 40/30/30; ≥30 hạt giống nội địa.
Đổi chỉ tiêu thì ghi mục 12 TRƯỚC 09:40.
"""

import csv
import io
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if not (ROOT / "data/splits").exists():
    ROOT = Path(".").resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))      # để import attr_utils cùng thư mục
import attr_utils as au

try:
    import config
except ImportError:
    config = None

SEED = 42
TEST_PATH = ROOT / "data/splits/test.jsonl"
BENCH_DIR = ROOT / "data/annotation/benchmark"
PRIVATE   = BENCH_DIR / "_private"
LOG_DIR   = ROOT / "results/logs"

DESC_LIMIT      = 300      # thẻ hạt giống chỉ hiện 300 ký tự mô tả
ANNOT_DESC_LIMIT = 3000    # = DESC_LIMIT của make_batches: người gán thấy tối đa chừng này
THUMB_PX        = 160
RESERVE_RATE    = 0.20
DOMESTIC_SHARE  = 0.35     # mục tiêu tỉ lệ nội địa mỗi ô (chỉ tiêu tối thiểu là 30%)
MIN_DOMESTIC    = 30       # mỗi người
DOMESTIC = {"aristino", "johnhenry", "henstore", "icondenim"}

# Số slot mỗi người theo (danh mục, n_target). Biên: n_target 35/35/30; Áo/Quần/Phụ kiện 40/30/30; n_target 3 chỉ Áo/Quần.
CELLS = {
    ("áo", 1): 11, ("áo", 2): 11, ("áo", 3): 18,
    ("quần", 1): 9, ("quần", 2): 9, ("quần", 3): 12,
    ("phụ kiện", 1): 15, ("phụ kiện", 2): 15,
}
CATEGORIES = ["áo", "quần", "phụ kiện"]
PERSONS = ["A", "B"]
SLOT_START = {"A": 1, "B": 101}        # A: Q001–Q100, B: Q101–Q200


# ══════════════════════════════════════════════════════════════════
def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def featured_image_path(product):
    images = product.get("images") or []
    if not images:
        return None
    images = sorted(images, key=lambda x: (not x.get("is_featured", False), x.get("position", 9999)))
    lp = images[0].get("local_path")
    if not lp:
        return None
    local_path = Path(lp)
    candidates = [local_path, ROOT / local_path]
    if config is not None and getattr(config, "PROCESSED_DIR", None) and not local_path.is_absolute():
        candidates.append(Path(config.PROCESSED_DIR) / local_path)
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def shop_group(pid):
    return "noi_dia" if pid.split("_")[0] in DOMESTIC else "san_tmdt"


# Tạm thời; nên đọc từ guideline/type_hierarchy.csv để chỉ có MỘT nguồn bí danh.
# Khóa = đầu ra của au.map_type (xem _TYPE_MAP trong attr_utils.py); loại không có ở đây thì chỉ chấp nhận chính chuỗi loại.
_TUI = ["túi", "đeo chéo", "túi chéo", "đeo vai", "đeo hông", "đeo bụng", "bóp", "ví", "balo", "ba lô", "cặp", "clutch"]
_AO_KHOAC = ["áo khoác", "áo gió", "áo dù", "jacket", "bomber", "blazer", "cardigan"]
_GIAY = ["giày", "giầy", "sneaker", "giày thể thao", "loafer", "giày da", "giày tây"]
_DEP = ["dép", "sandal", "xăng đan", "guốc"]
TYPE_ALIASES = {
    # áo
    "áo thun": ["áo thun", "áo phông", "t-shirt", "tshirt", "polo", "ba lỗ", "tanktop", "tank top", "sát nách"],
    "áo phông": ["áo thun", "áo phông", "t-shirt", "tshirt", "polo"],
    "áo polo": ["áo polo", "polo"],
    "áo tanktop": ["ba lỗ", "tanktop", "tank top", "sát nách"],
    "áo ba lỗ": ["ba lỗ", "tanktop", "tank top", "sát nách"],
    "áo sát nách": ["ba lỗ", "tanktop", "tank top", "sát nách"],
    "áo hoodie": ["hoodie", "nỉ có mũ", "có nón", "có mũ"],
    "áo khoác hoodie": ["hoodie", "nỉ có mũ"],
    "áo sơ mi": ["áo sơ mi", "sơ mi"],
    "áo vest": ["áo vest", "vest", "blazer", "suit", "âu phục"],
    "áo bomber": _AO_KHOAC, "áo khoác bomber": _AO_KHOAC,
    "áo khoác": _AO_KHOAC, "áo khoác nhẹ": _AO_KHOAC,
    # quần
    "quần jean": ["quần jean", "jean", "jeans", "quần bò"],
    "quần kaki": ["quần kaki", "kaki", "khaki"],
    "quần short": ["quần short", "short", "quần đùi", "quần lửng", "lửng"],
    "quần shorts": ["quần short", "short", "quần đùi", "quần lửng", "lửng"],   # map_type trả nguyên 'quần shorts'
    "quần ngắn": ["quần short", "short", "quần đùi", "quần lửng", "lửng"],
    "quần lót": ["quần lót", "sịp", "boxer", "brief", "quần đùi", "đùi", "quần short", "lửng"],
    "quần boxer": ["boxer", "quần lót", "sịp"],
    "quần brief": ["brief", "quần lót", "sịp"],
    "quần sịp tam giác": ["sịp", "quần lót tam giác"],
    "quần âu": ["quần âu", "quần tây", "âu", "tây"],
    "quần dài": ["quần"],
    "quần jogger": ["jogger", "quần thể thao", "quần"],
    "quần thể thao": ["thể thao", "jogger", "quần"],
    # giày dép
    "giày": _GIAY, "giày dép": _GIAY + _DEP, "giày sneaker": _GIAY, "giày chạy bộ": _GIAY,
    "giày công sở": _GIAY + ["công sở"], "giày lười": _GIAY + ["xỏ chân"],
    "dép": _DEP, "xăng đan": _DEP,
    # túi, ví, balo
    "túi": _TUI, "túi đeo chéo": _TUI, "túi ví balo": _TUI, "balo": ["balo", "ba lô", "backpack", "bal0"] + _TUI,   # raw_type 'balo' của dữ liệu gồm cả túi đeo chéo
    "cặp công sở": _TUI,
    "ví": ["ví", "bóp", "clutch"], "ví da": ["ví", "bóp"], "ví cầm tay": ["ví cầm tay", "bóp tay", "clutch"],
    # phụ kiện
    "mũ": ["mũ", "nón", "beanie", "cap"], "mũ lưỡi trai": ["lưỡi trai", "mũ", "nón", "cap"],
    "kính mắt": ["kính", "gọng"],
}

# Đồng nghĩa chất liệu: giá trị trong attrs_in_query/material -> các cách người gán nhận ra được trong tên/mô tả.
MATERIAL_ALIASES = {
    "denim": ["denim", "jean", "bò"], "jean": ["denim", "jean", "bò"], "bò": ["denim", "jean", "bò"],
    "canvas": ["canvas", "vải bố"], "vải bố": ["canvas", "vải bố"],
    "cotton": ["cotton", "bông", "coton"], "bông": ["cotton", "bông"],
    "linen": ["linen", "đũi", "lanh"], "đũi": ["linen", "đũi"],
    "silk": ["silk", "tơ tằm", "lụa"], "tơ tằm": ["silk", "tơ tằm", "lụa"], "lụa": ["silk", "tơ tằm", "lụa"],
    "wool": ["wool", "len"], "len": ["wool", "len"],
    "pu": ["pu", "da pu"], "da pu": ["pu", "da pu"],
    "suede": ["suede", "da lộn"], "da lộn": ["suede", "da lộn"],
    "nylon": ["nylon", "vải dù"], "vải dù": ["nylon", "vải dù", "polyester", "khoác dù", "áo dù", "gió dù"],   # không dùng "dù" trần: trùng liên từ "dù"
}


def _annot_text(p):
    """Văn bản người gán nhãn thấy: tên + mô tả (tối đa ANNOT_DESC_LIMIT ký tự), đã chuẩn hóa."""
    return au.normalize(p.get("name")) + " || " + au.normalize((p.get("description") or "")[:ANNOT_DESC_LIMIT])


def type_supported(p, loai):
    """Loại (đầu ra map_type) có bằng chứng trong tên/mô tả mà người gán thấy không."""
    if not loai:
        return False
    t = _annot_text(p)
    return any(k in t for k in TYPE_ALIASES.get(loai, [loai]))


def material_supported(p, m):
    """Chất liệu phải có chữ trong tên/mô tả (test.jsonl không có trường material)."""
    if not m:
        return False
    t = _annot_text(p)
    return any(k in t for k in MATERIAL_ALIASES.get(m, [m]))


# Chất liệu dò từ chữ trong tên + mô tả (test.jsonl không có trường `material`).
# (giá trị chuẩn, regex có ranh giới từ). Giá trị chuẩn phải qua được material_supported() (khóa trong MATERIAL_ALIASES
# hoặc chính chuỗi đó có trong văn bản).
MATERIAL_DETECT = [
    ("cotton", r"cotton|coton|vải bông|chất bông"),
    ("polyester", r"polyester|poly"),
    ("spandex", r"spandex|elastane|lycra"),
    ("denim", r"denim|vải bò|vải jean"),
    ("kaki", r"vải kaki|chất kaki|khaki"),
    ("linen", r"linen|đũi|lanh"),
    ("lụa", r"lụa|silk|tơ tằm"),
    ("len", r"len|wool"),
    ("da pu", r"da pu|pu leather"),
    ("da lộn", r"da lộn|suede"),
    ("da bò", r"da bò"),
    ("da thật", r"da thật|da thuộc"),
    ("canvas", r"canvas|vải bố"),
    ("nylon", r"nylon"),
    ("nỉ", r"nỉ|fleece"),
    ("thun", r"vải thun|chất thun|thun lạnh"),
    ("kate", r"kate"),
    ("tre", r"sợi tre|bamboo"),
    ("modal", r"modal"),
    ("rayon", r"rayon|viscose"),
]
_MATERIAL_RE = [(v, re.compile(r"(?<!\w)(?:" + pat + r")(?!\w)", re.I)) for v, pat in MATERIAL_DETECT]


def detect_materials(p, loai):
    """Chất liệu có chữ trong tên + phần mô tả hiện trên thẻ (DESC_LIMIT ký tự). Bỏ giá trị trùng với loại sản phẩm."""
    text = au.normalize(p.get("name")) + " || " + au.normalize((p.get("description") or "")[:DESC_LIMIT])
    out = []
    for v, rx in _MATERIAL_RE:
        if v not in loai and v not in out and rx.search(text) and material_supported(p, v):
            out.append(v)
    return out


def seed_groups(p):
    """Các nhóm thuộc tính người viết có thể xác nhận trên thẻ; trả về {nhóm: [giá trị chuẩn]} chỉ gồm nhóm có giá trị."""
    name = au.normalize(p.get("name"))
    desc = au.normalize((p.get("description") or "")[:DESC_LIMIT])
    cat = au.normalize(p.get("category"))
    loai = au.map_type(p.get("type", ""), p.get("name", ""))
    g = {}

    colors = sorted({c for c in (au.map_color(x) for x in au.as_list(p.get("colors"))) if c and c not in loai})
    if colors:
        g["MAU"] = colors
    mats = detect_materials(p, loai)
    if mats:
        g["CHAT_LIEU"] = mats
    if cat in au.KIEU_DANG_CATEGORIES:
        kd = [v for v in au.detect_kieu_dang(name, desc) if v not in loai]
        if kd:
            g["KIEU_DANG"] = kd
    pc = [v for v in au.detect_phong_cach(name, desc) if v not in loai]
    if pc:
        g["PHONG_CACH"] = pc
    return g


def eligible_for(info, nt):
    """Có đủ nhóm cho n_target = nt không (n_target ≥ 3 chỉ Áo/Quần)."""
    if nt >= 3 and info["category"] not in ("áo", "quần"):
        return False
    return len(info["groups"]) >= nt


# ══════════════════════════════════════════════════════════════════
def main():
    if "--audit" in sys.argv:
        return audit()
    bad_path = BENCH_DIR / "bad_products.txt"
    if not bad_path.exists():
        raise SystemExit(f"Chưa có {bad_path}. Chạy v0_bad_products.py trước.")
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    bad = {line.strip() for line in open(bad_path, encoding="utf-8") if line.strip()}
    test = load_jsonl(TEST_PATH)
    test_ids = {p["id"] for p in test}
    print(f"Test: {len(test)} | bad_products: {len(bad)} | ứng viên: {len(test) - len(bad & test_ids)}")

    infos = {}
    drop = Counter()
    for p in sorted(test, key=lambda x: x["id"]):
        if p["id"] in bad:
            continue
        if not (p.get("description") or "").strip() or featured_image_path(p) is None:
            continue                                   # an toàn kép: V0 đã loại, nhưng kiểm tra lại
        loai0 = au.map_type(p.get("type", ""), p.get("name", ""))
        if not type_supported(p, loai0):
            drop["loai_khong_khop_ten_mo_ta"] += 1
            continue
        g = seed_groups(p)
        if not g:
            drop["khong_co_nhom_thuoc_tinh"] += 1
            continue
        infos[p["id"]] = {
            "product": p, "category": au.normalize(p.get("category")), "sg": shop_group(p["id"]),
            "groups": g, "n_groups": len(g),
            "loai": au.map_type(p.get("type", ""), p.get("name", "")),
        }
    print(f"Ứng viên có ít nhất 1 nhóm thuộc tính xác nhận được: {len(infos)}")
    print(f"Loại bỏ ở bước kiểm tra: {dict(drop)}  (loại không khớp tên/mô tả là bộ lọc mới; xem các ô chỉ tiêu còn đủ không)")

    # bảng khả năng cung cấp trước khi lấy mẫu
    print("\n=== Số ứng viên đủ điều kiện (danh mục × n_target ≥ × nhóm shop) ===")
    print(f"  {'':<10} {'nt≥1 nội địa/tmđt':>20} {'nt≥2':>16} {'nt≥3':>16}")
    for cat in CATEGORIES:
        row = []
        for nt in (1, 2, 3):
            d = sum(1 for i in infos.values() if i["category"] == cat and i["sg"] == "noi_dia" and eligible_for(i, nt))
            m = sum(1 for i in infos.values() if i["category"] == cat and i["sg"] == "san_tmdt" and eligible_for(i, nt))
            row.append(f"{d}/{m}")
        print(f"  {cat:<10} {row[0]:>20} {row[1]:>16} {row[2]:>16}")

    rng = random.Random(SEED)
    remaining = dict(infos)
    chosen = {p: [] for p in PERSONS}           # danh sách slot chính
    warnings = []

    def candidates(cat, nt, sg):
        return sorted(pid for pid, i in remaining.items()
                      if i["category"] == cat and i["sg"] == sg and eligible_for(i, nt))

    # Giai đoạn 1: slot chính, n_target giảm dần (khan hiếm trước), xen kẽ A/B trong từng ô
    for nt in (3, 2, 1):
        for cat in CATEGORIES:
            size = CELLS.get((cat, nt), 0)
            if not size:
                continue
            for person in PERSONS:
                dom_pool, mkt_pool = candidates(cat, nt, "noi_dia"), candidates(cat, nt, "san_tmdt")
                k_dom = min(math.ceil(DOMESTIC_SHARE * size), len(dom_pool))
                k_mkt = size - k_dom
                if len(mkt_pool) < k_mkt:
                    k_mkt = len(mkt_pool)
                    k_dom = min(size - k_mkt, len(dom_pool))
                short = size - k_dom - k_mkt
                if short > 0:
                    warnings.append(f"THIẾU {short} hạt giống cho người {person}, ô ({cat}, n_target={nt})")
                picked = [(pid, "noi_dia") for pid in rng.sample(dom_pool, k_dom)] + \
                         [(pid, "san_tmdt") for pid in rng.sample(mkt_pool, k_mkt)]
                for pid, sg in picked:
                    chosen[person].append({"pid": pid, "nt": nt, "cat": cat, "sg": sg, "reserve": 0})
                    del remaining[pid]

    # Giai đoạn 2: dự phòng 20% mỗi lớp (cùng danh mục, cùng n_target, cùng nhóm shop)
    for person in PERSONS:
        strata = Counter((s["cat"], s["nt"], s["sg"]) for s in chosen[person] if not s["reserve"])
        for (cat, nt, sg), k in sorted(strata.items()):
            r = math.ceil(RESERVE_RATE * k)
            pool = candidates(cat, nt, sg)
            take = min(r, len(pool))
            if take < r:
                warnings.append(f"Dự phòng thiếu {r - take} cho người {person}, lớp ({cat}, n_target={nt}, {sg})")
            for pid in rng.sample(pool, take):
                chosen[person].append({"pid": pid, "nt": nt, "cat": cat, "sg": sg, "reserve": 1})
                del remaining[pid]

    # Giai đoạn 3: xáo thứ tự slot chính, gán slot_id
    for idx, person in enumerate(PERSONS):
        mains = [s for s in chosen[person] if not s["reserve"]]
        reserves = sorted([s for s in chosen[person] if s["reserve"]], key=lambda s: (s["cat"], s["nt"], s["sg"], s["pid"]))
        random.Random(SEED + idx).shuffle(mains)
        for j, s in enumerate(mains):
            s["slot_id"] = f"Q{SLOT_START[person] + j:03d}"
        for j, s in enumerate(reserves, start=1):
            s["slot_id"] = f"R{person}{j:02d}"
        chosen[person] = mains + reserves

    # ── Kiểm tra ──
    print("\n=== Kiểm tra chỉ tiêu (mỗi người, chỉ slot chính) ===")
    errors = []
    for person in PERSONS:
        mains = [s for s in chosen[person] if not s["reserve"]]
        nt_c = Counter(min(s["nt"], 3) for s in mains)
        cat_c = Counter(s["cat"] for s in mains)
        dom = sum(1 for s in mains if s["sg"] == "noi_dia")
        print(f"  {person}: {len(mains)} slot | n_target {dict(sorted(nt_c.items()))} | danh mục {dict(cat_c)} | "
              f"nội địa {dom} | dự phòng {sum(1 for s in chosen[person] if s['reserve'])}")
        if len(mains) != 100:
            errors.append(f"{person}: chỉ có {len(mains)}/100 slot")
        if dom < MIN_DOMESTIC:
            errors.append(f"{person}: nội địa {dom} < {MIN_DOMESTIC}")
    all_pids = [s["pid"] for p in PERSONS for s in chosen[p]]
    assert len(all_pids) == len(set(all_pids)), "Có sản phẩm bị chọn hai lần"
    assert set(all_pids) <= test_ids and not (set(all_pids) & bad), "Hạt giống không thuộc Test hoặc nằm trong bad_products"
    for w in warnings:
        print("  [CẢNH BÁO]", w)
    for e in errors:
        print("  [LỖI CHỈ TIÊU]", e)

    # ── Xuất xlsx ──
    write_xlsx(chosen, infos)
    with open(PRIVATE / "seeds_meta.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["person", "slot_id", "seed_id", "reserve", "category", "n_target", "shop_group", "n_groups",
                    "groups", "raw_type", "loai"])
        for person in PERSONS:
            for s in chosen[person]:
                i = infos[s["pid"]]
                w.writerow([person, s["slot_id"], s["pid"], s["reserve"], s["cat"], s["nt"], s["sg"], i["n_groups"],
                            json.dumps(i["groups"], ensure_ascii=False), i["product"].get("type"), i["loai"]])

    log = ["\n## V1 — chọn hạt giống",
           f"- seed={SEED}; DESC_LIMIT={DESC_LIMIT}; DOMESTIC_SHARE={DOMESTIC_SHARE}; RESERVE_RATE={RESERVE_RATE}",
           f"- ứng viên: {len(infos)}/{len(test)} (bad_products {len(bad)}); loại bỏ: {dict(drop)}; ANNOT_DESC_LIMIT={ANNOT_DESC_LIMIT}",
           f"- ô chỉ tiêu mỗi người: {', '.join(f'{k[0]}/n{k[1]}={v}' for k, v in CELLS.items())}"]
    for person in PERSONS:
        mains = [s for s in chosen[person] if not s["reserve"]]
        log.append(f"- {person}: {len(mains)} slot, nội địa {sum(1 for s in mains if s['sg'] == 'noi_dia')}, "
                   f"dự phòng {sum(1 for s in chosen[person] if s['reserve'])}")
    log += [f"- CẢNH BÁO: {w}" for w in warnings] + [f"- LỖI: {e}" for e in errors]
    with open(LOG_DIR / "log_B.md", "a", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")

    print(f"\nĐã lưu: {BENCH_DIR / 'seeds_A.xlsx'}, {BENCH_DIR / 'seeds_B.xlsx'}")
    print("V1 hoàn thành." if not errors else "V1 xong NHƯNG chưa đủ chỉ tiêu: ghi mục 12 hoặc bổ sung trước khi viết truy vấn.")


# ══════════════════════════════════════════════════════════════════
def audit():
    """python v1_seeds.py --audit : kiểm 200 hạt giống của queries_200.csv theo tiêu chí loại/chất liệu mới."""
    prods = {p["id"]: p for p in load_jsonl(TEST_PATH)}
    bad = []
    with open(BENCH_DIR / "queries_200.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            p = prods[r["seed_id"]]
            why = []
            loai = au.map_type(p.get("type", ""), p.get("name", ""))
            mat = ""
            if not type_supported(p, loai):
                why.append("loai")
            for part in (r["attrs_in_query"] or "").split(";"):
                k, _, v = part.partition("=")
                if k.strip() == "chất liệu" and not material_supported(p, au.normalize(v.strip())):
                    why.append("chat_lieu")
                    mat = v.strip()
            if why:
                bad.append((r["query_id"], r["query_text"], (p.get("name") or "")[:60], "+".join(why),
                            f"loai={loai!r} raw_type={p.get('type')!r}" + (f" mat={mat!r}" if mat else "")))
    for b in bad:
        print(*b, sep=" | ")
    print(f"{len(bad)}/200 hạt giống không qua kiểm tra")
    print("Lưu ý: chất liệu có thể báo nhầm khi người viết dùng từ đồng nghĩa ('vải bông' thay 'cotton'); xem từng dòng.")


# ══════════════════════════════════════════════════════════════════
HEADERS = ["slot_id", "seed_id", "shop", "category", "name", "colors", "description", "image",
           "n_target", "reserve", "query_text", "attrs_in_query", "skipped_reason"]
RULES = [
    "A. QUY TRÌNH. Mỗi slot một truy vấn; không tự chọn hạt giống. Xem tên, mô tả, màu, ảnh và n_target; chọn đúng n_target nhóm "
    "thuộc tính xác nhận được trên thẻ (n_target = 3+ nghĩa là từ 3 nhóm trở lên). Hạt giống không dùng được: lấy dự phòng đầu tiên "
    "(dòng nền vàng) cùng danh mục và cùng n_target, ghi lý do vào skipped_reason.",
    "B1. Tiếng Việt tự nhiên như người mua gõ vào ô tìm kiếm, 2–12 từ. Bắt buộc có loại sản phẩm (được dùng cách gọi khác của cùng một loại, "
    "vd 'áo phông' thay 'áo thun') và ĐÚNG n_target thuộc tính ngoài loại, không thêm, không thiếu.",
    "B2. Chỉ có bốn nhóm thuộc tính: màu, chất liệu, kiểu dáng, phong cách. Mỗi nhóm tối đa một giá trị.",
    "B3. KHÔNG thêm ràng buộc thừa: mọi chi tiết ngoài loại và các thuộc tính trong attrs_in_query (cổ tròn, tay ngắn, có mũ, có túi, họa tiết, "
    "mùa, dịp mặc...) đều bị người kiểm loại. Chữ 'nam' được phép vì cả danh mục là đồ nam.",
    "C1. Xác nhận trên thẻ. Màu: phải có trong colors VÀ nhìn thấy trong ảnh đại diện (nhiều màu thì lấy màu thấy trong ảnh). "
    "Chất liệu: phải có chữ trong tên hoặc phần mô tả hiện trên thẻ. Kiểu dáng, phong cách: phải có chữ trong tên hoặc mô tả. "
    "Không suy đoán thuộc tính thẻ không nói rõ.",
    "C2. Mã màu như 'GREY ST', 'WHITE CK' chỉ là mã nội bộ: viết tên màu thật nhìn thấy trong ảnh ('xám', 'trắng'). "
    "Màu trong colors mâu thuẫn với ảnh: dùng dự phòng, ghi skipped_reason='mau_mau_thuan'. "
    "Tên và ảnh mâu thuẫn về loại: dùng dự phòng, ghi skipped_reason='loai_mau_thuan'.",
    "D. CẤM: chép tên sản phẩm hoặc bất kỳ cụm ≥ 4 từ liên tiếp trong name; mã sản phẩm/SKU; tên thương hiệu/shop; giá; size; "
    "từ khuyến mãi (giảm giá, sale, freeship...); hai truy vấn trùng nhau sau khi bỏ dấu câu và chữ hoa.",
    "E. Trên toàn bộ 100 truy vấn của mỗi người: tối đa 40% theo thứ tự loại, màu, thuộc tính khác (hãy đổi thứ tự thường xuyên); "
    "ít nhất 30% dùng cách nói đồng nghĩa có trong attr_dictionary.xlsx (vd 'ôm sát' thay 'slim fit', 'vải bông' thay 'cotton'). "
    "Đồng nghĩa phải đúng nghĩa với thuộc tính trên thẻ; attrs_in_query ghi giá trị chuẩn, query_text ghi cách nói của bạn.",
    "F. attrs_in_query: dạng nhóm=giá trị, ngăn cách bằng ';', vd 'màu=xám; chất liệu=cotton'. Chỉ dùng bốn khóa ở B2, không ghi loại sản phẩm. "
    "Số nhóm phải bằng n_target (hoặc ≥ 3 nếu là 3+).",
    "G. Không xem: truy vấn của người kia, kết quả của hệ thống nào, truy vấn giả (pseudo_*.csv). Không dùng công cụ gợi ý hay mô hình "
    "ngôn ngữ lớn. Truy vấn overlap (Q086–Q100, Q186–Q200) viết như truy vấn thường. Mục tiêu tốc độ: không quá 55 giây mỗi truy vấn.",
    "H. TỰ KIỂM trước khi lưu: 2–12 từ và có loại sản phẩm; số thuộc tính đúng n_target, mỗi nhóm một giá trị; mỗi thuộc tính đã đối chiếu "
    "thẻ (màu cả với ảnh); không ràng buộc thừa, không cụm 4 từ từ tên, không thương hiệu/giá/size/mã; attrs_in_query đúng định dạng và khóa.",
    "VÍ DỤ (n_target = 2; quần short denim, màu xám). ĐÚNG: 'quần short vải bò màu xám' -> 'màu=xám; chất liệu=denim'. "
    "SAI: 'quần short nam xám vải bò dáng suông' (3 thuộc tính); 'quần short xám chất bò có túi' ('có túi' là ràng buộc thừa); "
    "'quần short nam form trên gối' (chép cụm 4 từ từ tên).",
]


def write_xlsx(chosen, infos):
    import openpyxl
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    try:
        from PIL import Image as PILImage
    except ImportError:
        PILImage = None
        print("  [CẢNH BÁO] Chưa cài Pillow (pip install pillow): file xlsx sẽ không có ảnh.")

    widths = {"slot_id": 9, "seed_id": 20, "shop": 12, "category": 10, "type": 14, "name": 38,
              "colors": 16, "description": 60, "image": 24, "n_target": 9, "reserve": 9, "query_text": 38,
              "attrs_in_query": 30, "skipped_reason": 22}
    keep_alive = []
    for person in PERSONS:
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "seeds"
        ws.append(HEADERS)
        for c in ws[1]:
            c.font = Font(bold=True)
            c.fill = PatternFill("solid", fgColor="DDEBF7")
        for i, h in enumerate(HEADERS, start=1):
            ws.column_dimensions[get_column_letter(i)].width = widths[h]
        ws.freeze_panes = "C2"
        img_col = HEADERS.index("image") + 1

        for r, s in enumerate(chosen[person], start=2):
            info = infos[s["pid"]]
            p = info["product"]
            ws.append([s["slot_id"], s["pid"], p.get("shop"), s["cat"], p.get("name"),
                       "; ".join(au.as_list(p.get("colors"))),
                       (p.get("description") or "")[:DESC_LIMIT], None, s["nt"] if s["nt"] < 3 else "3+",
                       s["reserve"], None, None, None])
            ws.row_dimensions[r].height = 125
            for c in ws[r]:
                c.alignment = Alignment(wrap_text=True, vertical="top")
            if s["reserve"]:
                for c in ws[r]:
                    c.fill = PatternFill("solid", fgColor="FFF2CC")
            path = featured_image_path(p)
            if PILImage is not None and path is not None:
                try:
                    im = PILImage.open(path).convert("RGB")
                    im.thumbnail((THUMB_PX, THUMB_PX))
                    buf = io.BytesIO()
                    im.save(buf, format="PNG")
                    buf.seek(0)
                    xl = XLImage(buf)
                    keep_alive.append(buf)
                    ws.add_image(xl, f"{get_column_letter(img_col)}{r}")
                except Exception as e:                   # ảnh hỏng: ghi chú vào ô thay vì dừng
                    ws.cell(row=r, column=img_col, value=f"(lỗi ảnh: {e.__class__.__name__})")

        ws2 = wb.create_sheet("huong_dan")
        ws2.column_dimensions["A"].width = 130
        ws2.append(["Quy tắc viết truy vấn (kế hoạch mục 4.3). Dòng nền vàng là hạt giống dự phòng."])
        ws2["A1"].font = Font(bold=True)
        for rule in RULES:
            ws2.append([rule])
            ws2.cell(row=ws2.max_row, column=1).alignment = Alignment(wrap_text=True, vertical="top")
        ws2.append([f"Slot chính của người {person}: Q{SLOT_START[person]:03d}–Q{SLOT_START[person] + 99:03d}. "
                    "Overlap (cả hai cùng gán nhãn): Q086–Q100 và Q186–Q200."])
        wb.save(BENCH_DIR / f"seeds_{person}.xlsx")


if __name__ == "__main__":
    main()