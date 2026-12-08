"""Shared cleaning for ViMFD product data (local brands, Tiki, Lazada).

clean_dataset order: Vietnamese name -> scope filter -> name cleanup -> category -> images
-> description -> colors -> text -> text_seg (model input) -> text_group.

Output of one source: <out_dir>/{name}_clean.jsonl + <out_dir>/images/ (square 224x224, .jpg/.png).
"""
import argparse, hashlib, html, json, os, re, unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MAX_RATIO = 3.0    # max long side / short side of an image
IMAGE_SIZE = 224   # exported images are IMAGE_SIZE x IMAGE_SIZE
MAX_SEG_SYLLABLES = 300  # only the first N syllables are word-segmented (PhoBERT input is cut at 256 tokens anyway)

# C1: đường dẫn tuyệt đối tới thư mục chứa model VnCoreNLP (py_vncorenlp)
VNCORENLP_DIR = r"C:\Users\DELL\Downloads\vimfd-v4\vncorenlp"


# ---------------------------------------------------------------- IO
def parse_args(default_src):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=default_src)
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--root", default="data/raw", help="base dir of images' local_path (raw local_path = images/<source>/...)")
    ap.add_argument("--check-files", dest="check_files", action="store_true", help=argparse.SUPPRESS)  # kept for old commands
    ap.add_argument("--no-check-files", dest="check_files", action="store_false",
                    help="skip image verification + phash (default: verify and hash every image)")
    ap.set_defaults(check_files=True)
    ap.add_argument("--min-side", type=int, default=100, help="min image side in px with --check-files")
    return ap.parse_args()


def load_jsonl(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(l) for l in f if l.strip()]


def save_jsonl(rows, out_dir, name):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / f"{name}_clean.jsonl", "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)} rows kept")


def to_square(im, size=IMAGE_SIZE):
    """PIL image -> RGB size x size: keep aspect ratio, pad with white (no crop, no distortion).

    One function for both product images (export_images) and user-uploaded query images,
    so gallery and query always go through the same preprocessing.
    """
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.getchannel("A"))
        im = bg
    else:
        im = im.convert("RGB")
    w, h = im.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def _out_rel(rel):
    """Output name: .png stays .png, .jpg/.jpeg -> .jpg, anything else (webp, gif, ...) -> .jpg."""
    p = Path(rel)
    ext = p.suffix.lower()
    if ext == ".png":
        out = p.with_suffix(".png")
    elif ext in (".jpg", ".jpeg"):
        out = p.with_suffix(".jpg")
    else:  # keep the original extension in the name so it cannot clash with a real .jpg of the same stem
        out = p.with_name(f"{p.stem}_{ext.lstrip('.') or 'img'}.jpg")
    return out.as_posix()


def _export_one(src, dst):
    from PIL import Image
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        with Image.open(src) as im:
            out = to_square(im)
        if dst.suffix == ".png":
            out.save(tmp, "PNG")
        else:
            out.save(tmp, "JPEG", quality=95)
        os.replace(tmp, dst)  # new file; never writes through a hard link into the raw image
        return True
    except Exception as e:
        if tmp.exists():
            tmp.unlink()
        print(f"  skip unreadable image {src}: {e}")
        return False


def export_images(rows, root, out_dir, workers=8):
    """Write kept images to <out_dir>/images/ as square IMAGE_SIZE .jpg/.png and update local_path.

    Images that fail to convert are removed from their product; products left without
    images are dropped. Returns the surviving rows.
    """
    jobs = {}  # output rel path -> source file
    for r in rows:
        for im in r["images"]:
            rel = "images/" + _out_rel(im["local_path"].split("images/", 1)[1])
            src = Path(root) / im["local_path"]
            if jobs.setdefault(rel, src) != src:
                raise ValueError(f"two different source images map to {rel}: {jobs[rel]} and {src}")
            im["local_path"] = rel

    todo = []
    for rel, src in jobs.items():
        dst = Path(out_dir) / rel
        # st_nlink > 1 -> hard link to a raw image (old export without resize) -> redo
        if dst.exists() and dst.stat().st_nlink == 1:
            continue
        todo.append((src, dst))
    with ThreadPoolExecutor(workers) as ex:
        ok = list(ex.map(lambda a: _export_one(*a), todo))
    failed = {dst for (_, dst), good in zip(todo, ok) if not good}

    # pHash của ẢNH ĐÃ EXPORT (224x224): cùng ảnh, cùng hàm _inspect mà build_splits.py /
    # data_validation.py dùng, nên giá trị lưu trong _clean.jsonl khớp với hai script đó.
    # (clean_images() chỉ băm ảnh gốc, kích thước khác nên hash lệch vài bit.)
    ok_rels = [rel for rel in jobs if (Path(out_dir) / rel) not in failed]
    with ThreadPoolExecutor(workers) as ex:
        ph = dict(zip(ok_rels, ex.map(lambda rel: _inspect(Path(out_dir) / rel, 1), ok_rels)))

    n_bad = 0
    for r in rows:
        for im in r["images"]:
            if im["local_path"] in ph:
                im["phash"] = ph[im["local_path"]]
        keep = [im for im in r["images"] if (Path(out_dir) / im["local_path"]) not in failed]
        n_bad += len(r["images"]) - len(keep)
        for pos, im in enumerate(keep, 1):
            im["position"] = pos
        r["images"] = keep
    kept = [r for r in rows if r["images"]]
    print(f"images: {len(jobs)} files, {len(todo)} newly written, {n_bad} unreadable removed, "
          f"{len(rows) - len(kept)} products dropped (no image) -> {out_dir}/images/")
    return kept


def save_dataset(rows, a, name):
    rows = export_images(rows, a.root, a.out_dir)
    save_jsonl(rows, a.out_dir, name)


def drop(rows, cond, reason):
    kept = [r for r in rows if not cond(r)]
    print(f"{reason}: -{len(rows) - len(kept)}")
    return kept


# ---------------------------------------------------------------- text
_HTML = re.compile(r"<[^>]+>")
_JUNK = re.compile("[\u200b-\u200d\ufeff\u00ad\ufe0f]")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_LBL = r"(?:chất liệu|màu sắc|kiểu dáng|thiết kế|size|kích thước|bảo hành|xuất xứ|sản xuất|form|hướng dẫn)"
_SPLIT = re.compile(rf"(?<=[.!?…])\s+|\n+|[▪•●◆■►➤\u2705\u2714\u2B50\u2728\U0001F300-\U0001FAFF]|\s(?=(?i:{_LBL})\s*:)")
_LEAD_LBL = re.compile(rf"{_LBL}\s*:", re.I)  # sentence starts with an attribute label (kept even if no VI chars)
_GLUED    = re.compile(r"[a-zà-ỹ][A-Z][a-z]")  # camelCase-glued attribute blocks (Lazada noise)
_CODE = re.compile(r"\b(?=[A-Z0-9-]*\d)[A-Z0-9][A-Z0-9-]{4,}\b")  # SKU-like token

# C6: regex nhận diện ký tự/nhóm lạ đứng đầu tên Lazada (≮N≯, [tag], {tag}, ký hiệu)
_LEAD_JUNK = re.compile(r"^(?:≮\d+≯|\[[^\]]{0,50}\]|\{[^}]{0,50}\}|[^\w\s(]|\s)+")

# Base promo filter — áp cho cả 3 nguồn
# C3: thêm giặt ủi, link, hashtag vào _PROMO
_PROMO = re.compile(
    r"free ?ship|miễn phí vận chuyển|ship cod|\bcod\b|voucher|khuyến mãi|giảm giá|mua \d+ tặng|flash ?sale"
    r"|inbox|hotline|zalo|fanpage|liên hệ|đặt hàng|cam kết|đổi trả|bảo hành|hoàn tiền"
    r"|https?://|www\.|#\w+|giặt (?:nhẹ|tay|máy|riêng|bằng|với|ở)|nước giặt|thuốc tẩy|chất tẩy|hóa chất|phơi|lộn trái|là ủi",
    re.I)

# Tiki: boilerplate thuế/vận chuyển cuối mỗi trang sản phẩm
_PROMO_TIKI = re.compile(
    r"giá sản phẩm trên tiki đã bao gồm thuế|phụ phí hàng cồng kềnh"
    r"|thuế nhập khẩu.*đơn hàng|phát sinh thêm chi phí",
    re.I | re.S)

# Lazada: spec table header + CTA shop
_PROMO_LAZADA = re.compile(
    r"^(?:product details|specifications|highlights)$"
    r"|^(?:sku|brand|fit type|fabric elasticity|fabric type|clothing material|occasion"
    r"|pattern|style|sleeve|collar|closure|origin|season|seller warranty"
    r"|manufacturing|user.?manual|place of origin|warning|model type|shoes closure"
    r"|leather material)\s*[:\s]"
    r"|theo dõi.*(?:shop|cửa hàng)|đánh giá 5 sao|nhấn theo dõi"
    r"|chào mừng.*cửa hàng|follow the store|contact.*customer service"
    r"|if you want to report|view more$",
    re.I)

# Local brand (Aristino…): care instructions + disclaimer + mix match
_PROMO_LOCAL = re.compile(
    r"giặt máy|giặt tay|không.*(?:tẩy|hóa chất)|phơi.*bóng mát|phơi vắt ngang"
    r"|sấy thùng|là ở nhiệt độ|ủi.*độ c|nhiệt độ.*giặt|chế độ nhẹ"
    r"|giặt mặt trái|giặt với.*cùng màu|hướng dẫn bảo quản|hướng dẫn giặt"
    r"|hình ảnh chỉ mang tính chất minh họa|hình ảnh có thể không phản ánh"
    r"|màu sắc thực tế.*khác|lưu ý.*màn hình hiển thị"
    r"|mix match\s*:",
    re.I)

# FIX-SIZECHART: áp _SIZECHART cho cả 3 nguồn (trước đây chỉ Tiki)
_SIZECHART = re.compile(
    r"\d+\s*[-–]\s*\d+\s*kg|\bcao\s*\d[\.,]\d|\bbảng size\b"
    r"|size\s*[a-z0-9]{1,4}\s*:\s*\d|\bvòng eo\s*\d",
    re.I)

# C4: Mapping màu Anh → Việt cho Lazada (cụm dài trước cụm ngắn)
_EN2VI_COLOR = {
    "army green": "xanh rêu", "navy blue": "xanh navy", "navy": "xanh navy", "coffee": "nâu",
    "cream": "kem", "black": "đen", "white": "trắng", "grey": "xám", "gray": "xám",
    "blue": "xanh dương", "green": "xanh lá", "red": "đỏ", "pink": "hồng", "purple": "tím",
    "brown": "nâu", "beige": "be", "khaki": "kaki", "orange": "cam", "yellow": "vàng",
    "gold": "vàng", "silver": "bạc", "rêu": "xanh rêu",
}

# Vietnamese test: a diacritic letter, or a common unaccented Vietnamese word.
_VI_CHARS = re.compile("[ăâêôơưđàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]", re.I)
_VI_WORDS = re.compile(r"\b(?:ao|quan|giay|dep|tui|khoac|thun|somi|so mi|that lung|ca vat|dong ho|kinh|nam)\b", re.I)

# Field labels repeating info already in name/metadata ("Tên sản phẩm: ... Mã sản phẩm: ...").
_LABELS = "tên sản phẩm|tên sp|mã sản phẩm|mã sp|thương hiệu"
_FIELD = re.compile(
    rf"(?:{_LABELS})\s*:\s*.*?(?=\s(?:{_LABELS}|chất liệu|màu sắc|kiểu dáng|thiết kế|size|kích thước|mô tả|xuất xứ|sản xuất)\s*:|\n|$)",
    re.I)

# Promo tokens only trimmed at the two ends of a name; unknown ALL-CAPS brand prefix dropped.
_TOK = r"(?:hot trend|hot|sale|freeship|free ship|siêu hot|hàng mới về|hàng mới|cao cấp|best seller|bán chạy|loại 1|giá rẻ|chính hãng|20\d\d)"
_LEAD = re.compile(rf"^(?:{_TOK}\b[\W_]*)+", re.I)
_TRAIL = re.compile(rf"(?:[\W_]*\b{_TOK})+$", re.I)
_KEEP_CAPS = {"aristino", "owen", "icondenim", "johnhenry", "henstore", "john", "polo", "jean", "jeans", "kaki", "khaki",
              "combo", "slim", "basic", "jogger", "hoodie", "short", "shorts", "boxer", "unisex", "oversize",
              "jeep", "speedo"}


def is_vietnamese(s):
    return bool(_VI_CHARS.search(s) or _VI_WORDS.search(s))


def clean_text(s):
    """NFKC (also folds fancy Unicode fonts), unescape HTML, drop tags / zero-width / emoji / 【】, collapse spaces."""
    s = unicodedata.normalize("NFKC", html.unescape(s or ""))
    s = _EMOJI.sub(" ", _JUNK.sub("", _HTML.sub(" ", s)))
    # C2: dọn dãy ký hiệu lặp (===, ---, ***…)
    s = re.sub(r"[=\-_*~#+|]{3,}", " ", s)
    return re.sub(r"\s+", " ", re.sub("[\u00a0【】]", " ", s)).strip()


def sentences(raw):
    s = unicodedata.normalize("NFKC", html.unescape(raw or ""))
    s = _FIELD.sub(" ", _JUNK.sub("", _HTML.sub("\n", s)))
    return [x for x in (clean_text(p) for p in _SPLIT.split(s)) if len(x) >= 3]


_NOT_CODE = re.compile(r"(?:\d?X{0,3}[SML]|\d?XL)(?:-(?:\d?X{0,3}[SML]|\d?XL))+|UV\d+|SPF\d+|\d+-?\d*(?:KG|CM|PCS|ML|MM|G)|\d*PCS", re.I)


def clean_name(name):
    """Cleaned name -> name without SKU codes / promo tokens / junk prefix / brand prefix.

    C6: bỏ ký tự/nhóm lạ đầu tên (≮N≯, [tag], ký hiệu) trước khi xử lý phần còn lại.
    SKU giờ được giữ lại trong tên (không lưu sku_code riêng).
    """
    # Bỏ prefix lạ đặc trưng của Lazada
    name = _LEAD_JUNK.sub("", name)
    name = _TRAIL.sub("", _LEAD.sub("", name))
    name = re.sub(r"\s+", " ", re.sub(r"\(\s*\)|\[\s*\]", "", name)).strip(" -–|,")
    w = name.split()
    if len(w) >= 3 and re.fullmatch(r"[A-Z]{4,}", w[0]) and w[0].lower() not in _KEEP_CAPS \
            and any(c.islower() for c in name):
        name = " ".join(w[1:]).strip(" -–|,")
    letters = [c for c in name if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.6:
        name = name.lower()
    return name[:1].upper() + name[1:]


# ---------------------------------------------------------------- color
_COLOR_NAME = re.compile(
    r"\bmàu\s+(đen|trắng|xám|ghi|đỏ|cam|vàng|hồng|tím|nâu|kem|be"
    r"|xanh(?:\s(?:dương|lá|rêu|navy|than|bộ đội|ngọc|biển|đen|coban))?)\b", re.I)
# Used in build_text and _norm_color: only write color when it is a real colour word.
_COLOR_WORD = re.compile(r"\b(?:đen|trắng|xám|ghi|đỏ|cam|vàng|hồng|tím|nâu|kem|be|xanh)\b", re.I)


# ---------------------------------------------------------------- category
# Three real categories. Raw values vary (ao / áo / Áo ...).
# "Khác" ở Tiki gồm đồ lót, đồ bơi, đồ ngủ → không map thành "quần", để None để drop ở per-source script.
_CATEGORY = {"ao": "áo", "quan": "quần", "phu kien": "phụ kiện"}

# Tiki type nằm trong category "Khác" cần drop (không phải thời trang nam thông thường)
_TIKI_DROP_TYPES = {"do-lot-nam", "do-boi-do-di-bien-nam", "do-ngu-do-mac-nha-nam"}


def norm_category(c):
    """Raw category -> 'áo' | 'quần' | 'phụ kiện' (None if unknown)."""
    k = unicodedata.normalize("NFD", str(c or "").casefold().replace("đ", "d"))
    k = "".join(ch for ch in k if not unicodedata.combining(ch))
    return _CATEGORY.get(re.sub(r"[\W_]+", " ", k).strip())


# ---------------------------------------------------------------- word segmentation (PhoBERT input)
# C7: đổi sang VnCoreNLP, lowercase trước khi tách từ
_RDR = None


def segment(text):
    global _RDR
    if _RDR is None:
        import py_vncorenlp
        cwd = os.getcwd()
        try:
            _RDR = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=VNCORENLP_DIR)
        finally:
            os.chdir(cwd)   # py_vncorenlp chdir vào save_dir và không đổi lại
    text = " ".join((text or "").lower().split()[:MAX_SEG_SYLLABLES])
    return " ".join(_RDR.word_segment(text)) if text else ""


def preprocess_query(query):
    """Search query -> model input, same pipeline as product `text_seg` (clean + segment)."""
    return segment(clean_text(query))


# ---------------------------------------------------------------- scope (men's fashion only; accessories stay)
_NON_MEN = re.compile(r"\b(?:nữ|bé gái|bé trai|trẻ em|cho bé|em bé|bé|kids?|children|girls?|women|woman|ladies|lady)\b", re.I)
_UNISEX = re.compile(r"unisex|couple|cặp đôi|\bnam\b.{0,25}\bnữ\b|\bnữ\b.{0,25}\bnam\b"
                     r"|\bmen\b.{0,20}\bwomen\b|\bwomen\b.{0,20}\bmen\b", re.I)
# Women-only items that carry no gender word (never rescued by "unisex").
_WOMEN_ITEM = re.compile(r"\b(?:váy|đầm|yếm|áo hai dây|áo 2 dây|croptop|bikini|áo ngực|đồ bầu|hoa tai|khuyên tai|bông tai"
                         r"|kẹp tóc|cài tóc|trâm cài|skirt|earrings?|lingerie)\b", re.I)
_OFF = re.compile(r"móng tay|ốp lưng|tai nghe|đồ chơi|mô hình|mỹ phẩm|nước hoa|\bson\b|dầu gội|búp bê", re.I)
_SHOE_CAT = re.compile(r"\bgiày\b|\bdép\b|\bsneaker\b|\bsandal\b|\bboot\b|\bbốt\b|\bxăng đan\b", re.I)


def in_scope(name):
    if _OFF.search(name) or _WOMEN_ITEM.search(name):
        return False
    return bool(_UNISEX.search(name) or not _NON_MEN.search(name))


def in_scope_with_category(name, category):
    """Mở rộng in_scope: lọc thêm category giày/dép (Lazada có category='giày' riêng).
    Per-source script nên gọi hàm này thay cho in_scope khi có trường category.
    """
    if category and _SHOE_CAT.search(str(category)):
        return False
    return in_scope(name)


# ---------------------------------------------------------------- images
# FIX-PHASH: pHash 64-bit (DCT 8x8 trên thumbnail 32x32) — khôi phục để build_splits dùng gom nhóm.
# Trả về chuỗi hex 16 ký tự, hoặc None nếu ảnh phẳng/lỗi.
import numpy as np
_N = 32
_DCT_MAT = np.array([[np.cos(np.pi * (2 * j + 1) * k / (2 * _N))
                       for j in range(_N)] for k in range(_N)], dtype=np.float64)


def _phash64(gray_img):
    """pHash 64-bit: resize 32x32, DCT, lấy 8x8 tần số thấp, so với median."""
    from PIL import Image
    a = np.asarray(gray_img.resize((_N, _N), Image.Resampling.LANCZOS), dtype=np.float64)
    low = (_DCT_MAT @ a @ _DCT_MAT.T)[:8, :8].ravel()
    bits = low > np.median(low[1:])
    h = int("".join("1" if b else "0" for b in bits), 2)
    return None if h == 0 else f"{h:016x}"


def _inspect(path, min_side):
    """pHash hex (16 chars) if the image opens, is big enough and has a sane aspect ratio, else None."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            w, h = im.size
            if min(w, h) < min_side or max(w, h) / min(w, h) > MAX_RATIO:
                return None
            gray = im.convert("L")
            std = np.array(gray, dtype=np.float32).std()
        if std < 3:
            return None  # flat / placeholder image
        return _phash64(gray)
    except Exception:
        return None


_MISSING = Counter()  # images listed in the data but absent on disk, per source folder


def clean_images(images, root, check_files, min_side):
    """Keep downloaded images that exist on disk with unique URL (optionally readable, sized, hashed); renumber positions.

    phash ở đây tính từ ảnh GỐC, chỉ dùng để lọc ảnh phẳng/lỗi. Giá trị được lưu vào
    _clean.jsonl (images[].phash) bị ghi đè trong export_images() bằng pHash của ảnh
    đã export 224x224 (_KEEP_FIELDS giữ nguyên toàn bộ 'images' nên phash đi theo).
    """
    out, seen = [], set()
    for im in sorted(images or [], key=lambda i: i.get("position") or 0):
        url, lp = im.get("url"), im.get("local_path")
        if not url or not lp or url in seen:
            continue
        lp = lp.replace("\\", "/")
        f = Path(root) / lp
        if not f.is_file():
            _MISSING[lp.split("images/", 1)[-1].split("/")[0]] += 1
            continue
        phash = None
        if check_files:
            phash = _inspect(f, min_side)
            if not phash:
                continue
        seen.add(url)
        # FIX-PHASH: giữ 'phash' trong dict ảnh để build_splits dùng cho grouping;
        # _KEEP_FIELDS không có 'phash' nên nó sẽ không xuất hiện trong file _clean.jsonl cuối.
        # Nếu muốn persist phash vào jsonl (để tái dùng mà không tính lại), thêm "phash" vào _KEEP_FIELDS.
        out.append({"url": url, "position": len(out) + 1, "alt": im.get("alt"),
                    "local_path": lp, "phash": phash})
    return out


# ---------------------------------------------------------------- description / text
def _source_filters(source):
    """Trả về tuple (promo_extra, sizechart) filter theo nguồn.

    FIX-SIZECHART: áp _SIZECHART cho cả 3 nguồn (trước đây chỉ Tiki).
    Lazada và local brand cũng thường có bảng size trong mô tả.
    """
    src = (source or "").lower()
    if "tiki" in src:
        return (_PROMO_TIKI, _SIZECHART)
    if "lazada" in src:
        return (_PROMO_LAZADA, _SIZECHART)   # FIX-SIZECHART: thêm _SIZECHART
    return (_PROMO_LOCAL, _SIZECHART)         # FIX-SIZECHART: thêm _SIZECHART


def clean_descriptions(rows, group_fn, min_count=20, min_ratio=0.01):
    """Keep only Vietnamese, non-promotional, non-duplicate sentences that are not template boilerplate
    (repeated in >= max(min_count, min_ratio * group size) docs).

    Filter theo nguồn:
    - _PROMO       : áp dụng cho cả 3 nguồn (promo/CTA chung + giặt ủi + link + hashtag)
    - _PROMO_TIKI  : boilerplate thuế + _SIZECHART, chỉ Tiki
    - _PROMO_LAZADA: spec table + CTA shop + _SIZECHART, chỉ Lazada
    - _PROMO_LOCAL : care instructions + disclaimer + mix match + _SIZECHART, chỉ local brand
    """
    df, size = defaultdict(Counter), Counter()
    for r in rows:
        r["_s"], r["_g"] = sentences(r.get("description")), group_fn(r)
        size[r["_g"]] += 1
        df[r["_g"]].update({s.casefold() for s in r["_s"]})
    for r in rows:
        g, sents = r.pop("_g"), r.pop("_s")
        thr = max(min_count, min_ratio * size[g])
        promo_src, sizechart_src = _source_filters(r.get("source", ""))
        kept, seen = [], set()
        for s in sents:
            k = s.casefold()
            if _PROMO.search(s):                       continue   # promo chung
            if promo_src and promo_src.search(s):      continue   # promo theo nguồn
            if sizechart_src and sizechart_src.search(s): continue  # size chart (tất cả nguồn)
            if df[g][k] >= thr:                        continue   # boilerplate lặp lại
            if k in seen:                              continue   # trùng trong doc
            if not (is_vietnamese(s) or (_LEAD_LBL.match(s) and len(s.split()) <= 8)):
                continue
            if len(_GLUED.findall(s)) >= 3:            continue   # camelCase Lazada
            seen.add(k)
            kept.append(s)
        r["_kept"] = kept
        r["description"] = " ".join(kept)


def _tokens(s):
    return int(len(s.split()) * 1.4) + 1  # rough PhoBERT estimate: ~1.4 subword tokens per syllable


_ATTR = re.compile(
    r"\b(?:cổ|tay|form|dáng|họa tiết|túi|cạp|ống|vải|co giãn|mùa|kiểu|thiết kế|chất liệu)\b", re.I)

_TOKEN_BUDGET = 200   # PhoBERT cắt ở 256; để 56 token dự phòng cho tokenizer overhead


def _norm_color(c):
    """Chuẩn hóa một giá trị màu thô → tên màu tiếng Việt, hoặc None nếu rác.

    C4: dùng regex để khớp từng key trong _EN2VI_COLOR (cụm dài ưu tiên nhờ thứ tự dict).
    """
    c = re.sub(r"(?i)^màu\s+|\d+|\bin\b|ngẫu nhiên|[^\w\s]", " ", str(c)).strip().lower()
    for k, v in _EN2VI_COLOR.items():
        if re.search(rf"\b{re.escape(k)}\b", c):
            return v
    return c if _COLOR_WORD.search(c) else None


def build_text(r):
    """Model input: name + color + description sentences có thuộc tính (token budget 200).

    C5: material đã bị bỏ, không còn dòng "Chất liệu …" trong text.
    C9: giữ tối đa 5 màu (thay vì 3).
    """
    # C9: đổi [:3] -> [:5]
    colors = list(dict.fromkeys(filter(None, (_norm_color(c) for c in (r.get("colors") or [])))))[:5]
    parts = [r["name"]]
    if colors:
        parts.append("Màu " + ", ".join(colors))
    name_lower = r["name"].casefold()
    name_words = set(name_lower.split())
    kept_sorted = sorted(r.pop("_kept"), key=lambda s: (0 if _ATTR.search(s) else 1))
    budget = _TOKEN_BUDGET - sum(_tokens(p) for p in parts)
    for s in kept_sorted:
        s = s.rstrip(".!?… ")
        s_words = set(s.casefold().split())
        if s_words and len(name_words & s_words) / max(len(name_words), 1) >= 0.8 \
                and len(s_words) <= len(name_words) + 4:
            continue
        t = _tokens(s)
        if t > budget:
            continue
        parts.append(s)
        budget -= t
    return ". ".join(p.rstrip(".!?… ") for p in parts) + "."


def text_group(text):
    """Stable id shared by all rows whose model input text is identical."""
    key = re.sub(r"\W+", " ", text.casefold()).strip()
    return hashlib.md5(key.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- price cleaning
def clean_price(p):
    """C11: bỏ sentinel 99999999; in cảnh báo giá bất thường để kiểm tra tay."""
    if not p:
        return p
    p = dict(p)
    for k in ("current", "original"):
        if p.get(k) == 99999999:
            p[k] = None
    return p


# ---------------------------------------------------------------- pipeline
# C10: bỏ "sku_code" và "material" khỏi _KEEP_FIELDS
# Lưu ý: phash nằm trong từng dict của images[] (không phải field top-level) và "images"
# được giữ nguyên, nên images[].phash ĐƯỢC lưu vào _clean.jsonl (xem export_images).
_KEEP_FIELDS = [
    "id", "name", "url", "source", "shop", "category", "type",
    "colors", "sizes", "price", "description", "images",
    "text", "text_seg", "text_group", "crawl_date",
]


def clean_dataset(data, group_fn, root=".", check_files=False, min_side=100):
    rows = [dict(d, name=clean_text(d["name"])) for d in data]
    rows = drop(rows, lambda r: not is_vietnamese(r["name"]),
                "invalid name (not Vietnamese)")
    rows = drop(rows, lambda r: not in_scope(r["name"]), "out of scope (non-men / non-fashion)")
    for r in rows:
        # C6: clean_name không còn trả về sku_code
        r["name"] = clean_name(r["name"])
        # C11: bỏ fallback; drop nếu category None
        r["category"] = norm_category(r.get("category"))
        # C11: làm sạch giá + cảnh báo
        r["price"] = clean_price(r.get("price"))
        cur = (r["price"] or {}).get("current")
        orig = (r["price"] or {}).get("original")
        if cur and orig and orig > cur * 5:
            print(f"  [price-warn] id={r.get('id')} orig={orig} cur={cur} (orig > 5× cur)")
        if cur and cur >= 10_000_000:
            print(f"  [price-warn] id={r.get('id')} cur={cur} (≥ 10 triệu)")
    rows = drop(rows, lambda r: r["category"] is None, "unknown category")
    rows = drop(rows, lambda r: len(r["name"].split()) < 2 or not is_vietnamese(r["name"]), "name empty/short after cleanup")
    for r in rows:
        r["images"] = clean_images(r.get("images"), root, check_files, min_side)
    print("images missing on disk:", dict(_MISSING) or 0)
    rows = drop(rows, lambda r: not r["images"], "no usable image")
    clean_descriptions(rows, group_fn)
    for r in rows:
        if not r.get("colors"):
            m = _COLOR_NAME.search(r["name"])
            r["colors"] = [m.group(1).lower()] if m else []
        r["text"] = build_text(r)
        r["text_group"] = text_group(r["text"])
    print(f"category: {dict(Counter(r['category'] for r in rows))}")
    for i, r in enumerate(rows, 1):
        r["text_seg"] = segment(r["text"])
        if i % 2000 == 0:
            print(f"  text_seg {i}/{len(rows)}")
    return [{k: r.get(k) for k in _KEEP_FIELDS} for r in rows]