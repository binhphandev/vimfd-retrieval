"""Local brands (aristino, johnhenry, henstore, icondenim).
Boilerplate is learned per shop because each shop has its own template text."""
import common as C


def with_root(d):
    """Raw local_path is already 'images/<shop>/...' (relative to --root data/raw), same as tiki/lazada: keep as is."""
    imgs = [dict(i, local_path=i["local_path"].replace("\\", "/")) if i.get("local_path") else i
            for i in d.get("images") or []]
    return dict(d, source="local", images=imgs)


def main():
    a = C.parse_args("data/raw/local_brand_products.jsonl")
    data = [with_root(d) for d in C.load_jsonl(a.src)]
    rows = C.clean_dataset(data, lambda r: r["shop"], a.root, a.check_files, a.min_side)
    C.save_dataset(rows, a, "local")


if __name__ == "__main__":
    main()