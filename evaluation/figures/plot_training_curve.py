"""
plot_training_curve.py — Đường loss và Recall@10 theo epoch của dual-encoder (Hình 4.1).

Đầu vào: loss_log.csv do src/training/train.py ghi (mặc định results/loss_log.csv). Cần cột epoch, train_loss,
    val_loss, t2i_gR10; nếu có các cột short_*_gR10 thì epoch "được chọn" tính theo đúng tiêu chí --select mix của train.py
    (trung bình T→I R@10 nhóm của text đầy đủ và text ngắn), nếu không thì theo t2i_gR10.
Đầu ra: results/report/figures/fig_training_curve.png (hoặc --output).

Chạy từ thư mục gốc:
    python evaluation/figures/plot_training_curve.py --log results/train_loss_log.csv
    python evaluation/figures/plot_training_curve.py --log ... --best-epoch 12   # ép epoch khác với tiêu chí chọn
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG = ROOT / "results" / "loss_log.csv"
DEFAULT_OUTPUT = ROOT / "results" / "report" / "figures" / "fig_training_curve.png"


def selection_score(row: dict[str, float]) -> float:
    """Điểm chọn checkpoint: khớp train.py --select mix; thiếu cột text ngắn thì chỉ dùng T→I text đầy đủ."""
    if "short10" in row:
        return (row["recall10"] + row["short10"]) / 2
    return row["recall10"]


def read_history(path: Path) -> list[dict[str, float]]:
    required = {"epoch", "train_loss", "val_loss", "t2i_gR10"}
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Thiếu cột {', '.join(sorted(missing))} trong {path}. "
                "Cần log loss_log.csv do src/training/train.py tạo."
            )
        short_cols = [c for c in (reader.fieldnames or []) if c.startswith("short_") and c.endswith("_gR10")]
        rows = []
        for row in reader:
            if not row.get("epoch", "").strip():
                continue
            item = {
                "epoch": int(row["epoch"]),
                "train_loss": float(row["train_loss"]),
                "val_loss": float(row["val_loss"]),
                "recall10": float(row["t2i_gR10"]),
            }
            if short_cols:
                item["short10"] = sum(float(row[c]) for c in short_cols) / len(short_cols)
            rows.append(item)
    if not rows:
        raise ValueError(f"Không có dữ liệu epoch trong {path}.")
    return sorted(rows, key=lambda row: row["epoch"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Vẽ Hình 4.1 từ loss_log.csv")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG, help="Đường dẫn loss_log.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Ảnh đầu ra PNG")
    parser.add_argument(
        "--best-epoch", type=int, default=None,
        help="Epoch được chọn theo tiêu chí của báo cáo; mặc định là epoch có điểm chọn cao nhất (xem selection_score).",
    )
    parser.add_argument("--with-caption", action="store_true",
                        help="Chèn caption vào ảnh (mặc định tắt vì Word/LaTeX tự đánh số)")
    args = parser.parse_args()

    history = read_history(args.log)
    best = (
        next((row for row in history if row["epoch"] == args.best_epoch), None)
        if args.best_epoch is not None
        else max(history, key=selection_score)
    )
    if best is None:
        raise ValueError(f"Epoch được chọn ({args.best_epoch}) không có trong nhật ký.")

    epochs = [row["epoch"] for row in history]
    losses_train = [row["train_loss"] for row in history]
    losses_val = [row["val_loss"] for row in history]
    recall = [row["recall10"] for row in history]

    fig, ax_loss = plt.subplots(figsize=(10, 5.8), constrained_layout=True)
    ax_recall = ax_loss.twinx()
    train_line, = ax_loss.plot(epochs, losses_train, marker="o", ms=4,
                               color="#2563eb", label="Loss huấn luyện")
    val_line, = ax_loss.plot(epochs, losses_val, marker="s", ms=4,
                             color="#ea580c", label="Loss kiểm định")
    recall_line, = ax_recall.plot(epochs, recall, marker="^", ms=4,
                                  color="#15803d", label="Recall@10 kiểm định")
    ax_loss.axvline(best["epoch"], color="#7c3aed", linestyle="--", linewidth=1.5,
                    label=f'Epoch được chọn: {best["epoch"]}')
    ax_recall.scatter([best["epoch"]], [best["recall10"]], s=90,
                      color="#7c3aed", edgecolor="white", linewidth=0.8, zorder=5)

    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Hàm mất mát (Loss)")
    ax_recall.set_ylabel("Recall@10 kiểm định")
    ax_recall.set_ylim(0, 1)
    ax_loss.set_xticks(epochs)
    ax_loss.set_xlim(min(epochs) - 0.5, max(epochs) + 0.5)
    ax_loss.grid(axis="both", linestyle=":", alpha=0.45)
    ax_loss.set_title("Hàm mất mát và Recall@10 trên tập kiểm định theo epoch")
    ax_loss.legend(
        [train_line, val_line, recall_line],
        [train_line.get_label(), val_line.get_label(), recall_line.get_label()],
        loc="upper right", frameon=True,
    )
    ax_loss.annotate(
        f'Epoch {best["epoch"]}\nR@10={best["recall10"]:.3f}',
        xy=(best["epoch"], best["recall10"]), xycoords=ax_recall.transData,
        xytext=(9, 12), textcoords="offset points", fontsize=9,
        color="#6d28d9",
    )
    if args.with_caption:
        fig.text(0.5, -0.025,
                 "Hình 4.1 Hàm mất mát và Recall@10 trên tập kiểm định của bộ mã hóa kép theo epoch "
                 "(Nguồn: nhóm thực hiện)",
                 ha="center", va="top", fontsize=9)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {args.output}")
    print(f'Chosen epoch: {best["epoch"]} (val t2i_gR10={best["recall10"]:.4f})')
    print(f"Log gồm {len(history)} epoch ({min(epochs)}-{max(epochs)}); early stopping có thể dừng trước NUM_EPOCHS.")


if __name__ == "__main__":
    main()