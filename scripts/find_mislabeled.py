#!/usr/bin/env python3
"""
find_mislabeled.py — Tìm các ảnh có khả năng bị gán nhãn sai.

Dùng model đã train để dự đoán lại toàn bộ ảnh trong các split, liệt kê những
ảnh mà nhãn dự đoán khác tên thư mục. Ảnh sai với confidence cao thường là
nhãn sai (hoặc ảnh quá khó), nên xếp lên đầu để review thủ công.

Ví dụ:
    python scripts/find_mislabeled.py --splits train val
    python scripts/find_mislabeled.py --threshold 0.6 --copy-to review
    python scripts/find_mislabeled.py --ensemble
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.predict import EnsemblePredictor, FruitPredictor

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iter_images(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            yield path


def main():
    project_root = Path(__file__).parent.parent

    parser = argparse.ArgumentParser(description="Tìm ảnh nghi gán nhãn sai")
    parser.add_argument("--data-dir", default=str(project_root / "data"))
    parser.add_argument(
        "--model-dir", default=str(project_root / "models")
    )
    parser.add_argument(
        "--splits", nargs="+", default=["train", "val"], help="Các split cần rà soát"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Confidence tối thiểu để coi là nghi nhãn sai khi copy (mặc định 0.5)",
    )
    parser.add_argument("--top", type=int, default=50, help="Số ảnh hiển thị")
    parser.add_argument(
        "--copy-to",
        default=None,
        help="Thư mục đích để copy các ảnh nghi nhãn sai (mặc định: không copy)",
    )
    parser.add_argument(
        "--report",
        default=str(project_root / "models" / "mislabeled_report.txt"),
        help="File báo cáo đầu ra",
    )
    parser.add_argument("--ensemble", action="store_true", help="Dùng ensemble K-fold")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    model_dir = Path(args.model_dir)

    try:
        predictor = (
            EnsemblePredictor(str(model_dir))
            if args.ensemble
            else FruitPredictor(str(model_dir))
        )
    except (FileNotFoundError, ValueError) as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
    known_classes = set(predictor.class_names)

    flagged = []
    total = 0

    for split in args.splits:
        split_dir = data_dir / split
        if not split_dir.exists():
            print(f"[WARN] Không tìm thấy split: {split_dir}")
            continue

        for path in iter_images(split_dir):
            true_label = path.parent.name
            if true_label not in known_classes:
                continue
            total += 1
            results = predictor.predict(str(path), top_k=1)
            pred_label, confidence = results[0]
            if pred_label != true_label:
                flagged.append(
                    {
                        "split": split,
                        "path": path,
                        "true": true_label,
                        "pred": pred_label,
                        "confidence": confidence,
                    }
                )

    # Confidence cao + sai nhãn => càng đáng ngờ
    flagged.sort(key=lambda r: r["confidence"], reverse=True)

    lines = [
        f"Đã rà soát {total} ảnh trong splits: {', '.join(args.splits)}",
        f"Số ảnh dự đoán khác nhãn thư mục: {len(flagged)}",
        "Confidence cao mà sai nhãn => khả năng nhãn sai cao.",
        "",
        f"{'conf':>7}  {'split':<6} {'true':<14} {'pred':<14} path",
    ]
    for item in flagged:
        lines.append(
            f"{item['confidence'] * 100:6.1f}%  "
            f"{item['split']:<6} {item['true']:<14} {item['pred']:<14} "
            f"{item['path']}"
        )

    report = "\n".join(lines)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")

    print("\n".join(lines[: 4 + args.top]))
    print(f"\n[INFO] Báo cáo đầy đủ: {report_path}")

    if args.copy_to:
        copy_root = Path(args.copy_to)
        copied = 0
        for item in flagged:
            if item["confidence"] < args.threshold:
                continue
            dest_dir = copy_root / item["true"]
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_name = (
                f"{item['path'].stem}__pred-{item['pred']}"
                f"{item['path'].suffix}"
            )
            shutil.copy2(item["path"], dest_dir / dest_name)
            copied += 1
        print(f"[INFO] Đã copy {copied} ảnh nghi nhãn sai vào {copy_root}")


if __name__ == "__main__":
    main()
