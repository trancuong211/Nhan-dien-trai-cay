#!/usr/bin/env python3
"""
import_fruits360.py — Chuyển Fruits-360 (Kaggle) sang cấu trúc data/ của project.

Dataset gốc: https://www.kaggle.com/datasets/moltean/fruits
Có 131 lớp, ảnh 100x100, thư mục Training/ và Test/.

Script lọc/gộp các biến thể về 5 lớp của project:
    apple, banana, mango, orange, watermelon

Cấu trúc đầu ra:
    data/train/<class>/*.jpg
    data/val/<class>/*.jpg      (tách từ Training)
    data/test/<class>/*.jpg

Ví dụ:
    python scripts/import_fruits360.py --source "C:/path/to/fruits-360"
    python scripts/import_fruits360.py --download
    python scripts/import_fruits360.py --source ... --force
"""
import argparse
import random
import re
import shutil
import sys
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TARGET_CLASSES = ["apple", "banana", "mango", "orange", "watermelon"]

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass


def find_split_dirs(root: Path):
    """Tìm thư mục Training và Test trong dataset (không phân biệt hoa/thường)."""
    training = root if root.name.lower() in ("training", "train") else None
    test = root if root.name.lower() in ("test", "testing") else None

    for path in sorted(root.rglob("*"), key=lambda p: len(p.parts)):
        if not path.is_dir():
            continue
        name = path.name.lower()
        if training is None and name in ("training", "train"):
            training = path
        elif test is None and name in ("test", "testing"):
            test = path
        if training and test:
            break
    return training, test


def match_target(folder_name: str):
    """Trả về tên lớp project nếu folder thuộc 1 trong 5 lớp, ngược lại None."""
    for target in TARGET_CLASSES:
        if re.match(rf"^{re.escape(target)}(?:[\s_\-]|$)", folder_name, re.IGNORECASE):
            return target
    return None


def collect_by_class(split_dir: Path):
    """Gom ảnh theo lớp project: {label: [(path, source_class_name), ...]}."""
    result = {c: [] for c in TARGET_CLASSES}
    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        label = match_target(class_dir.name)
        if label is None:
            continue
        for img in sorted(class_dir.iterdir()):
            if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
                result[label].append((img, class_dir.name))
    return result


def unique_name(src: Path, source_class: str) -> str:
    """Tránh trùng tên khi gộp nhiều biến thể vào cùng 1 lớp."""
    prefix = re.sub(r"[^0-9A-Za-z]+", "_", source_class).strip("_")
    return f"{prefix}__{src.name}"


def copy_images(items, dest_dir: Path):
    dest_dir.mkdir(parents=True, exist_ok=True)
    for src, source_class in items:
        shutil.copy2(src, dest_dir / unique_name(src, source_class))


def main():
    project_root = Path(__file__).parent.parent

    parser = argparse.ArgumentParser(description="Import Fruits-360 -> data/")
    parser.add_argument("--source", type=Path, help="Thư mục Fruits-360 đã giải nén")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Tự tải bằng kagglehub (moltean/fruits)",
    )
    parser.add_argument("--out-dir", type=Path, default=project_root / "data")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--force", action="store_true", help="Ghi đè out-dir nếu đã tồn tại"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Chỉ in thống kê, không copy file"
    )
    args = parser.parse_args()

    if not (0 < args.val_ratio < 1):
        print("[ERROR] --val-ratio phải trong khoảng (0, 1)")
        sys.exit(1)

    source_root = args.source
    if args.download:
        try:
            import kagglehub
        except ImportError:
            print("[ERROR] Cần cài kagglehub: pip install kagglehub")
            sys.exit(1)
        print("[INFO] Đang tải moltean/fruits từ Kaggle...")
        source_root = Path(kagglehub.dataset_download("moltean/fruits"))
        print(f"[INFO] Đã tải: {source_root}")

    if source_root is None:
        parser.error("Cần --source hoặc --download")
    if not source_root.exists():
        print(f"[ERROR] Không tìm thấy: {source_root}")
        sys.exit(1)

    training_dir, test_dir = find_split_dirs(source_root)
    if training_dir is None:
        print(f"[ERROR] Không tìm thấy thư mục Training trong {source_root}")
        sys.exit(1)
    if test_dir is None:
        print("[WARN] Không tìm thấy thư mục Test; sẽ chỉ tạo train/val")

    print(f"[INFO] Training: {training_dir}")
    print(f"[INFO] Test:     {test_dir}")

    train_items = collect_by_class(training_dir)
    test_items = (
        collect_by_class(test_dir)
        if test_dir
        else {c: [] for c in TARGET_CLASSES}
    )

    missing = [c for c in TARGET_CLASSES if not train_items[c]]
    if missing:
        print(f"[ERROR] Không tìm thấy ảnh cho lớp: {missing}")
        sys.exit(1)

    out_dir = args.out_dir
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force and not args.dry_run:
        print(f"[ERROR] {out_dir} đã tồn tại và không rỗng. Dùng --force để ghi đè.")
        sys.exit(1)

    rng = random.Random(args.seed)

    # Tách train/val stratified theo lớp (val lấy từ Training, không đụng Test)
    train_split = {c: [] for c in TARGET_CLASSES}
    val_split = {c: [] for c in TARGET_CLASSES}
    for label in TARGET_CLASSES:
        items = list(train_items[label])
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * args.val_ratio))) if len(items) > 1 else 0
        val_split[label] = items[:n_val]
        train_split[label] = items[n_val:]

    print("\n[INFO] Thống kê sau khi lọc/gộp:")
    for label in TARGET_CLASSES:
        print(
            f"  {label:<11} train={len(train_split[label]):>5}  "
            f"val={len(val_split[label]):>4}  test={len(test_items[label]):>5}"
        )

    if args.dry_run:
        print("\n[INFO] Dry-run: không copy file.")
        return

    if out_dir.exists() and args.force:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for label in TARGET_CLASSES:
        copy_images(train_split[label], out_dir / "train" / label)
        copy_images(val_split[label], out_dir / "val" / label)
        if test_dir:
            copy_images(test_items[label], out_dir / "test" / label)

    print(f"\n[INFO] Hoàn tất! Đã ghi vào {out_dir}")
    print("[INFO] Chạy lại training, ví dụ: python scripts/fast_retrain.py")


if __name__ == "__main__":
    main()
