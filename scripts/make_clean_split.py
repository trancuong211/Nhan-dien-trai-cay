#!/usr/bin/env python3
"""
make_clean_split.py — Tạo lại train/val/test KHÔNG bị rò rỉ dữ liệu (leakage).

Vấn đề: trong dữ liệu hiện tại, nhiều ảnh val/test là bản sao y hệt (cùng MD5)
của ảnh train -> accuracy bị thổi phồng.

Script này:
  1. Quét toàn bộ ảnh trong các split nguồn.
  2. Gộp các ảnh trùng nội dung (cùng MD5, hoặc gần trùng nếu bật --near-dup).
  3. Chia stratified theo NHÓM ảnh duy nhất, đảm bảo một nhóm chỉ nằm ở 1 split.
  4. Copy sang thư mục mới (mặc định data_clean/), không sửa dữ liệu gốc.
  5. Kiểm tra lại và ghi báo cáo.

Chạy:
    python scripts/make_clean_split.py
    python scripts/make_clean_split.py --out-dir data_clean --seed 42
"""
import argparse
import hashlib
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def dhash(path: Path, size: int = 8):
    """Difference hash đơn giản để phát hiện ảnh gần trùng."""
    img = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.int16)
    return (arr[:, 1:] > arr[:, :-1]).flatten()


def collect_images(data_dir: Path, splits):
    records = []
    for split in splits:
        split_dir = data_dir / split
        if not split_dir.exists():
            continue
        for path in sorted(split_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                records.append({"path": path, "split": split, "label": path.parent.name})
    return records


def group_duplicates(records, near_dup_threshold=None):
    """Trả về list các nhóm (list index) ứng với ảnh trùng/gần trùng."""
    n = len(records)
    uf = UnionFind(n)

    # 1) Trùng chính xác theo MD5
    by_hash = defaultdict(list)
    for i, r in enumerate(records):
        r["md5"] = md5_of(r["path"])
        by_hash[r["md5"]].append(i)
    for idxs in by_hash.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # 2) Gần trùng (tùy chọn) — chỉ gộp trong cùng lớp để tránh gộp nhầm nhãn
    if near_dup_threshold is not None and near_dup_threshold > 0:
        by_label = defaultdict(list)
        for i, r in enumerate(records):
            r["dhash"] = dhash(r["path"])
            by_label[r["label"]].append(i)
        for idxs in by_label.values():
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    i, j = idxs[a], idxs[b]
                    dist = int(np.count_nonzero(records[i]["dhash"] != records[j]["dhash"]))
                    if dist <= near_dup_threshold:
                        uf.union(i, j)

    groups = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    return list(groups.values())


def main():
    project_root = Path(__file__).parent.parent

    parser = argparse.ArgumentParser(description="Tạo split sạch chống leakage")
    parser.add_argument("--data-dir", default=str(project_root / "data"))
    parser.add_argument("--out-dir", default=str(project_root / "data_clean"))
    parser.add_argument(
        "--splits", nargs="+", default=["train", "val", "test"],
        help="Các split nguồn cần gộp lại",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--near-dup-threshold", type=int, default=None,
        help="Nếu đặt (vd 2-4), gộp thêm ảnh gần trùng trong cùng lớp",
    )
    parser.add_argument("--force", action="store_true", help="Ghi đè out-dir nếu tồn tại")
    args = parser.parse_args()

    total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        print(f"[ERROR] Tổng tỉ lệ phải = 1.0 (hiện {total_ratio})")
        sys.exit(1)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.force:
            print(f"[ERROR] {out_dir} đã tồn tại. Dùng --force để ghi đè.")
            sys.exit(1)
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = collect_images(data_dir, args.splits)
    if not records:
        print(f"[ERROR] Không tìm thấy ảnh trong {data_dir}")
        sys.exit(1)

    print(f"[INFO] Tìm thấy {len(records)} file ảnh trong {args.splits}")
    groups = group_duplicates(records, args.near_dup_threshold)
    print(f"[INFO] Số nhóm ảnh duy nhất: {len(groups)}")

    # Đại diện mỗi nhóm + nhãn (cảnh báo nếu cùng nội dung nhưng khác nhãn)
    items = []
    conflicts = 0
    for group in groups:
        labels = Counter(records[i]["label"] for i in group)
        if len(labels) > 1:
            conflicts += 1
        label = labels.most_common(1)[0][0]
        # Ưu tiên ảnh gốc từ train làm đại diện
        rep = sorted(
            group,
            key=lambda i: (records[i]["split"] != "train", str(records[i]["path"])),
        )[0]
        items.append({"label": label, "path": records[rep]["path"], "md5": records[rep]["md5"]})

    if conflicts:
        print(f"[WARN] {conflicts} nhóm có ảnh cùng nội dung nhưng KHÁC nhãn (đã chọn nhãn đa số)")

    labels = [it["label"] for it in items]
    indices = list(range(len(items)))

    train_idx, rest_idx = train_test_split(
        indices,
        test_size=(1 - args.train_ratio),
        stratify=labels,
        random_state=args.seed,
    )
    rest_labels = [labels[i] for i in rest_idx]
    val_share = args.val_ratio / (args.val_ratio + args.test_ratio)
    val_idx, test_idx = train_test_split(
        rest_idx,
        test_size=(1 - val_share),
        stratify=rest_labels,
        random_state=args.seed,
    )

    split_map = {"train": train_idx, "val": val_idx, "test": test_idx}
    for split, idxs in split_map.items():
        for i in idxs:
            item = items[i]
            dest_dir = out_dir / split / item["label"]
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_name = f"{item['path'].stem}_{item['md5'][:8]}{item['path'].suffix.lower()}"
            shutil.copy2(item["path"], dest_dir / dest_name)

    # ==================== Kiểm tra lại ====================
    print("\n[INFO] Kiểm tra leakage sau khi chia:")
    hashes_by_split = {}
    file_count = {}
    for split in ["train", "val", "test"]:
        hashes = set()
        count = 0
        for p in (out_dir / split).rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                hashes.add(md5_of(p))
                count += 1
        hashes_by_split[split] = hashes
        file_count[split] = count

    overlap_tv = hashes_by_split["train"] & hashes_by_split["val"]
    overlap_tt = hashes_by_split["train"] & hashes_by_split["test"]
    overlap_vt = hashes_by_split["val"] & hashes_by_split["test"]
    print(f"  train/val trùng: {len(overlap_tv)}")
    print(f"  train/test trùng: {len(overlap_tt)}")
    print(f"  val/test trùng: {len(overlap_vt)}")

    print("\n[INFO] Số ảnh mỗi split:")
    for split in ["train", "val", "test"]:
        per_class = Counter(
            p.parent.name for p in (out_dir / split).rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        print(f"  {split:<5} {file_count[split]:>4}  {dict(sorted(per_class.items()))}")

    report = [
        f"Nguồn: {data_dir} (splits: {', '.join(args.splits)})",
        f"Tổng file ảnh nguồn: {len(records)}",
        f"Nhóm ảnh duy nhất (sau dedupe): {len(groups)}",
        f"Near-dup threshold: {args.near_dup_threshold}",
        f"Nhóm xung đột nhãn: {conflicts}",
        f"Tỉ lệ train/val/test: {args.train_ratio}/{args.val_ratio}/{args.test_ratio}",
        f"Seed: {args.seed}",
        "",
        "Số ảnh mỗi split:",
    ]
    for split in ["train", "val", "test"]:
        per_class = Counter(
            p.parent.name for p in (out_dir / split).rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        report.append(f"  {split}: {file_count[split]} {dict(sorted(per_class.items()))}")
    report += [
        "",
        "Leakage sau khi chia (phải = 0):",
        f"  train/val: {len(overlap_tv)}",
        f"  train/test: {len(overlap_tt)}",
        f"  val/test: {len(overlap_vt)}",
    ]
    report_path = out_dir / "clean_split_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print(f"\n[INFO] Báo cáo: {report_path}")

    if overlap_tv or overlap_tt or overlap_vt:
        print("[ERROR] Vẫn còn leakage!")
        sys.exit(1)
    print("[INFO] Hoàn tất: split sạch, không còn ảnh trùng giữa các split.")


if __name__ == "__main__":
    main()
