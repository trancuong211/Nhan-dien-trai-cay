#!/usr/bin/env python3
"""
Fast retrain — wrapper mỏng quanh ``src.train.train``.

Trước đây script này copy lại toàn bộ vòng lặp train/evaluate nên dễ lệch
hành vi với pipeline chính. Giờ nó chỉ gọi ``train`` với ít epoch và mặc định
tắt TTA để chạy nhanh trên CPU.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import train_kwargs_from_config
from src.train import train


def main():
    project_root = Path(__file__).parent.parent

    parser = argparse.ArgumentParser(description="Fast retrain EfficientNet-B0")
    parser.add_argument("--data-dir", default=str(project_root / "data"))
    parser.add_argument("--model-dir", default=str(project_root / "models"))
    parser.add_argument("--config", type=Path, help="File YAML cấu hình training")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--epochs-phase1", type=int, default=None)
    parser.add_argument("--epochs-phase2", type=int, default=None)
    parser.add_argument("--tta", action="store_true", help="Bật TTA khi đánh giá cuối")
    args = parser.parse_args()

    kwargs = {
        "epochs_phase1": 15,
        "epochs_phase2": 20,
        "use_tta": False,
    }

    if args.config:
        kwargs.update(train_kwargs_from_config(args.config))
        print(f"[INFO] Đã nạp cấu hình từ {args.config}")

    kwargs["data_dir"] = args.data_dir
    kwargs["model_dir"] = args.model_dir

    if args.num_workers is not None:
        kwargs["num_workers"] = args.num_workers
    elif "num_workers" not in kwargs:
        kwargs["num_workers"] = min(4, os.cpu_count() or 1)

    if args.epochs_phase1 is not None:
        kwargs["epochs_phase1"] = args.epochs_phase1
    if args.epochs_phase2 is not None:
        kwargs["epochs_phase2"] = args.epochs_phase2
    # fast_retrain luôn tắt TTA trừ khi người dùng bật rõ ràng bằng --tta,
    # kể cả khi config YAML có evaluation.tta: true.
    kwargs["use_tta"] = bool(args.tta)

    train(**kwargs)


if __name__ == "__main__":
    main()
