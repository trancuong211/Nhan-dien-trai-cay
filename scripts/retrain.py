#!/usr/bin/env python3
"""
Full retrain cho bài toán nhận diện trái cây.

Mặc định dùng cấu hình trong src.train (2 giai đoạn, AMP, balanced sampler, TTA).
Có thể truyền file YAML để ghi đè hyperparameters:
    python scripts/retrain.py --config configs/train_config.yaml
"""
import argparse
import sys
from pathlib import Path

# Thêm thư mục gốc project vào path để import được package `src`
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import train_kwargs_from_config
from src.train import train


def main():
    project_root = Path(__file__).parent.parent

    parser = argparse.ArgumentParser(description="Retrain fruit recognition model")
    parser.add_argument("--config", type=Path, help="File YAML cấu hình training")
    parser.add_argument("--data-dir", default=str(project_root / "data"))
    parser.add_argument("--model-dir", default=str(project_root / "models"))
    args = parser.parse_args()

    kwargs = {
        "data_dir": args.data_dir,
        "model_dir": args.model_dir,
    }

    if args.config:
        kwargs.update(train_kwargs_from_config(args.config))
        print(f"[INFO] Đã nạp cấu hình từ {args.config}")

    train(**kwargs)


if __name__ == "__main__":
    main()
