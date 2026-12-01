"""
utils.py — Tiện ích dùng chung (seed, đọc metadata tiền xử lý).
"""
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int = 42):
    """Cố định seed để kết quả huấn luyện có thể tái lập."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def seed_worker(worker_id: int):
    """Seed mỗi DataLoader worker để tăng tính tái lập khi num_workers > 0."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def save_run_config(model_dir: str, config: dict):
    """Lưu hyperparameters + phiên bản môi trường để tái lập lần huấn luyện."""
    import platform
    import time

    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "config": config,
    }
    path = Path(model_dir) / "run_config.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def save_preprocess_meta(model_dir: str, image_size: int, mean, std):
    """Lưu thông tin tiền xử lý để lúc inference dùng đúng kích thước."""
    meta = {
        "image_size": int(image_size),
        "mean": list(mean),
        "std": list(std),
    }
    path = Path(model_dir) / "preprocess.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return path


def load_preprocess_meta(model_dir: str, default_image_size: int = 224) -> dict:
    """Đọc metadata tiền xử lý; fallback về mặc định nếu chưa có."""
    path = Path(model_dir) / "preprocess.json"
    if not path.exists():
        return {"image_size": default_image_size, "mean": None, "std": None}
    with open(path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta.setdefault("image_size", default_image_size)
    meta.setdefault("mean", None)
    meta.setdefault("std", None)
    return meta


def load_model_name(model_dir: str, default: str = "efficientnet_b0") -> str:
    """Đọc tên backbone từ run_config.json; fallback về mặc định nếu chưa có."""
    path = Path(model_dir) / "run_config.json"
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("config", {}).get("model_name") or default
    except (json.JSONDecodeError, OSError):
        return default
