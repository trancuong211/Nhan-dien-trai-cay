"""
predict.py — Dự đoán trái cây từ ảnh đầu vào.
Có thể chạy từ command line hoặc import như module.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_preprocessing import get_eval_transforms
from src.model import create_model
from src.utils import load_model_name, load_preprocess_meta

_CLASSIFIER_WEIGHT_KEY = "classifier.1.1.weight"


def _check_class_count(state_dict: dict, num_classes: int, source) -> None:
    """Kiểm tra số lớp của checkpoint khớp class_names trước khi load.

    Tránh lỗi ``size mismatch`` khó hiểu khi ``class_names.json`` không khớp
    với model đã train (ví dụ model 5 lớp nhưng file khai 36 lớp).
    """
    weight = state_dict.get(_CLASSIFIER_WEIGHT_KEY)
    if weight is None:
        return
    checkpoint_classes = int(weight.shape[0])
    if checkpoint_classes != num_classes:
        raise ValueError(
            f"Checkpoint '{source}' được train cho {checkpoint_classes} lớp "
            f"nhưng class_names.json đang khai {num_classes} lớp. "
            "Hãy dùng đúng class_names.json tương ứng hoặc train lại model."
        )


class FruitPredictor:
    """Lớp dự đoán trái cây từ ảnh."""

    def __init__(self, model_dir: str = "models"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_dir = Path(model_dir)

        # Load class names
        with open(model_dir / "class_names.json", "r", encoding="utf-8") as f:
            self.class_names = json.load(f)

        # Load metadata tiền xử lý (image size)
        self.image_size = load_preprocess_meta(model_dir)["image_size"]
        self.model_name = load_model_name(model_dir)

        # Load model
        self.model = create_model(
            num_classes=len(self.class_names),
            pretrained=False,
            freeze_base=False,
            model_name=self.model_name,
        )
        state_dict = torch.load(
            model_dir / "best_model.pt",
            map_location=self.device,
            weights_only=True,
        )
        _check_class_count(state_dict, len(self.class_names), model_dir / "best_model.pt")
        self.model.load_state_dict(state_dict)
        self.model = self.model.to(self.device)
        self.model.eval()

        # Transform
        self.transform = get_eval_transforms(self.image_size)

        print(
            f"[INFO] Đã tải model ({len(self.class_names)} lớp, "
            f"{self.image_size}px) trên {self.device}"
        )

    def _predict_tensor(self, tensor, top_k: int):
        with torch.no_grad():
            outputs = self.model(tensor)
            probs = torch.softmax(outputs, dim=1)
            top_probs, top_indices = probs.topk(min(top_k, len(self.class_names)))

        return [
            (self.class_names[idx.item()], prob.item())
            for prob, idx in zip(top_probs[0], top_indices[0])
        ]

    def predict(self, image_path: str, top_k: int = 5):
        """
        Dự đoán loại trái cây từ ảnh.

        Args:
            image_path: Đường dẫn ảnh
            top_k: Số lượng dự đoán hàng đầu

        Returns:
            list of (label, confidence) tuples
        """
        img = Image.open(image_path).convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        return self._predict_tensor(tensor, top_k)

    def predict_from_pil(self, pil_image: Image.Image, top_k: int = 5):
        """Dự đoán từ PIL Image object."""
        img = pil_image.convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        return self._predict_tensor(tensor, top_k)


class EnsemblePredictor:
    """Dự đoán bằng ensemble trung bình xác suất của các model K-fold."""

    def __init__(self, model_dir: str = "models", folds_subdir: str = "folds"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_dir = Path(model_dir)

        with open(model_dir / "class_names.json", "r", encoding="utf-8") as f:
            self.class_names = json.load(f)

        self.image_size = load_preprocess_meta(model_dir)["image_size"]
        self.transform = get_eval_transforms(self.image_size)
        model_name = load_model_name(model_dir)

        folds_dir = model_dir / folds_subdir
        fold_paths = sorted(
            folds_dir.glob("fold_*.pt"),
            key=lambda p: int(p.stem.split("_")[-1]),
        )
        if not fold_paths:
            raise FileNotFoundError(
                f"Không tìm thấy model fold nào trong {folds_dir}. "
                "Hãy chạy: python -m src.cross_validation"
            )

        self.models = []
        for path in fold_paths:
            model = create_model(
                num_classes=len(self.class_names),
                pretrained=False,
                freeze_base=False,
                model_name=model_name,
            )
            state_dict = torch.load(path, map_location=self.device, weights_only=True)
            _check_class_count(state_dict, len(self.class_names), path)
            model.load_state_dict(state_dict)
            self.models.append(model.to(self.device).eval())

        print(
            f"[INFO] Đã tải ensemble {len(self.models)} model "
            f"({len(self.class_names)} lớp, {self.image_size}px) trên {self.device}"
        )

    def _predict_tensor(self, tensor, top_k: int):
        with torch.no_grad():
            probs = torch.zeros(tensor.size(0), len(self.class_names), device=self.device)
            for model in self.models:
                probs += torch.softmax(model(tensor), dim=1)
            probs /= len(self.models)
            top_probs, top_indices = probs.topk(min(top_k, len(self.class_names)))

        return [
            (self.class_names[idx.item()], prob.item())
            for prob, idx in zip(top_probs[0], top_indices[0])
        ]

    def predict(self, image_path: str, top_k: int = 5):
        img = Image.open(image_path).convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        return self._predict_tensor(tensor, top_k)

    def predict_from_pil(self, pil_image: Image.Image, top_k: int = 5):
        img = pil_image.convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        return self._predict_tensor(tensor, top_k)


_PREDICTOR_CACHE = {}


def get_predictor(model_dir: str = "models") -> FruitPredictor:
    """Trả về predictor đã cache theo model_dir (tránh reload model mỗi lần)."""
    key = str(Path(model_dir).resolve())
    predictor = _PREDICTOR_CACHE.get(key)
    if predictor is None:
        predictor = FruitPredictor(model_dir)
        _PREDICTOR_CACHE[key] = predictor
    return predictor


def predict_fruit(image_path: str, model_dir: str = "models"):
    """Hàm tiện ích để dự đoán nhanh (tái sử dụng model đã tải)."""
    predictor = get_predictor(model_dir)
    results = predictor.predict(image_path)
    return results[0]  # (label, confidence)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Dự đoán loại trái cây từ ảnh")
    parser.add_argument("image", help="Đường dẫn ảnh")
    parser.add_argument(
        "model_dir",
        nargs="?",
        default=str(Path(__file__).parent.parent / "models"),
        help="Thư mục chứa model (mặc định: models/)",
    )
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help="Dùng ensemble các model K-fold trong <model_dir>/folds",
    )
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    predictor = (
        EnsemblePredictor(args.model_dir)
        if args.ensemble
        else FruitPredictor(args.model_dir)
    )
    results = predictor.predict(args.image, top_k=args.top_k)

    print(f"\nKết quả dự đoán cho: {args.image}")
    print("-" * 40)
    for rank, (label, conf) in enumerate(results, 1):
        bar = "█" * int(conf * 30)
        print(f"  {rank}. {label:20s} {conf*100:6.2f}% {bar}")
