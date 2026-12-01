"""
model.py — Xây dựng mô hình nhận diện trái cây.
Sử dụng Transfer Learning với EfficientNet (pretrained trên ImageNet).
"""
import torch
import torch.nn as nn
from torchvision import models

# Ánh xạ tên model -> (hàm khởi tạo, enum weights tương ứng)
_MODEL_REGISTRY = {
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights),
    "efficientnet_b1": (models.efficientnet_b1, models.EfficientNet_B1_Weights),
    "efficientnet_b2": (models.efficientnet_b2, models.EfficientNet_B2_Weights),
    "efficientnet_b3": (models.efficientnet_b3, models.EfficientNet_B3_Weights),
    "efficientnet_b4": (models.efficientnet_b4, models.EfficientNet_B4_Weights),
    "efficientnet_b5": (models.efficientnet_b5, models.EfficientNet_B5_Weights),
    "efficientnet_b6": (models.efficientnet_b6, models.EfficientNet_B6_Weights),
    "efficientnet_b7": (models.efficientnet_b7, models.EfficientNet_B7_Weights),
}

DEFAULT_MODEL_NAME = "efficientnet_b0"


def create_model(
    num_classes: int,
    pretrained: bool = True,
    freeze_base: bool = True,
    dropout: float = 0.4,
    model_name: str = DEFAULT_MODEL_NAME,
):
    """
    Tạo model EfficientNet cho bài toán phân loại trái cây.

    Args:
        num_classes: Số lớp trái cây cần phân loại
        pretrained: Sử dụng weights pretrained trên ImageNet
        freeze_base: Đóng băng base model ban đầu
        dropout: Tỉ lệ dropout trước lớp classifier
        model_name: Tên backbone (mặc định ``efficientnet_b0``)

    Returns:
        model: PyTorch model
    """
    if model_name not in _MODEL_REGISTRY:
        supported = ", ".join(sorted(_MODEL_REGISTRY))
        raise ValueError(
            f"Model '{model_name}' không được hỗ trợ. Chọn một trong: {supported}"
        )

    builder, weights_enum = _MODEL_REGISTRY[model_name]

    # Tải backbone pretrained (mặc định EfficientNet-B0)
    weights = weights_enum.DEFAULT if pretrained else None
    model = builder(weights=weights)

    # Đóng băng base model (feature extractor)
    if freeze_base:
        for param in model.features.parameters():
            param.requires_grad = False
        print("[INFO] Frozen feature extractor (base model)")

    # Thay thế lớp classifier cuối cùng
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes),
    )

    # Đếm số params
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Model: {model_name}")
    print(f"  Total params: {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")
    print(f"  Output classes: {num_classes}")

    return model


def unfreeze_base(model, num_layers_to_unfreeze: int = 8):
    """
    Mở khóa một số layer cuối của base model để fine-tune.

    Args:
        model: Model đã tạo bởi create_model()
        num_layers_to_unfreeze: Số block cuối cùng cần mở khóa
    """
    # features là Sequential chứa các block
    features = list(model.features.children())
    total_blocks = len(features)

    # Mở khóa các block cuối
    for i, block in enumerate(features):
        if i >= total_blocks - num_layers_to_unfreeze:
            for param in block.parameters():
                param.requires_grad = True

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Unfroze {num_layers_to_unfreeze} last blocks for fine-tune")
    print(f"  Trainable params: {trainable_params:,}")

    return model
