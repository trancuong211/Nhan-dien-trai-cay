"""
model.py — Xây dựng mô hình nhận diện trái cây.
Sử dụng Transfer Learning với MobileNetV3-Large (pretrained trên ImageNet).
"""
import torch
import torch.nn as nn
from torchvision import models


def create_model(
    num_classes: int,
    pretrained: bool = True,
    freeze_base: bool = True,
    dropout: float = 0.4,
):
    """
    Tạo model MobileNetV3-Large cho bài toán phân loại trái cây.

    Args:
        num_classes: Số lớp trái cây cần phân loại
        pretrained: Sử dụng weights pretrained trên ImageNet
        freeze_base: Đóng băng base model ban đầu
        dropout: Tỉ lệ dropout trước lớp classifier

    Returns:
        model: PyTorch model
    """
    # Tải MobileNetV3-Large pretrained
    weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_large(weights=weights)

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
    print(f"[INFO] Model: MobileNetV3-Large")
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
    # MobileNetV3 features là Sequential chứa các block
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
