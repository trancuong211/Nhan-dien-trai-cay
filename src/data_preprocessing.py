"""
data_preprocessing.py — Pipeline tiền xử lý và augmentation dữ liệu.
Sử dụng torchvision transforms cho chuẩn hóa và tăng cường dữ liệu.
"""
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.utils import seed_worker


# Chuẩn ImageNet (dùng cho MobileNetV3-Large pretrained)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224
BATCH_SIZE = 32


def get_train_transforms(image_size: int = IMG_SIZE):
    """Transform cho tập train với data augmentation (đã giảm nhẹ cho dataset nhỏ)."""
    resize_size = int(image_size * 1.14)
    return transforms.Compose([
        transforms.Resize((resize_size, resize_size)),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        # RandomAffine đã bao gồm xoay/scale/shear nên gộp RandomRotation vào đây
        # để tránh biến đổi hình học trùng lặp và tốn CPU.
        transforms.RandomAffine(
            degrees=15,
            translate=(0.1, 0.1),
            scale=(0.85, 1.15),
            shear=10,
        ),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1,
        ),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
    ])


def get_eval_transforms(image_size: int = IMG_SIZE):
    """Transform cho tập val/test (không augmentation, giữ tỉ lệ ảnh)."""
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def loader_kwargs(num_workers: int, pin_memory: bool) -> dict:
    """Tham số DataLoader tối ưu: bật persistent worker/prefetch khi có worker."""
    kwargs = {"num_workers": num_workers, "pin_memory": pin_memory}
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
        kwargs["worker_init_fn"] = seed_worker
    return kwargs


def create_dataloaders(
    data_dir: str,
    batch_size: int = BATCH_SIZE,
    num_workers: int = 0,
    image_size: int = IMG_SIZE,
):
    """
    Tạo DataLoaders cho train, val, test từ cấu trúc thư mục.

    data_dir/
        train/class1/*.jpg, train/class2/*.jpg, ...
        val/class1/*.jpg, ...
        test/class1/*.jpg, ...

    Returns:
        dict với keys 'train', 'val', 'test' chứa DataLoader
        class_names: list tên các lớp
        num_classes: số lượng lớp
    """
    data_path = Path(data_dir)

    # Tạo datasets
    train_dataset = datasets.ImageFolder(
        root=str(data_path / "train"),
        transform=get_train_transforms(image_size),
    )
    val_dataset = datasets.ImageFolder(
        root=str(data_path / "val"),
        transform=get_eval_transforms(image_size),
    )
    test_dataset = datasets.ImageFolder(
        root=str(data_path / "test"),
        transform=get_eval_transforms(image_size),
    )

    # Tạo DataLoaders
    pin_memory = torch.cuda.is_available()
    kwargs = loader_kwargs(num_workers, pin_memory)
    dataloaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            **kwargs,
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            **kwargs,
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            **kwargs,
        ),
    }

    class_names = train_dataset.classes
    num_classes = len(class_names)

    print(f"[INFO] Data loaded:")
    print(f"  Train: {len(train_dataset)} images")
    print(f"  Val:   {len(val_dataset)} images")
    print(f"  Test:  {len(test_dataset)} images")
    print(f"  Classes ({num_classes}): {class_names}")

    return dataloaders, class_names, num_classes


def denormalize(tensor):
    """Chuyển tensor đã normalize về dạng hiển thị được."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (tensor * std + mean).clamp(0, 1)
