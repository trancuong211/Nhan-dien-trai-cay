"""
cross_validation.py — Huấn luyện K-fold và đánh giá ensemble.

Gộp train + val để chia K fold (stratified), train mỗi fold một model,
sau đó trung bình xác suất của tất cả fold khi dự đoán (ensemble).
Tập test (nếu có) chỉ dùng để đánh giá cuối cùng.

Chạy:
    python -m src.cross_validation --folds 5
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    get_eval_transforms,
    get_train_transforms,
    loader_kwargs,
)
from src.model import create_model
from src.train import evaluate, fit_two_phase, get_class_balanced_sampler
from src.utils import save_preprocess_meta, set_seed


class SampleDataset(Dataset):
    """Dataset từ danh sách (đường_dẫn, nhãn) với transform cho trước."""

    def __init__(self, samples, transform=None):
        self.samples = list(samples)
        self.transform = transform
        self.targets = [label for _, label in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def load_samples(data_dir: str, splits=("train", "val")):
    """Gộp mẫu từ nhiều split, trả về (samples, class_names)."""
    all_samples = []
    class_names = None

    for split in splits:
        root = Path(data_dir) / split
        if not root.exists():
            continue
        dataset = ImageFolder(root=str(root))
        if class_names is None:
            class_names = dataset.classes
        elif dataset.classes != class_names:
            raise ValueError(
                f"Thứ tự lớp của split '{split}' không khớp: "
                f"{dataset.classes} != {class_names}"
            )
        all_samples.extend(dataset.samples)

    if class_names is None:
        raise FileNotFoundError(f"Không tìm thấy dữ liệu trong {data_dir}")
    return all_samples, class_names


def build_folds(targets, n_splits: int = 5, seed: int = 42):
    """Chia stratified K-fold, trả về list (train_idx, val_idx)."""
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(targets)), np.array(targets)))


def _make_loader(
    dataset,
    batch_size,
    device,
    train=False,
    num_classes=None,
    use_balanced=True,
    num_workers=0,
):
    kwargs = loader_kwargs(num_workers, device.type == "cuda")
    if train and use_balanced:
        sampler = get_class_balanced_sampler(dataset, num_classes)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            **kwargs,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        **kwargs,
    )


def evaluate_ensemble(
    data_dir: str,
    folds_dir: Path,
    class_names,
    n_splits: int,
    image_size: int,
    batch_size: int,
    device,
    num_workers: int = 0,
    model_name: str = "efficientnet_b0",
):
    """Đánh giá ensemble (trung bình xác suất các fold) trên tập test."""
    test_root = Path(data_dir) / "test"
    if not test_root.exists():
        return None

    test_dataset = ImageFolder(
        root=str(test_root), transform=get_eval_transforms(image_size)
    )
    if test_dataset.classes != list(class_names):
        raise ValueError(
            f"Tập test có lớp {test_dataset.classes}, mong đợi {class_names}"
        )

    loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        **loader_kwargs(num_workers, device.type == "cuda"),
    )

    fold_accuracies = []
    probs_sum = None
    labels_all = None

    for k in range(1, n_splits + 1):
        model_path = folds_dir / f"fold_{k}.pt"
        model = create_model(
            num_classes=len(class_names),
            pretrained=False,
            freeze_base=False,
            model_name=model_name,
        )
        model.load_state_dict(
            torch.load(model_path, map_location=device, weights_only=True)
        )
        model = model.to(device).eval()

        fold_probs = []
        fold_labels = []
        with torch.no_grad():
            for images, labels in loader:
                logits = model(images.to(device))
                fold_probs.append(torch.softmax(logits, dim=1).cpu())
                fold_labels.append(labels)

        probs = torch.cat(fold_probs)
        labels = torch.cat(fold_labels)
        fold_acc = (probs.argmax(1) == labels).float().mean().item()
        fold_accuracies.append(fold_acc)

        probs_sum = probs if probs_sum is None else probs_sum + probs
        labels_all = labels

    ensemble_probs = probs_sum / n_splits
    ensemble_acc = (ensemble_probs.argmax(1) == labels_all).float().mean().item()

    return {
        "fold_accuracies": fold_accuracies,
        "ensemble_accuracy": ensemble_acc,
        "n_test": int(len(labels_all)),
    }


def run_kfold(
    data_dir: str = "data",
    model_dir: str = "models",
    n_splits: int = 5,
    epochs_phase1: int = 15,
    epochs_phase2: int = 20,
    batch_size: int = 32,
    lr_phase1: float = 1e-3,
    lr_phase2: float = 1e-5,
    patience: int = 7,
    use_amp: bool = True,
    use_balanced_sampler: bool = True,
    image_size: int = None,
    seed: int = 42,
    pretrained: bool = True,
    model_name: str = "efficientnet_b0",
    unfreeze_blocks: int = 8,
    num_workers: int = None,
):
    """Chạy K-fold, lưu từng model vào models/folds/ và đánh giá ensemble."""
    if image_size is None:
        image_size = IMG_SIZE
    if num_workers is None:
        num_workers = min(4, os.cpu_count() or 1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[INFO] Device: {device} | Image size: {image_size} | "
        f"Folds: {n_splits} | Workers: {num_workers}"
    )

    samples, class_names = load_samples(data_dir, splits=("train", "val"))
    targets = [label for _, label in samples]
    num_classes = len(class_names)

    model_path = Path(model_dir)
    folds_dir = model_path / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)

    with open(model_path / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)
    save_preprocess_meta(model_dir, image_size, IMAGENET_MEAN, IMAGENET_STD)

    folds = build_folds(targets, n_splits=n_splits, seed=seed)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    fold_results = []

    for k, (train_idx, val_idx) in enumerate(folds, 1):
        print("\n" + "=" * 60)
        print(f"FOLD {k}/{n_splits} — train {len(train_idx)} | val {len(val_idx)}")
        print("=" * 60)

        set_seed(seed + k)

        train_dataset = SampleDataset(
            [samples[i] for i in train_idx], get_train_transforms(image_size)
        )
        val_dataset = SampleDataset(
            [samples[i] for i in val_idx], get_eval_transforms(image_size)
        )

        train_loader = _make_loader(
            train_dataset,
            batch_size,
            device,
            train=True,
            num_classes=num_classes,
            use_balanced=use_balanced_sampler,
            num_workers=num_workers,
        )
        val_loader = _make_loader(
            val_dataset, batch_size, device, train=False, num_workers=num_workers
        )

        model = create_model(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_base=True,
            model_name=model_name,
        ).to(device)

        checkpoint_path = str(folds_dir / f"fold_{k}.pt")
        model, history, best_val_acc = fit_two_phase(
            model,
            train_loader,
            val_loader,
            criterion,
            device,
            checkpoint_path,
            epochs_phase1=epochs_phase1,
            epochs_phase2=epochs_phase2,
            lr_phase1=lr_phase1,
            lr_phase2=lr_phase2,
            patience=patience,
            use_amp=use_amp,
            unfreeze_blocks=unfreeze_blocks,
        )

        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        fold_results.append(
            {"fold": k, "best_val_acc": best_val_acc, "val_acc": val_acc, "val_loss": val_loss}
        )
        print(f"[INFO] Fold {k}: best_val_acc={best_val_acc:.4f} val_acc={val_acc:.4f}")

    ensemble = evaluate_ensemble(
        data_dir,
        folds_dir,
        class_names,
        n_splits,
        image_size,
        batch_size,
        device,
        num_workers=num_workers,
        model_name=model_name,
    )

    val_accs = np.array([r["val_acc"] for r in fold_results])
    results = {
        "n_splits": n_splits,
        "image_size": image_size,
        "seed": seed,
        "model_name": model_name,
        "class_names": class_names,
        "folds": fold_results,
        "cv_mean_val_acc": float(val_accs.mean()),
        "cv_std_val_acc": float(val_accs.std()),
        "ensemble": ensemble,
    }

    with open(model_path / "kfold_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    lines = [
        f"K-fold ({n_splits} folds), image_size={image_size}, seed={seed}",
        f"CV val accuracy: {results['cv_mean_val_acc']:.4f} "
        f"± {results['cv_std_val_acc']:.4f}",
    ]
    for r in fold_results:
        lines.append(
            f"  Fold {r['fold']}: val_acc={r['val_acc']:.4f} "
            f"loss={r['val_loss']:.4f}"
        )
    if ensemble is not None:
        lines.append(
            f"Ensemble test accuracy: {ensemble['ensemble_accuracy']:.4f} "
            f"({ensemble['ensemble_accuracy'] * 100:.2f}%) "
            f"on {ensemble['n_test']} ảnh"
        )
        for i, acc in enumerate(ensemble["fold_accuracies"], 1):
            lines.append(f"  Test acc fold {i}: {acc:.4f}")

    report = "\n".join(lines)
    with open(model_path / "kfold_results.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print("\n" + report)

    return results


def main():
    parser = argparse.ArgumentParser(description="K-fold training + ensemble")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs-phase1", type=int, default=15)
    parser.add_argument("--epochs-phase2", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-phase1", type=float, default=1e-3)
    parser.add_argument("--lr-phase2", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--image-size", type=int, default=IMG_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unfreeze-blocks", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-balanced-sampler", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--model-name", default="efficientnet_b0")
    args = parser.parse_args()

    run_kfold(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        n_splits=args.folds,
        epochs_phase1=args.epochs_phase1,
        epochs_phase2=args.epochs_phase2,
        batch_size=args.batch_size,
        lr_phase1=args.lr_phase1,
        lr_phase2=args.lr_phase2,
        patience=args.patience,
        use_amp=not args.no_amp,
        use_balanced_sampler=not args.no_balanced_sampler,
        image_size=args.image_size,
        seed=args.seed,
        pretrained=not args.no_pretrained,
        model_name=args.model_name,
        unfreeze_blocks=args.unfreeze_blocks,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
