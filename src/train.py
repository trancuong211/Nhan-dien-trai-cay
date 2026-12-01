"""
train.py — Huấn luyện mô hình nhận diện trái cây.
Hỗ trợ 2 giai đoạn: (1) train classifier, (2) fine-tune toàn bộ.
Tích hợp: AMP, Early Stopping, Class-balanced sampling, TTA evaluation.
"""
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.data import WeightedRandomSampler

# Chỉ thêm thư mục cha khi chạy trực tiếp file này (tránh side-effect khi import)
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_preprocessing import (
    create_dataloaders,
    loader_kwargs,
    IMG_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from src.model import create_model, unfreeze_base
from src.utils import save_preprocess_meta, save_run_config, set_seed


def train_one_epoch(model, dataloader, criterion, optimizer, device, clip_grad: float = None, scaler: GradScaler = None, use_amp: bool = False):
    """Huấn luyện 1 epoch với hỗ trợ AMP."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(dataloader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        if use_amp and scaler is not None:
            with autocast(device_type=device.type):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            if clip_grad:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            if clip_grad:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def evaluate(model, dataloader, criterion, device):
    """Đánh giá model trên tập validation/test."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def _get_default_tta_transforms(image_size: int = IMG_SIZE):
    """Danh sách các transform dùng cho TTA."""
    from torchvision import transforms
    larger = int(round(image_size * 1.14))

    def _resize_crop(size):
        # Resize cạnh ngắn rồi CenterCrop để giữ tỉ lệ ảnh (giống eval transforms)
        return [transforms.Resize(size), transforms.CenterCrop(image_size)]

    def _finish(ops):
        return transforms.Compose(
            ops
            + [
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    return [
        _finish(_resize_crop(image_size)),
        _finish(_resize_crop(larger)),
        _finish(
            _resize_crop(image_size)
            + [transforms.RandomHorizontalFlip(p=1.0)]
        ),
        _finish(
            _resize_crop(larger)
            + [transforms.RandomHorizontalFlip(p=1.0)]
        ),
        _finish(
            _resize_crop(image_size)
            + [transforms.ColorJitter(brightness=0.1, contrast=0.1)]
        ),
    ]


def evaluate_tta(model, dataloader, criterion, device, tta_transforms=None, image_size: int = IMG_SIZE):
    """
    Đánh giá với Test-Time Augmentation (TTA).

    Mỗi ảnh gốc được biến đổi bởi tất cả các transform trong ``tta_transforms``,
    xác suất dự đoán được lấy trung bình. Áp dụng trực tiếp trên dataset gốc
    (PIL) để các transform thực sự có tác dụng, thay vì dùng lại tensor đã
    chuẩn hóa sẵn.
    """
    if tta_transforms is None:
        tta_transforms = _get_default_tta_transforms(image_size)

    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    dataset = getattr(dataloader, "dataset", None)
    batch_sampler = getattr(dataloader, "batch_sampler", None)

    # Fast-path: ImageFolder (có ảnh gốc để áp dụng TTA đúng nghĩa)
    if dataset is not None and batch_sampler is not None and hasattr(dataset, "samples"):
        from PIL import Image

        num_classes = len(dataset.classes)

        def _load_original(idx):
            path, _ = dataset.samples[idx]
            return Image.open(path).convert("RGB")

        with torch.no_grad():
            for batch_indices in batch_sampler:
                labels = torch.tensor(
                    [dataset.samples[i][1] for i in batch_indices],
                    device=device,
                )

                # Đọc ảnh gốc 1 lần rồi áp tất cả transform TTA (tránh I/O lặp lại)
                originals = [_load_original(i) for i in batch_indices]
                probs_sum = torch.zeros(len(batch_indices), num_classes, device=device)
                for tta_tf in tta_transforms:
                    images = torch.stack([tta_tf(img) for img in originals]).to(device)
                    probs_sum += torch.softmax(model(images), dim=1)

                avg_probs = probs_sum / len(tta_transforms)
                log_probs = torch.log(avg_probs + 1e-8)

                running_loss += nn.functional.nll_loss(
                    log_probs, labels, reduction="sum"
                ).item()
                _, predicted = avg_probs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        return epoch_loss, epoch_acc, np.array(all_preds), np.array(all_labels)

    # Fallback: chỉ áp dụng TTA mức tensor (flip) trên batch có sẵn
    with torch.no_grad():
        dummy = torch.randn(1, 3, image_size, image_size, device=device)
        num_classes = model(dummy).shape[1]

        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            probs_sum = (
                torch.softmax(model(images), dim=1)
                + torch.softmax(model(torch.flip(images, dims=[3])), dim=1)
            )
            avg_probs = probs_sum / 2
            loss = nn.functional.nll_loss(torch.log(avg_probs + 1e-8), labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = avg_probs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc, np.array(all_preds), np.array(all_labels)


def get_class_balanced_sampler(dataset, num_classes):
    """Tạo WeightedRandomSampler để cân bằng các lớp."""
    # ImageFolder lưu sẵn nhãn trong .targets, tránh phải load/biến đổi toàn bộ ảnh
    targets = getattr(dataset, "targets", None)
    if targets is None:
        targets = [dataset[i][1] for i in range(len(dataset))]
    targets = np.asarray(targets, dtype=int)

    class_counts = np.bincount(targets, minlength=num_classes)
    class_weights = 1.0 / (class_counts + 1e-6)
    sample_weights = [float(class_weights[t]) for t in targets]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    return sampler


class EarlyStopping:
    """Dừng huấn luyện sớm khi metric theo dõi không cải thiện."""

    def __init__(self, patience: int = 5, min_delta: float = 0.001, mode: str = "min"):
        if mode not in ("min", "max"):
            raise ValueError("mode phải là 'min' hoặc 'max'")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_loss = float("inf") if mode == "min" else float("-inf")
        self.should_stop = False

    def __call__(self, metric):
        if self.mode == "min":
            improved = metric < self.best_loss - self.min_delta
        else:
            improved = metric > self.best_loss + self.min_delta

        if improved:
            self.best_loss = metric
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                print(
                    f"[INFO] Early stopping: metric không cải thiện "
                    f"trong {self.patience} epoch"
                )


def plot_history(history: dict, save_path: str):
    """Vẽ biểu đồ loss và accuracy theo epoch."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss", markersize=3)
    ax1.plot(epochs, history["val_loss"], "r-o", label="Val Loss", markersize=3)
    ax1.set_title("Loss theo Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy
    ax2.plot(epochs, history["train_acc"], "b-o", label="Train Accuracy", markersize=3)
    ax2.plot(epochs, history["val_acc"], "r-o", label="Val Accuracy", markersize=3)
    ax2.set_title("Accuracy theo Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Đã lưu biểu đồ training tại {save_path}")


def fit_two_phase(
    model,
    train_loader,
    val_loader,
    criterion,
    device,
    checkpoint_path: str,
    epochs_phase1: int = 15,
    epochs_phase2: int = 20,
    lr_phase1: float = 1e-3,
    lr_phase2: float = 1e-5,
    patience: int = 7,
    use_amp: bool = True,
    unfreeze_blocks: int = 8,
    verbose: bool = True,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    optimizer_betas=(0.9, 0.999),
    optimizer_eps: float = 1e-8,
    scheduler_t0: int = 5,
    scheduler_t_mult: int = 2,
    scheduler_eta_min: float = 1e-6,
    early_stopping_min_delta: float = 0.001,
    es_monitor: str = "val_acc",
):
    """
    Huấn luyện 2 giai đoạn và trả về (model, history, best_val_acc).
    Dùng chung cho train() và k-fold cross-validation.

    ``es_monitor`` quyết định cả metric lưu best model lẫn metric early stopping
    để tránh lệch hành vi (mặc định: val_acc).
    """
    if es_monitor not in ("val_acc", "val_loss"):
        raise ValueError("es_monitor phải là 'val_acc' hoặc 'val_loss'")
    monitor_mode = "max" if es_monitor == "val_acc" else "min"
    best_metric = float("-inf") if monitor_mode == "max" else float("inf")

    scaler = GradScaler(device.type) if use_amp and device.type == "cuda" else None
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    # ==================== PHASE 1: Train Classifier ====================
    if verbose:
        print("\n" + "=" * 60)
        print("PHASE 1: Train Classifier (Base model frozen)")
        print("=" * 60)

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr_phase1,
        weight_decay=weight_decay,
        betas=optimizer_betas,
        eps=optimizer_eps,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=scheduler_t0, T_mult=scheduler_t_mult, eta_min=scheduler_eta_min
    )
    early_stopping = EarlyStopping(
        patience=patience, min_delta=early_stopping_min_delta, mode=monitor_mode
    )

    for epoch in range(1, epochs_phase1 + 1):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            clip_grad=grad_clip, scaler=scaler, use_amp=use_amp,
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        elapsed = time.time() - start_time
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if verbose:
            print(
                f"  Epoch [{epoch}/{epochs_phase1}] "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
                f"Time: {elapsed:.1f}s"
            )

        # Save best model theo cùng metric với early stopping
        metric = val_acc if es_monitor == "val_acc" else val_loss
        improved = (
            metric > best_metric if monitor_mode == "max" else metric < best_metric
        )
        if improved:
            best_metric = metric
            torch.save(model.state_dict(), checkpoint_path)
            if verbose:
                print(f"  Saved best model ({es_monitor}: {metric:.4f})")
        best_val_acc = max(best_val_acc, val_acc)

        scheduler.step()
        early_stopping(metric)
        if early_stopping.should_stop:
            break

    # ==================== PHASE 2: Fine-tune ====================
    if verbose:
        print("\n" + "=" * 60)
        print(f"PHASE 2: Fine-tune (Unfreeze last {unfreeze_blocks} blocks)")
        print("=" * 60)

    # Load best model from phase 1 (fallback nếu chưa epoch nào được lưu)
    if not os.path.exists(checkpoint_path):
        torch.save(model.state_dict(), checkpoint_path)
    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    model = unfreeze_base(model, num_layers_to_unfreeze=unfreeze_blocks)

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr_phase2,
        weight_decay=weight_decay,
        betas=optimizer_betas,
        eps=optimizer_eps,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=scheduler_t0, T_mult=scheduler_t_mult, eta_min=scheduler_eta_min
    )
    early_stopping = EarlyStopping(
        patience=patience, min_delta=early_stopping_min_delta, mode=monitor_mode
    )

    for epoch in range(1, epochs_phase2 + 1):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            clip_grad=grad_clip, scaler=scaler, use_amp=use_amp,
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        elapsed = time.time() - start_time
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if verbose:
            print(
                f"  Epoch [{epoch}/{epochs_phase2}] "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
                f"Time: {elapsed:.1f}s"
            )

        metric = val_acc if es_monitor == "val_acc" else val_loss
        improved = (
            metric > best_metric if monitor_mode == "max" else metric < best_metric
        )
        if improved:
            best_metric = metric
            torch.save(model.state_dict(), checkpoint_path)
            if verbose:
                print(f"  Saved best model ({es_monitor}: {metric:.4f})")
        best_val_acc = max(best_val_acc, val_acc)

        scheduler.step()
        early_stopping(metric)
        if early_stopping.should_stop:
            break

    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, weights_only=True))

    # Lưu state đầy đủ để có thể resume/điều tra sau này (best_model.pt vẫn là state_dict)
    state_path = Path(checkpoint_path).parent / "training_state.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "history": history,
            "best_val_acc": best_val_acc,
            "es_monitor": es_monitor,
        },
        state_path,
    )

    return model, history, best_val_acc


def train(
    data_dir: str = "data",
    model_dir: str = "models",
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
    dropout: float = 0.4,
    label_smoothing: float = 0.1,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    unfreeze_blocks: int = 8,
    use_tta: bool = True,
    optimizer_betas=(0.9, 0.999),
    optimizer_eps: float = 1e-8,
    scheduler_t0: int = 5,
    scheduler_t_mult: int = 2,
    scheduler_eta_min: float = 1e-6,
    early_stopping_min_delta: float = 0.001,
    es_monitor: str = "val_acc",
    num_workers: int = None,
):
    """
    Huấn luyện model 2 giai đoạn:
      Phase 1: Train classifier (base frozen), lr cao
      Phase 2: Fine-tune toàn bộ, lr thấp
    Tích hợp: AMP, Class-balanced sampling, TTA evaluation.
    """
    if image_size is None:
        image_size = IMG_SIZE
    if num_workers is None:
        num_workers = min(4, os.cpu_count() or 1)

    set_seed(seed)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Image size: {image_size}")
    print(f"[INFO] DataLoader workers: {num_workers}")
    print(f"[INFO] Seed: {seed}")
    print(f"[INFO] AMP: {'Enabled' if use_amp and device.type == 'cuda' else 'Disabled'}")
    print(f"[INFO] Class-balanced sampler: {'Enabled' if use_balanced_sampler else 'Disabled'}")

    # Data
    dataloaders, class_names, num_classes = create_dataloaders(
        data_dir, batch_size=batch_size, image_size=image_size, num_workers=num_workers
    )

    # Class-balanced sampler cho train (tái dùng dataset đã tạo, không load lại)
    if use_balanced_sampler:
        train_dataset = dataloaders["train"].dataset
        sampler = get_class_balanced_sampler(train_dataset, num_classes)
        dataloaders["train"] = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            **loader_kwargs(num_workers, device.type == "cuda"),
        )
        print(f"[INFO] Applied class-balanced sampler")

    # Model
    model = create_model(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_base=True,
        dropout=dropout,
        model_name=model_name,
    )
    model = model.to(device)

    # Loss with label smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    # Lưu metadata
    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(model_dir, "class_names.json"), "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)
    save_preprocess_meta(model_dir, image_size, IMAGENET_MEAN, IMAGENET_STD)
    save_run_config(
        model_dir,
        {
            "data_dir": str(data_dir),
            "image_size": image_size,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "seed": seed,
            "epochs_phase1": epochs_phase1,
            "epochs_phase2": epochs_phase2,
            "lr_phase1": lr_phase1,
            "lr_phase2": lr_phase2,
            "patience": patience,
            "use_amp": use_amp,
            "use_balanced_sampler": use_balanced_sampler,
            "pretrained": pretrained,
            "model_name": model_name,
            "dropout": dropout,
            "label_smoothing": label_smoothing,
            "weight_decay": weight_decay,
            "grad_clip": grad_clip,
            "unfreeze_blocks": unfreeze_blocks,
            "use_tta": use_tta,
            "optimizer": {
                "name": "adamw",
                "betas": list(optimizer_betas),
                "eps": optimizer_eps,
            },
            "scheduler": {
                "name": "cosine_annealing_warm_restarts",
                "T_0": scheduler_t0,
                "T_mult": scheduler_t_mult,
                "eta_min": scheduler_eta_min,
            },
            "early_stopping": {
                "patience": patience,
                "min_delta": early_stopping_min_delta,
                "monitor": es_monitor,
            },
        },
    )

    model, history, best_val_acc = fit_two_phase(
        model,
        dataloaders["train"],
        dataloaders["val"],
        criterion,
        device,
        os.path.join(model_dir, "best_model.pt"),
        epochs_phase1=epochs_phase1,
        epochs_phase2=epochs_phase2,
        lr_phase1=lr_phase1,
        lr_phase2=lr_phase2,
        patience=patience,
        use_amp=use_amp,
        unfreeze_blocks=unfreeze_blocks,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        optimizer_betas=optimizer_betas,
        optimizer_eps=optimizer_eps,
        scheduler_t0=scheduler_t0,
        scheduler_t_mult=scheduler_t_mult,
        scheduler_eta_min=scheduler_eta_min,
        early_stopping_min_delta=early_stopping_min_delta,
        es_monitor=es_monitor,
    )

    model.load_state_dict(torch.load(os.path.join(model_dir, "best_model.pt"), weights_only=True))

    # Standard eval for comparison
    std_loss, std_acc = evaluate(model, dataloaders["test"], criterion, device)

    if use_tta:
        # ==================== FINAL EVALUATION WITH TTA ====================
        print("\n" + "=" * 60)
        print("FINAL EVALUATION: Test-Time Augmentation (TTA)")
        print("=" * 60)

        tta_loss, tta_acc, tta_preds, tta_labels = evaluate_tta(
            model, dataloaders["test"], criterion, device, image_size=image_size
        )

        print(f"TTA Test Loss: {tta_loss:.4f} Acc: {tta_acc:.4f} ({tta_acc*100:.2f}%)")
        print(f"Standard Test Acc (from eval): {std_acc:.4f} ({std_acc*100:.2f}%)")
        print(f"TTA Improvement: {(tta_acc - std_acc)*100:+.2f}%")

        # Confusion matrix for TTA
        from sklearn.metrics import confusion_matrix
        cm_tta = confusion_matrix(tta_labels, tta_preds)
        np.fill_diagonal(cm_tta, 0)
        top_confused = []
        for i in range(num_classes):
            for j in range(num_classes):
                if cm_tta[i, j] > 0:
                    top_confused.append((class_names[i], class_names[j], cm_tta[i, j]))
        top_confused.sort(key=lambda x: x[2], reverse=True)
        print("\nTop confused pairs (TTA):")
        for true_cls, pred_cls, count in top_confused[:10]:
            print(f"  {true_cls} -> {pred_cls}: {count} times")

        # Save TTA results
        with open(os.path.join(model_dir, "tta_results.txt"), "w") as f:
            f.write(f"TTA Test Accuracy: {tta_acc:.4f}\n")
            f.write(f"Standard Test Accuracy: {std_acc:.4f}\n")
            f.write(f"TTA Improvement: {(tta_acc - std_acc)*100:+.2f}%\n\n")
            f.write("Top confused pairs:\n")
            for true_cls, pred_cls, count in top_confused[:10]:
                f.write(f"  {true_cls} -> {pred_cls}: {count}\n")
    else:
        print("\n" + "=" * 60)
        print("FINAL EVALUATION (TTA disabled)")
        print("=" * 60)
        print(f"Test Loss: {std_loss:.4f} Acc: {std_acc:.4f} ({std_acc*100:.2f}%)")
        with open(os.path.join(model_dir, "tta_results.txt"), "w") as f:
            f.write("TTA disabled\n")
            f.write(f"Standard Test Accuracy: {std_acc:.4f}\n")

    # Plot history
    plot_history(history, os.path.join(model_dir, "training_history.png"))

    # Save history
    with open(os.path.join(model_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n[INFO] Training complete! Best val accuracy: {best_val_acc:.4f}")
    print(f"[INFO] Model saved at: {os.path.join(model_dir, 'best_model.pt')}")

    return model, history


if __name__ == "__main__":
    project_root = Path(__file__).parent.parent
    train(
        data_dir=str(project_root / "data"),
        model_dir=str(project_root / "models"),
    )
