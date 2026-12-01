"""
config.py — Nạp cấu hình YAML dùng chung cho các entrypoint training.

Tập trung việc ánh xạ YAML -> kwargs của ``src.train.train`` để tránh mỗi
script tự parse cấu hình theo một kiểu khác nhau.
"""
from pathlib import Path

DEFAULT_CONFIG_PATH = Path("configs") / "train_config.yaml"


def load_config(path) -> dict:
    """Đọc file YAML; trả về dict rỗng nếu file không có nội dung."""
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - phụ thuộc môi trường
        raise RuntimeError("Cần cài PyYAML: pip install pyyaml") from exc

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def train_kwargs_from_config(path) -> dict:
    """Ánh xạ cấu hình YAML sang kwargs của ``src.train.train``."""
    cfg = load_config(path)

    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    phase1 = cfg.get("training", {}).get("phase1", {})
    phase2 = cfg.get("training", {}).get("phase2", {})
    optimizer_cfg = cfg.get("optimizer", {})
    scheduler_cfg = cfg.get("scheduler", {})
    loss_cfg = cfg.get("loss", {})
    reg_cfg = cfg.get("regularization", {})
    es_cfg = cfg.get("early_stopping", {})
    eval_cfg = cfg.get("evaluation", {})

    betas = optimizer_cfg.get("betas", [0.9, 0.999])
    if not isinstance(betas, (list, tuple)) or len(betas) != 2:
        raise ValueError("optimizer.betas phải là list gồm 2 số")

    return {
        "epochs_phase1": int(phase1.get("epochs", 15)),
        "epochs_phase2": int(phase2.get("epochs", 20)),
        "batch_size": int(data_cfg.get("batch_size", 32)),
        "num_workers": int(data_cfg.get("num_workers", 0)),
        "lr_phase1": float(phase1.get("lr", 1e-3)),
        "lr_phase2": float(phase2.get("lr", 1e-5)),
        "weight_decay": float(phase1.get("weight_decay", 1e-4)),
        "patience": int(es_cfg.get("patience", 7)),
        "early_stopping_min_delta": float(es_cfg.get("min_delta", 0.001)),
        "es_monitor": str(es_cfg.get("monitor", "val_acc")),
        "use_amp": bool(reg_cfg.get("mixed_precision", True)),
        "use_balanced_sampler": bool(reg_cfg.get("balanced_sampling", True)),
        "grad_clip": float(reg_cfg.get("gradient_clipping", 1.0)),
        "image_size": int(data_cfg.get("image_size", 224)),
        "model_name": str(model_cfg.get("name", "efficientnet_b0")),
        "pretrained": bool(model_cfg.get("pretrained", True)),
        "dropout": float(model_cfg.get("dropout", 0.4)),
        "label_smoothing": float(loss_cfg.get("label_smoothing", 0.1)),
        "unfreeze_blocks": int(phase2.get("unfreeze_last_n_blocks", 8)),
        "optimizer_betas": tuple(float(b) for b in betas),
        "optimizer_eps": float(optimizer_cfg.get("eps", 1e-8)),
        "scheduler_t0": int(scheduler_cfg.get("T_0", 5)),
        "scheduler_t_mult": int(scheduler_cfg.get("T_mult", 2)),
        "scheduler_eta_min": float(scheduler_cfg.get("eta_min", 1e-6)),
        "use_tta": bool(eval_cfg.get("tta", True)),
    }
