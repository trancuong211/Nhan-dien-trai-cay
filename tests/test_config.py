import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config, train_kwargs_from_config


SAMPLE_YAML = """
model:
  pretrained: false
  dropout: 0.3
data:
  batch_size: 16
  num_workers: 2
  image_size: 192
training:
  phase1:
    epochs: 3
    lr: 0.002
    weight_decay: 0.0005
  phase2:
    epochs: 4
    lr: 0.00001
    unfreeze_last_n_blocks: 5
optimizer:
  betas: [0.8, 0.99]
  eps: 0.0000001
scheduler:
  T_0: 2
  T_mult: 3
  eta_min: 0.000001
loss:
  label_smoothing: 0.05
regularization:
  gradient_clipping: 0.5
  mixed_precision: false
  balanced_sampling: false
early_stopping:
  patience: 4
  min_delta: 0.01
  monitor: "val_loss"
evaluation:
  tta: false
"""


class TestLoadConfig:
    def test_reads_yaml(self, tmp_path):
        path = tmp_path / "cfg.yaml"
        path.write_text(SAMPLE_YAML, encoding="utf-8")
        cfg = load_config(path)
        assert cfg["data"]["batch_size"] == 16

    def test_empty_yaml_returns_dict(self, tmp_path):
        path = tmp_path / "empty.yaml"
        path.write_text("", encoding="utf-8")
        assert load_config(path) == {}


class TestTrainKwargsFromConfig:
    def test_maps_all_fields(self, tmp_path):
        path = tmp_path / "cfg.yaml"
        path.write_text(SAMPLE_YAML, encoding="utf-8")
        kwargs = train_kwargs_from_config(path)

        assert kwargs["epochs_phase1"] == 3
        assert kwargs["epochs_phase2"] == 4
        assert kwargs["batch_size"] == 16
        assert kwargs["num_workers"] == 2
        assert kwargs["image_size"] == 192
        assert kwargs["pretrained"] is False
        assert kwargs["dropout"] == 0.3
        assert kwargs["unfreeze_blocks"] == 5
        assert kwargs["optimizer_betas"] == (0.8, 0.99)
        assert kwargs["es_monitor"] == "val_loss"
        assert kwargs["use_tta"] is False
        assert kwargs["use_balanced_sampler"] is False

    def test_invalid_betas_raises(self, tmp_path):
        path = tmp_path / "cfg.yaml"
        path.write_text("optimizer:\n  betas: [0.9]\n", encoding="utf-8")
        with pytest.raises(ValueError):
            train_kwargs_from_config(path)
