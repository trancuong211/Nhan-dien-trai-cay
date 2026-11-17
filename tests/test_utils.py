import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_preprocess_meta, save_preprocess_meta, set_seed


class TestSetSeed:
    """Tests cho set_seed."""

    def test_reproducible_random(self):
        import random

        set_seed(123)
        first = [random.random() for _ in range(3)]
        set_seed(123)
        second = [random.random() for _ in range(3)]
        assert first == second

    def test_reproducible_numpy(self):
        import numpy as np

        set_seed(7)
        first = np.random.rand(3)
        set_seed(7)
        second = np.random.rand(3)
        assert np.allclose(first, second)

    def test_reproducible_torch(self):
        import torch

        set_seed(7)
        first = torch.rand(3)
        set_seed(7)
        second = torch.rand(3)
        assert torch.equal(first, second)


class TestPreprocessMeta:
    """Tests cho save/load preprocess metadata."""

    def test_save_and_load_roundtrip(self, tmp_path):
        path = save_preprocess_meta(
            str(tmp_path), 260, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        )

        assert path.exists()
        meta = load_preprocess_meta(str(tmp_path))
        assert meta["image_size"] == 260
        assert meta["mean"] == [0.485, 0.456, 0.406]
        assert meta["std"] == [0.229, 0.224, 0.225]

    def test_load_missing_returns_defaults(self, tmp_path):
        meta = load_preprocess_meta(str(tmp_path), default_image_size=224)
        assert meta == {"image_size": 224, "mean": None, "std": None}

    def test_load_fills_missing_keys(self, tmp_path):
        (tmp_path / "preprocess.json").write_text(
            json.dumps({"image_size": 260}), encoding="utf-8"
        )

        meta = load_preprocess_meta(str(tmp_path))
        assert meta["image_size"] == 260
        assert meta["mean"] is None
        assert meta["std"] is None
