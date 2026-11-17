import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.cross_validation import SampleDataset, build_folds, load_samples


class TestLoadSamples:
    """Tests cho load_samples."""

    def test_merges_requested_splits(self, fake_data_dir):
        data_dir, class_names, _ = fake_data_dir

        samples, loaded_names = load_samples(data_dir, splits=("train", "val"))

        assert loaded_names == sorted(class_names)
        assert len(samples) == 3 * 3 + 3 * 3
        assert all(isinstance(path, str) for path, _ in samples)

    def test_only_train_split(self, fake_data_dir):
        data_dir, _, _ = fake_data_dir

        samples, _ = load_samples(data_dir, splits=("train",))

        assert len(samples) == 3 * 3

    def test_missing_data_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_samples(str(tmp_path))


class TestBuildFolds:
    """Tests cho build_folds."""

    def test_returns_requested_number_of_folds(self):
        folds = build_folds([0] * 20 + [1] * 20, n_splits=4, seed=42)
        assert len(folds) == 4

    def test_folds_cover_every_sample_once(self):
        targets = [0] * 20 + [1] * 20
        folds = build_folds(targets, n_splits=4, seed=42)

        all_val_indices = []
        for train_idx, val_idx in folds:
            assert len(train_idx) + len(val_idx) == len(targets)
            assert len(val_idx) == 10
            all_val_indices.extend(val_idx)

        assert sorted(all_val_indices) == list(range(len(targets)))

    def test_folds_are_stratified(self):
        targets = [0] * 20 + [1] * 20
        folds = build_folds(targets, n_splits=4, seed=42)
        labels = np.array(targets)

        for _, val_idx in folds:
            assert (labels[val_idx] == 0).sum() == 5
            assert (labels[val_idx] == 1).sum() == 5


class TestSampleDataset:
    """Tests cho SampleDataset."""

    def test_len_and_targets(self, tmp_path):
        samples = [
            (str(tmp_path / "a.jpg"), 0),
            (str(tmp_path / "b.jpg"), 2),
        ]

        dataset = SampleDataset(samples)

        assert len(dataset) == 2
        assert dataset.targets == [0, 2]

    def test_getitem_returns_transformed_image_and_label(
        self, sample_image, sample_tensor
    ):
        dataset = SampleDataset([(sample_image, 1)], transform=lambda _: sample_tensor)

        image, label = dataset[0]

        assert label == 1
        assert image is sample_tensor
