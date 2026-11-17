import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.download_data import _split_train_val, download_fruits


def _make_class_images(root: Path, class_name: str, count: int) -> Path:
    cls_dir = root / class_name
    cls_dir.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        (cls_dir / f"{class_name}_{i}.jpg").write_bytes(b"fake-image")
    return cls_dir


class TestSplitTrainVal:
    """Tests cho _split_train_val."""

    def test_moves_val_ratio_from_each_class(self, tmp_path):
        train_dir = tmp_path / "train"
        val_dir = tmp_path / "val"
        _make_class_images(train_dir, "apple", 10)
        _make_class_images(train_dir, "banana", 10)

        _split_train_val(train_dir, val_dir, val_ratio=0.15)

        assert len(list((val_dir / "apple").iterdir())) == 1
        assert len(list((val_dir / "banana").iterdir())) == 1
        assert len(list((train_dir / "apple").iterdir())) == 9
        assert len(list((train_dir / "banana").iterdir())) == 9

    def test_keeps_at_least_one_image_in_val(self, tmp_path):
        train_dir = tmp_path / "train"
        val_dir = tmp_path / "val"
        _make_class_images(train_dir, "kiwi", 2)

        _split_train_val(train_dir, val_dir, val_ratio=0.15)

        assert len(list((val_dir / "kiwi").iterdir())) == 1
        assert len(list((train_dir / "kiwi").iterdir())) == 1

    def test_ignores_non_directory_entries(self, tmp_path):
        train_dir = tmp_path / "train"
        val_dir = tmp_path / "val"
        train_dir.mkdir()
        (train_dir / "README.txt").write_text("not a class", encoding="utf-8")
        _make_class_images(train_dir, "mango", 4)

        _split_train_val(train_dir, val_dir, val_ratio=0.5)

        assert (train_dir / "README.txt").exists()
        assert len(list((val_dir / "mango").iterdir())) == 2


class TestDownloadFruits:
    """Tests cho download_fruits (không gọi mạng)."""

    def test_skips_download_when_train_exists(self, tmp_path):
        _make_class_images(tmp_path / "train", "apple", 1)

        result = download_fruits(str(tmp_path))

        assert Path(result) == tmp_path
