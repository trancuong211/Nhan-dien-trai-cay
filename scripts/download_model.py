#!/usr/bin/env python
"""
Download pre-trained model from Hugging Face Hub or Google Drive.
Run this script if you don't want to train from scratch.

Repo id / Google Drive file ids are NOT hard-coded. Provide them via CLI flags
or environment variables (see .env.example):

    python scripts/download_model.py --source hf --hf-repo <user>/<repo>
    HF_REPO_ID=<user>/<repo> python scripts/download_model.py --source hf

    python scripts/download_model.py --source gdrive \
        --gdrive-model-id <id> --gdrive-class-names-id <id>
"""
import argparse
import os
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass

try:
    from huggingface_hub import hf_hub_download
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

try:
    import gdown
    GDOWN_AVAILABLE = True
except ImportError:
    GDOWN_AVAILABLE = False


MODEL_FILES = {
    "best_model.pt": {
        "hf_filename": "best_model.pt",
        "gdrive_arg": "gdrive_model_id",
        "gdrive_env": "GDRIVE_MODEL_ID",
    },
    "class_names.json": {
        "hf_filename": "class_names.json",
        "gdrive_arg": "gdrive_class_names_id",
        "gdrive_env": "GDRIVE_CLASS_NAMES_ID",
    },
}

PLACEHOLDER_MARKERS = (
    "your-username",
    "your_username",
    "your-gdrive",
    "your_gdrive",
    "<",
)


def is_configured(value) -> bool:
    """Trả về True nếu giá trị đã được cấu hình (không rỗng, không phải placeholder)."""
    if not value:
        return False
    lowered = str(value).strip().lower()
    return not any(marker in lowered for marker in PLACEHOLDER_MARKERS)


def resolve_hf_repo(cli_value=None):
    value = cli_value or os.environ.get("HF_REPO_ID")
    return value if is_configured(value) else None


def resolve_gdrive_id(filename: str, cli_value=None):
    info = MODEL_FILES[filename]
    value = cli_value or os.environ.get(info["gdrive_env"])
    return value if is_configured(value) else None


def download_from_hf(repo_id: str, filename: str, local_dir: Path) -> bool:
    """Download file from Hugging Face Hub."""
    if not HF_AVAILABLE:
        print("huggingface_hub not installed. Install with: pip install huggingface_hub")
        return False

    try:
        print(f"Downloading {filename} from HF Hub ({repo_id})...")
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(local_dir),
        )
        print(f"✓ Downloaded to {local_dir / filename}")
        return True
    except Exception as e:
        print(f"✗ Failed to download from HF Hub: {e}")
        return False


def download_from_gdrive(file_id: str, output_path: Path) -> bool:
    """Download file from Google Drive."""
    if not GDOWN_AVAILABLE:
        print("gdown not installed. Install with: pip install gdown")
        return False

    try:
        print(f"Downloading from Google Drive (ID: {file_id})...")
        gdown.download(id=file_id, output=str(output_path), quiet=False)
        if not output_path.exists():
            print("✗ Download finished but file was not created")
            return False
        print(f"✓ Downloaded to {output_path}")
        return True
    except Exception as e:
        print(f"✗ Failed to download from Google Drive: {e}")
        return False


def print_config_help(source: str):
    print("\n[INFO] Chưa cấu hình nguồn tải model. Ví dụ:")
    if source in ("hf", "auto"):
        print("  python scripts/download_model.py --source hf --hf-repo <user>/<repo>")
        print("  hoặc đặt biến môi trường HF_REPO_ID=<user>/<repo>")
    if source in ("gdrive", "auto"):
        print(
            "  python scripts/download_model.py --source gdrive "
            "--gdrive-model-id <id> --gdrive-class-names-id <id>"
        )
        print("  hoặc đặt GDRIVE_MODEL_ID / GDRIVE_CLASS_NAMES_ID")


def main():
    parser = argparse.ArgumentParser(description="Download pre-trained model files")
    parser.add_argument(
        "--source",
        choices=["hf", "gdrive", "auto"],
        default="auto",
        help="Download source (default: auto)",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models"),
        help="Directory to save model files (default: models)",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=list(MODEL_FILES.keys()),
        help="Files to download (default: all)",
    )
    parser.add_argument("--hf-repo", help="Hugging Face repo id (<user>/<repo>)")
    parser.add_argument("--gdrive-model-id", help="Google Drive file id for best_model.pt")
    parser.add_argument(
        "--gdrive-class-names-id", help="Google Drive file id for class_names.json"
    )
    args = parser.parse_args()

    hf_repo = resolve_hf_repo(args.hf_repo)
    gdrive_ids = {
        filename: resolve_gdrive_id(filename, getattr(args, info["gdrive_arg"]))
        for filename, info in MODEL_FILES.items()
    }

    if not hf_repo and not any(gdrive_ids.values()):
        print("✗ Chưa cấu hình nguồn tải model (repo HF / Google Drive file id).")
        print_config_help(args.source)
        sys.exit(1)

    args.model_dir.mkdir(parents=True, exist_ok=True)

    success = True
    for filename in args.files:
        if filename not in MODEL_FILES:
            print(f"Unknown file: {filename}")
            success = False
            continue

        info = MODEL_FILES[filename]
        output_path = args.model_dir / filename

        if output_path.exists():
            print(f"✓ {filename} already exists, skipping")
            continue

        downloaded = False

        if args.source in ("hf", "auto") and hf_repo:
            downloaded = download_from_hf(hf_repo, info["hf_filename"], args.model_dir)

        if not downloaded and args.source in ("gdrive", "auto") and gdrive_ids[filename]:
            downloaded = download_from_gdrive(gdrive_ids[filename], output_path)

        if not downloaded:
            print(f"✗ Failed to download {filename} from any source")
            success = False

    if success:
        print("\n✓ All files downloaded successfully!")
        sys.exit(0)

    print("\n✗ Some files failed to download")
    if not hf_repo:
        print("  Hugging Face: chưa cấu hình --hf-repo / HF_REPO_ID")
    missing_gdrive = [name for name, value in gdrive_ids.items() if not value]
    if missing_gdrive:
        print(f"  Google Drive: chưa cấu hình id cho {', '.join(missing_gdrive)}")
    sys.exit(1)


if __name__ == "__main__":
    main()
