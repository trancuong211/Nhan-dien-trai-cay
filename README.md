# 🍎 Fruit Recognition — Nhận diện trái cây bằng AI

Ứng dụng nhận diện **5 loại trái cây** (`apple`, `banana`, `mango`, `orange`, `watermelon`)
bằng **Transfer Learning** với **EfficientNet-B0** (PyTorch), kèm web demo Streamlit
chạy được trên CPU.

- **Backbone:** EfficientNet-B0 (pretrained ImageNet), ~5.3M params
- **Input:** 224×224 RGB, chuẩn hóa ImageNet
- **Training:** 2 giai đoạn (freeze → fine-tune), AMP, label smoothing, balanced sampling, TTA
- **Kết quả:** 100% test accuracy (49 ảnh) trên `data/` với EfficientNet-B0 (TTA 97.96%)

---

## 🚀 Cách chạy project

### Yêu cầu
- Python 3.10+
- PyTorch / Torchvision (khuyến nghị GPU + CUDA để bật AMP, train nhanh hơn)
- RAM 8GB+ (khuyến nghị 16GB)

`requirements.txt` đã pin version để build tái lập. Nếu cần nâng cấp, sửa có chủ đích rồi
chạy lại test.

### 1. Cài đặt

```bash
# Virtual environment (khuyến nghị)
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# PyTorch (chọn đúng phiên bản CUDA)
# CPU only:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# CUDA 11.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
# CUDA 12.1:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Các thư viện còn lại
pip install -r requirements.txt

# (Optional) Development dependencies
pip install -r requirements-dev.txt
```

Kiểm tra nhanh:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
python -c "import streamlit; print('Streamlit:', streamlit.__version__)"
```

### 2. Chuẩn bị dữ liệu

Dữ liệu cần đúng cấu trúc `data/train`, `data/val`, `data/test`, mỗi split có 5 thư mục lớp.

```bash
# Tải dataset từ Kaggle (~100MB) và tổ chức vào data/
python src/download_data.py
```

Hoặc dùng Fruits-360 (Kaggle), xem chi tiết ở mục [Dữ liệu](#-dữ-liệu).

### 3. Huấn luyện (hoặc tải model có sẵn)

```bash
# Full training (khuyến nghị, dùng config YAML)
python scripts/retrain.py --config configs/train_config.yaml

# Train nhanh cho CPU
python scripts/fast_retrain.py --config configs/train_config.yaml
```

Nếu không muốn train, xem [Tải model có sẵn](#-tải-model-có-sẵn-không-cần-train).

### 4. Chạy web demo

```bash
python -m streamlit run app/streamlit_app.py
```

Mở `http://localhost:8501`, chọn tab **Camera** hoặc **Tải ảnh lên**.

### 5. Dự đoán nhanh từ CLI

```bash
python src/predict.py path/to/fruit.jpg
python src/predict.py path/to/fruit.jpg models --top-k 5
```

### 6. Đánh giá model

```bash
python src/evaluate.py
```

> Tóm tắt luồng: **cài dependencies → có `data/` → train (hoặc tải model) → chạy Streamlit**.

---

## 📊 Kết quả

| Bộ model | Dữ liệu | Test Accuracy | Macro F1 | Best Val Acc |
|----------|---------|---------------|----------|--------------|
| `models/` | `data/` (382/48/49 ảnh) | **100.00%** | 1.0000 | 100.00% |

- `models/` dùng EfficientNet-B0, `image_size=224`, ~5.3M params, vừa retrain lại.
- Kết quả đo bằng `scripts/retrain.py` + `src/evaluate.py` (TTA 97.96%).
- `data/` có thể còn ảnh trùng giữa các split nên accuracy bị lạm phát; `data_clean/`
  được tạo bởi `scripts/make_clean_split.py` (chống leakage) nên phản ánh khả năng
  tổng quát thực tế hơn.

Các cặp lớp hay nhầm lẫn (từ `src/evaluate.py`):

- `models/`: không có (test accuracy 100%)

---

## 📁 Cấu trúc dự án

```
fruit-recognition/
├── .env.example                   # Template biến môi trường (copy thành .env)
├── Dockerfile                     # Multi-stage, chạy non-root
├── README.md
├── requirements.txt               # Dependencies production (pinned)
├── requirements-dev.txt           # Dependencies development
│
├── configs/
│   └── train_config.yaml          # Hyperparameters
│
├── scripts/
│   ├── retrain.py                 # Train đầy đủ (2 phase, AMP, TTA)
│   ├── fast_retrain.py            # Wrapper train nhanh cho CPU (--data-dir/--model-dir)
│   ├── import_fruits360.py        # Import Fruits-360 (Kaggle) -> data/
│   ├── make_clean_split.py        # Tạo split sạch chống leakage
│   ├── find_mislabeled.py         # Tìm ảnh có nhãn nghi vấn
│   └── download_model.py          # Tải model từ HF Hub/Google Drive
│
├── app/
│   └── streamlit_app.py           # Ứng dụng web demo
│
├── data/                          # gitignore, chỉ giữ .gitkeep
│   ├── train/<class>/             # 5 classes
│   ├── val/<class>/
│   └── test/<class>/
│
├── data_clean/                    # gitignore, split sạch (make_clean_split.py)
│   ├── train/<class>/
│   ├── val/<class>/
│   └── test/<class>/
│
├── models/                        # gitignore file .pt, giữ metadata
│   ├── best_model.pt              # EfficientNet-B0
│   ├── class_names.json
│   ├── preprocess.json            # image_size/mean/std dùng khi inference
│   ├── run_config.json            # Hyperparameters + phiên bản môi trường
│   ├── training_state.pt          # Optimizer/scheduler/history (để resume/điều tra)
│   ├── training_history.json/.png
│   ├── tta_results.txt
│   ├── confusion_matrix.png
│   └── classification_report.txt
│
├── notebooks/
│   └── exploration.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py                  # Loader YAML dùng chung cho entrypoint
│   ├── model.py                   # create_model / unfreeze_base
│   ├── data_preprocessing.py      # transforms + dataloaders
│   ├── train.py                   # pipeline 2 phase + TTA
│   ├── cross_validation.py        # K-fold + ensemble
│   ├── evaluate.py                # classification report + confusion matrix
│   ├── predict.py                 # FruitPredictor / EnsemblePredictor
│   ├── download_data.py           # Tải dataset Kaggle
│   └── utils.py                   # seed, metadata, run config
│
└── tests/                         # pytest
```

---

## 📦 Dữ liệu

Cấu trúc bắt buộc (mỗi split có đúng 5 thư mục lớp, tên lớp trùng nhau):

```
data/
├── train/
│   ├── apple/
│   ├── banana/
│   ├── mango/
│   ├── orange/
│   └── watermelon/
├── val/       # cùng cấu trúc
└── test/      # cùng cấu trúc
```

### Cách 1 — Dataset có sẵn của project

```bash
python src/download_data.py
```

Script tải dataset "Fruit and Vegetable Image Recognition" từ Kaggle (~100MB) và tổ chức
thành `data/train`, `data/test`, `data/val`. Dataset gốc có nhiều lớp hơn 5, nên chỉ giữ
lại 5 thư mục lớp cần dùng. Cần đăng nhập Kaggle (`~/.kaggle/kaggle.json`).

### Cách 2 — Fruits-360 (Kaggle)

Dataset [moltean/fruits](https://www.kaggle.com/datasets/moltean/fruits) có 131 lớp,
ảnh 100×100, thư mục `Training/` và `Test/`. Dùng script để lọc/gộp các biến thể về 5 lớp
và tách `val` từ `Training`:

```bash
# Tự tải bằng kagglehub
python scripts/import_fruits360.py --download --out-dir data_fruits360

# Hoặc trỏ tới thư mục đã giải nén
python scripts/import_fruits360.py --source "C:/path/to/fruits-360" --out-dir data_fruits360

# Chỉ xem thống kê, không copy
python scripts/import_fruits360.py --source "C:/path/to/fruits-360" --dry-run
```

Sau đó train với thư mục mới:

```bash
python scripts/fast_retrain.py --data-dir data_fruits360 --model-dir models_fruits360
```

> Lưu ý: ảnh Fruits-360 chỉ 100×100 nền trắng studio, sẽ được upscale lên 224 và khác
> domain với ảnh thực tế (webcam/điện thoại) → accuracy khi dùng app có thể giảm.

### Split sạch chống leakage

```bash
python scripts/make_clean_split.py
```

Gộp ảnh trùng (MD5, tùy chọn gần trùng), chia stratified theo nhóm ảnh duy nhất và ghi
ra `data_clean/` kèm báo cáo `clean_split_report.txt`.

---

## 🏋️ Huấn luyện

### 1. Full training (khuyến nghị, GPU + AMP)

```bash
python scripts/retrain.py
# hoặc dùng config YAML
python scripts/retrain.py --config configs/train_config.yaml
```

- Tự bật AMP nếu có CUDA
- Balanced sampling, label smoothing, gradient clipping, early stopping, TTA evaluation
- Early stopping và lưu best model dùng **cùng metric** (`early_stopping.monitor`,
  mặc định `val_acc`)
- DataLoader tự bật `num_workers`, `persistent_workers`, `prefetch_factor` và seed worker
  để tăng tốc và tái lập
- Output: `models/best_model.pt`, `class_names.json`, `preprocess.json`,
  `run_config.json`, `training_state.pt`, `training_history.json/.png`,
  `tta_results.txt`, `classification_report.txt`, `confusion_matrix.png`

### 2. Train nhanh cho CPU

```bash
python scripts/fast_retrain.py
# tùy chọn thư mục dữ liệu/model
python scripts/fast_retrain.py --data-dir data --model-dir models
# dùng config + tùy chỉnh số epoch/worker
python scripts/fast_retrain.py --config configs/train_config.yaml --epochs-phase2 10 --num-workers 2
```

- Là wrapper mỏng quanh `src.train.train` (không còn copy logic train riêng)
- Mặc định 15 + 20 epochs, batch_size=32, tắt TTA để chạy nhanh (bật bằng `--tta`)
- Output: `best_model.pt`, `class_names.json`, `preprocess.json`, `run_config.json`,
  `training_state.pt`, `training_history.json/.png`

### 3. K-fold cross-validation + ensemble

```bash
python -m src.cross_validation --folds 5 --data-dir data --model-dir models
```

- Gộp `train` + `val`, chia stratified K-fold, lưu từng fold vào `models/folds/fold_*.pt`
- Đánh giá ensemble trên `test`; kết quả ghi vào `models/kfold_results.json/.txt`
- App tự dùng ensemble nếu phát hiện `models/folds/fold_*.pt`

### 4. Train bằng Python API

```python
from src.train import train

train(
    data_dir="data",
    model_dir="models",
    model_name="efficientnet_b0",
    epochs_phase1=15,
    epochs_phase2=20,
    batch_size=32,
    lr_phase1=1e-3,
    lr_phase2=1e-5,
    patience=7,
    use_amp=True,
    use_balanced_sampler=True,
    dropout=0.3,
    es_monitor="val_acc",   # hoặc "val_loss"
)
```

---

## 📈 Đánh giá

```bash
# Đánh giá models/ trên data/
python src/evaluate.py
```

Hoặc chỉ định thư mục:

```bash
python -c "from src.evaluate import evaluate_model; evaluate_model(data_dir='data', model_dir='models')"
```

Output: accuracy, classification report (precision/recall/F1), confusion matrix và top
các cặp lớp nhầm lẫn. File được ghi vào `classification_report.txt` và
`confusion_matrix.png` trong thư mục model.

Đánh giá với TTA:

```bash
python -c "
import torch, torch.nn as nn
from src.model import create_model
from src.train import evaluate_tta
from src.data_preprocessing import create_dataloaders
from src.utils import load_model_name

dataloaders, _, num_classes = create_dataloaders('data')
model = create_model(num_classes, pretrained=False, freeze_base=False,
                     model_name=load_model_name('models'))
model.load_state_dict(torch.load('models/best_model.pt', map_location='cpu'))
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
loss, acc, preds, labels = evaluate_tta(model, dataloaders['test'], criterion, torch.device('cpu'))
print(f'TTA Accuracy: {acc:.4f}')
"
```

> Eval/TTA dùng `Resize(cạnh ngắn) + CenterCrop` để giữ tỉ lệ ảnh (không bị méo như
> resize vuông trực tiếp).

---

## 🔮 Dự đoán

```bash
# 1 ảnh
python src/predict.py path/to/fruit.jpg

# top-5, chỉ định thư mục model
python src/predict.py path/to/fruit.jpg models --top-k 5

# ensemble các fold
python src/predict.py path/to/fruit.jpg models --ensemble
```

Dùng như module:

```python
from src.predict import FruitPredictor, get_predictor

# get_predictor cache theo model_dir để tránh reload model
predictor = get_predictor("models")
for label, conf in predictor.predict("path/to/image.jpg", top_k=5):
    print(f"{label}: {conf*100:.1f}%")
```

Batch prediction:

```python
from pathlib import Path
from src.predict import get_predictor

predictor = get_predictor("models")
for img_path in Path("test_images").glob("*.jpg"):
    label, conf = predictor.predict(str(img_path), top_k=1)[0]
    print(f"{img_path.name}: {label} ({conf*100:.1f}%)")
```

---

## 🖥️ Web demo

```bash
python -m streamlit run app/streamlit_app.py
```

Mở `http://localhost:8501`, chọn nguồn **Tải ảnh** hoặc **Camera**. App tự dùng ensemble
nếu phát hiện `models/folds/fold_*.pt`; kết quả chỉ hiển thị tên loại trái cây được nhận
diện (không kèm phần trăm tin cậy hay danh sách top-k).

> **Windows:** nếu gặp `streamlit is not recognized`, dùng `python -m streamlit ...`
> hoặc thêm thư mục `Scripts` của Python vào `PATH`:
> ```powershell
> python -c "import sys,os; print(os.path.dirname(sys.executable)+r'\Scripts')"
> ```

### Docker

Image dùng multi-stage build (dependency ở builder, runtime gọn) và chạy bằng user
non-root (`appuser`).

```bash
docker build -t fruit-recognition .
docker run --rm -p 8501:8501 fruit-recognition
```

Mount model từ máy host (nếu muốn dùng model ngoài image):

```bash
docker run --rm -p 8501:8501 -v "$(pwd)/models:/app/models" fruit-recognition
```

---

## 📤 Export ONNX

```bash
python -c "
import torch
from src.model import create_model
from src.utils import load_model_name

model = create_model(5, pretrained=False, freeze_base=False,
                     model_name=load_model_name('models'))
model.load_state_dict(torch.load('models/best_model.pt', map_location='cpu'))
model.eval()

dummy = torch.randn(1, 3, 224, 224)
torch.onnx.export(model, dummy, 'models/fruit_classifier.onnx',
                  input_names=['input'], output_names=['output'],
                  dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}},
                  opset_version=11)
print('Exported to models/fruit_classifier.onnx')
"
```

---

## ⬇️ Tải model có sẵn (không cần train)

Cấu hình nguồn qua CLI hoặc biến môi trường (không hard-code repo/ID):

```bash
pip install huggingface_hub gdown

python scripts/download_model.py --source hf --hf-repo <user>/<repo>

python scripts/download_model.py --source gdrive \
    --gdrive-model-id <best_model_id> --gdrive-class-names-id <class_names_id>

# hoặc dùng biến môi trường (xem .env.example)
# HF_REPO_ID=<user>/<repo> python scripts/download_model.py --source hf
```

Model được lưu vào `models/`. Lưu ý: checkpoint phải được train bằng cùng backbone
(`model.name` trong config) và cùng số lớp thì mới load được.

---

## ⚙️ Tùy chỉnh

Sửa `configs/train_config.yaml` (được `scripts/retrain.py` và `scripts/fast_retrain.py`
đọc qua `src/config.py`):

```yaml
model:
  name: "efficientnet_b0"   # hỗ trợ efficientnet_b0..b7
  pretrained: true
  num_classes: 5
  freeze_base: true
  dropout: 0.3

data:
  data_dir: "data"
  image_size: 224
  batch_size: 32
  num_workers: 4

training:
  phase1:
    epochs: 15
    lr: 1e-3
  phase2:
    epochs: 20
    lr: 1e-5
    unfreeze_last_n_blocks: 8

optimizer:
  betas: [0.9, 0.999]
  eps: 1e-8

scheduler:
  T_0: 5
  T_mult: 2
  eta_min: 1e-6

loss:
  label_smoothing: 0.1

regularization:
  gradient_clipping: 1.0
  mixed_precision: true
  balanced_sampling: true

early_stopping:
  patience: 7
  min_delta: 0.001
  monitor: "val_acc"   # hoặc "val_loss"

evaluation:
  tta: true
```

Augmentation được định nghĩa trong `src/data_preprocessing.py`.

---

## 🔁 Tái lập kết quả

- `set_seed()` cố định seed cho Python/NumPy/PyTorch và seed cả DataLoader worker.
- Mỗi lần train ghi `run_config.json` (hyperparameters + phiên bản Python/torch/numpy)
  và `training_state.pt` (optimizer/scheduler/history) để điều tra hoặc mở rộng resume.
- `best_model.pt` vẫn là `state_dict` thuần để inference/export tương thích.

---

## ✅ Kiểm thử

```bash
python -m pytest -q
```

---

## License

MIT License
