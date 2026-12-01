# Fruit Recognition - Nhận diện trái cây

Ứng dụng nhận diện trái cây bằng học sâu với **MobileNetV3-Large**, PyTorch và giao diện **Streamlit**. Dự án hỗ trợ huấn luyện, đánh giá, K-fold ensemble, dự đoán CLI và demo webcam/tải ảnh.

Các lớp mặc định:

`apple`, `banana`, `mango`, `orange`, `watermelon`

## Tính năng

- Fine-tuning MobileNetV3-Large với pretrained ImageNet
- Huấn luyện 2 giai đoạn: đóng băng backbone rồi mở block để fine-tune
- AMP, label smoothing, balanced sampler và early stopping
- Test-Time Augmentation (TTA)
- Stratified K-fold và ensemble xác suất
- Demo Streamlit hỗ trợ camera và tải ảnh
- Dữ liệu Kaggle hoặc script import Fruits-360

## Yêu cầu

- Python 3.10 trở lên
- PyTorch và torchvision tương thích
- GPU NVIDIA không bắt buộc; có thể huấn luyện và chạy dự đoán trên CPU

## Cài đặt

Trên Windows PowerShell:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision
pip install -r requirements.txt
```

Trên Linux/macOS:

```bash
python -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install torch torchvision
pip install -r requirements.txt
```

Nếu cần công cụ phát triển và chạy test:

```bash
pip install -r requirements-dev.txt
```

Kiểm tra môi trường:

```bash
python -c "import torch, torchvision; print(torch.__version__); print(torch.cuda.is_available())"
```

## Cấu trúc dữ liệu

`src/train.py` yêu cầu dữ liệu theo định dạng `ImageFolder`, với tên lớp giống nhau ở cả 3 split:

```text
data/
├── train/
│   ├── apple/
│   ├── banana/
│   ├── mango/
│   ├── orange/
│   └── watermelon/
├── val/
│   ├── apple/
│   ├── banana/
│   ├── mango/
│   ├── orange/
│   └── watermelon/
└── test/
    ├── apple/
    ├── banana/
    ├── mango/
    ├── orange/
    └── watermelon/
```

Thư mục `data/` chưa được cung cấp trong bản mã nguồn. Có thể tải bằng Kaggle hoặc chuẩn bị dữ liệu thủ công.

### Tải dữ liệu Kaggle

```bash
python src/download_data.py
```

Script sử dụng `kritikseth/fruit-and-vegetable-image-recognition` và kagglehub. Kaggle có thể yêu cầu đăng nhập qua trình duyệt. Script sẽ tạo/sắp xếp dữ liệu thành `data/train`, `data/val` và `data/test`.

### Import Fruits-360

```bash
# Tự tải và import
python scripts/import_fruits360.py --download --out-dir data_fruits360

# Import từ thư mục đã giải nén
python scripts/import_fruits360.py --source "C:/duong-dan/fruits-360" --out-dir data_fruits360

# Chỉ xem thống kê
python scripts/import_fruits360.py --source "C:/duong-dan/fruits-360" --dry-run
```

## Huấn luyện

### Huấn luyện đầy đủ

```bash
python scripts/retrain.py
```

Hoặc nạp cấu hình từ YAML:

```bash
python scripts/retrain.py --config configs/train_config.yaml
```

Thư mục đầu ra mặc định:

```text
models/
├── best_model.pt
├── class_names.json
├── preprocess.json
├── run_config.json
├── training_state.pt
├── training_history.json
├── training_history.png
├── tta_results.txt
├── classification_report.txt
└── confusion_matrix.png
```

`best_model.pt` chứa `state_dict` của model. `training_state.pt` lưu trạng thái phục vụ kiểm tra hoặc mở rộng; `run_config.json` ghi tham số và thông tin môi trường.

### Huấn luyện nhanh

```bash
python scripts/fast_retrain.py
```

Các tùy chọn thường dùng:

```bash
python scripts/fast_retrain.py --data-dir data_fruits360 --model-dir models_fruits360
python scripts/fast_retrain.py --config configs/train_config.yaml --epochs-phase1 10 --epochs-phase2 10 --num-workers 2
python scripts/fast_retrain.py --tta
```

Chạy đầy đủ:

```bash
python scripts/retrain.py --data-dir data --model-dir models
```

## Cấu hình huấn luyện

[configs/train_config.yaml](configs/train_config.yaml) điều khiển:

- Kiến trúc và dropout
- Kích thước ảnh, batch size, số DataLoader worker
- Số epoch và learning rate cho từng phase
- AdamW, Cosine Annealing Warm Restarts
- Label smoothing và gradient clipping
- AMP, balanced sampling
- Early stopping và TTA

Ví dụ cấu hình mặc định:

```yaml
model:
  name: "mobilenet_v3_large"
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

regularization:
  gradient_clipping: 1.0
  mixed_precision: true
  balanced_sampling: true

early_stopping:
  patience: 7
  min_delta: 0.001
  monitor: "val_acc"

evaluation:
  tta: true
```

## Đánh giá

Trên dữ liệu mặc định:

```bash
python src/evaluate.py
```

Hoặc đánh giá một thư mục dữ liệu/model cụ thể:

```bash
python -c "from src.evaluate import evaluate_model; evaluate_model(data_dir='data', model_dir='models')"
```

Lệnh đánh giá tạo:

- Accuracy trên tập test
- Precision, recall và F1 theo từng lớp
- `classification_report.txt`
- `confusion_matrix.png`

Một ví dụ report đã có trong thư mục `models/` hiện tại ghi test accuracy 95.92% trên 49 ảnh; kết quả này phụ thuộc vào bộ dữ liệu và phiên huấn luyện được sử dụng.

## K-fold và ensemble

```bash
python -m src.cross_validation --folds 5 --data-dir data --model-dir models
```

Tập `train` và `val` được gộp và chia bằng stratified K-fold. Mỗi fold lưu checkpoint tại:

```text
models/folds/fold_1.pt
...
models/folds/fold_5.pt
```

Kết quả ensemble được ghi vào `kfold_results.json` và `kfold_results.txt`.

## Dự đoán bằng CLI

```bash
python src/predict.py path/to/fruit.jpg
python src/predict.py path/to/fruit.jpg models --top-k 5
python src/predict.py path/to/fruit.jpg models --ensemble
```

Sử dụng trong Python:

```python
from src.predict import get_predictor

predictor = get_predictor("models")
for label, confidence in predictor.predict("path/to/fruit.jpg", top_k=5):
    print(f"{label}: {confidence * 100:.1f}%")
```

## Chạy ứng dụng Streamlit

```bash
python -m streamlit run app/streamlit_app.py
```

Mở `http://localhost:8501`.

Ứng dụng có:

- Tab camera và tải ảnh
- Chọn thư mục model
- Chế độ single hoặc ensemble nếu tồn tại model K-fold
- Kết quả top-3 và độ tin cậy

## Docker

Build và chạy:

```bash
docker build -t fruit-recognition .
docker run --rm -p 8501:8501 fruit-recognition
```

Mount model từ máy host:

```bash
docker run --rm -p 8501:8501 -v "${PWD}/models:/app/models" fruit-recognition
```

## Tải model có sẵn

Script hỗ trợ Hugging Face Hub và Google Drive:

```bash
pip install huggingface_hub gdown

python scripts/download_model.py --source hf --hf-repo <user>/<repo>

python scripts/download_model.py --source gdrive \
  --gdrive-model-id <id> \
  --gdrive-class-names-id <id>
```

Hoặc đặt biến môi trường trong [.env.example](.env.example):

```text
HF_REPO_ID=
GDRIVE_MODEL_ID=
GDRIVE_CLASS_NAMES_ID=
```

Checkpoint tải về phải tương thích với MobileNetV3-Large và danh sách lớp hiện tại.

## Export ONNX

```bash
python -c "import torch; from src.model import create_model; m=create_model(5, pretrained=False, freeze_base=False); m.load_state_dict(torch.load('models/best_model.pt', map_location='cpu', weights_only=True)); m.eval(); torch.onnx.export(m, torch.randn(1,3,224,224), 'models/fruit_classifier.onnx', input_names=['input'], output_names=['output'], dynamic_axes={'input':{0:'batch'}, 'output':{0:'batch'}}, opset_version=11)"
```

## Kiểm thử

```bash
python -m pytest -q
```

## Cấu trúc dự án

```text
.
├── app/streamlit_app.py
├── configs/train_config.yaml
├── models/
├── notebooks/
├── scripts/
│   ├── retrain.py
│   ├── fast_retrain.py
│   ├── import_fruits360.py
│   ├── make_clean_split.py
│   ├── find_mislabeled.py
│   └── download_model.py
├── src/
│   ├── config.py
│   ├── data_preprocessing.py
│   ├── cross_validation.py
│   ├── evaluate.py
│   ├── model.py
│   ├── predict.py
│   ├── train.py
│   └── utils.py
└── tests/
```
