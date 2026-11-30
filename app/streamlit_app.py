"""
Streamlit App — Nhận diện trái cây.
Hỗ trợ: Camera (webcam) hoặc Upload ảnh.

Chạy: python -m streamlit run app/streamlit_app.py
"""
import html
import json
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


# ==================== Cấu hình trang ====================
st.set_page_config(
    page_title="Nhận diện trái cây",
    page_icon="🍎",
    layout="wide",
)

st.markdown(
    """
    <style>
        [data-testid="stHeader"] { background: transparent; }
        #MainMenu, footer { visibility: hidden; }
        .block-container {
            max-width: 1120px;
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }

        /* Hero */
        .hero {
            background: linear-gradient(135deg, #ff7a59 0%, #ffb347 55%, #ffd166 100%);
            border-radius: 22px;
            padding: 30px 34px;
            color: #3a2410;
            box-shadow: 0 18px 40px rgba(255, 122, 89, .22);
            margin-bottom: 26px;
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, .55);
            border-radius: 999px;
            padding: 5px 14px;
            font-size: .82rem;
            font-weight: 700;
            letter-spacing: .02em;
        }
        .hero h1 {
            margin: 14px 0 6px;
            font-size: 2.15rem;
            font-weight: 800;
            line-height: 1.15;
        }
        .hero p {
            margin: 0;
            max-width: 640px;
            font-size: 1rem;
            opacity: .85;
        }
        .hero-chips { margin-top: 18px; display: flex; flex-wrap: wrap; gap: 8px; }
        .hero-chips span {
            background: rgba(255, 255, 255, .55);
            border-radius: 999px;
            padding: 6px 13px;
            font-size: .8rem;
            font-weight: 600;
        }

        /* Result card */
        .result-card {
            border: 1px solid rgba(128, 128, 128, .22);
            border-radius: 18px;
            padding: 18px;
            background: var(--secondary-background-color);
            height: 100%;
        }
        .top-pred {
            background: linear-gradient(135deg, #ff7a59, #ffb347);
            color: #341f0b;
            border-radius: 14px;
            padding: 18px 20px;
        }
        .top-pred-label {
            font-size: .72rem;
            font-weight: 700;
            letter-spacing: .1em;
            text-transform: uppercase;
            opacity: .75;
        }
        .top-pred-name {
            font-size: 1.85rem;
            font-weight: 800;
            line-height: 1.2;
            margin: 2px 0;
            text-transform: capitalize;
        }
        .top-pred-conf { font-size: .9rem; font-weight: 600; opacity: .8; }

        /* Empty state */
        .empty-state {
            border: 1px dashed rgba(128, 128, 128, .35);
            border-radius: 16px;
            padding: 26px 24px;
            text-align: center;
            background: var(--secondary-background-color);
        }
        .empty-state .emoji { font-size: 2.2rem; }
        .empty-state h4 { margin: 8px 0 4px; }
        .empty-state p { margin: 0; opacity: .7; font-size: .92rem; }

        .footer-note {
            text-align: center;
            color: var(--text-color);
            opacity: .45;
            font-size: .82rem;
            padding-top: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_model_meta(model_dir=None):
    """Đọc metadata nhẹ, không import torch để server khởi động nhanh."""
    model_dir = Path(model_dir) if model_dir is not None else project_root / "models"
    n_classes = "—"
    image_size = "—"
    try:
        with open(model_dir / "class_names.json", encoding="utf-8") as f:
            n_classes = len(json.load(f))
    except (OSError, ValueError, TypeError):
        pass
    try:
        with open(model_dir / "preprocess.json", encoding="utf-8") as f:
            image_size = f"{int(json.load(f)['image_size'])}px"
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return n_classes, image_size


@st.cache_resource
def load_predictor(model_dir: str, use_ensemble: bool):
    from src.predict import EnsemblePredictor, FruitPredictor

    if use_ensemble:
        return EnsemblePredictor(model_dir)
    return FruitPredictor(model_dir)


def has_ensemble(model_dir: Path) -> bool:
    return any((Path(model_dir) / "folds").glob("fold_*.pt"))


def build_result_html(results):
    """Tạo HTML cho kết quả dự đoán chính."""
    top_label, top_conf = results[0]

    return (
        '<div class="result-card">'
        '<div class="top-pred">'
        '<div class="top-pred-label">Dự đoán chính</div>'
        f'<div class="top-pred-name">{html.escape(str(top_label))}</div>'
        f'<div class="top-pred-conf">Độ tin cậy {top_conf * 100:.1f}%</div>'
        '</div>'
        '</div>'
    )


def display_results(image, caption="Ảnh đầu vào", model_dir=None, use_ensemble=False):
    """Hiển thị ảnh và kết quả dự đoán (top-3)."""
    col_img, col_result = st.columns([1, 1], gap="large")

    with col_img:
        with st.container(border=True):
            st.image(image, caption=caption, width="stretch")
            st.caption(f"Kích thước ảnh: {image.width} × {image.height} px")

    with col_result:
        try:
            with st.spinner("Đang tải model và phân tích ảnh..."):
                predictor = load_predictor(str(model_dir), use_ensemble)
                results = predictor.predict_from_pil(image, top_k=3)
            st.markdown(
                build_result_html(results),
                unsafe_allow_html=True,
            )
            if len(results) > 1:
                st.caption("Các khả năng khác")
                for label, conf in results[1:]:
                    st.markdown(f"**{html.escape(str(label))}** — {conf * 100:.1f}%")
                    st.progress(min(max(float(conf), 0.0), 1.0))
        except Exception as e:
            st.error(f"Lỗi dự đoán: {e}")
            st.info("Hãy đảm bảo model đã được huấn luyện và có trong thư mục `models/`.")


def empty_state(title, description, emoji="🖼️"):
    st.markdown(
        f"""
        <div class="empty-state">
            <div class="emoji">{emoji}</div>
            <h4>{html.escape(title)}</h4>
            <p>{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==================== Chọn model (sidebar) ====================
candidate_dirs = [
    d
    for d in (project_root / "models", project_root / "models_clean")
    if (d / "best_model.pt").exists() or has_ensemble(d)
]
if not candidate_dirs:
    candidate_dirs = [project_root / "models"]

selected_model_dir = st.sidebar.selectbox(
    "Model",
    candidate_dirs,
    format_func=lambda p: p.name,
)

ensemble_available = has_ensemble(selected_model_dir)
if ensemble_available:
    mode = st.sidebar.radio(
        "Chế độ dự đoán", ["Single model", "Ensemble (K-fold)"]
    )
    use_ensemble = mode.startswith("Ensemble")
else:
    use_ensemble = False
    st.sidebar.caption("Chưa có model K-fold trong thư mục này.")

# ==================== Metadata model ====================
n_classes, image_size = load_model_meta(selected_model_dir)
model_ready = (selected_model_dir / "best_model.pt").exists() or ensemble_available

# ==================== Hero ====================
st.markdown(
    f"""
    <div class="hero">
        <span class="hero-badge">🍎 Fruit Recognition</span>
        <h1>Nhận diện trái cây</h1>
        <p>Chụp hoặc tải ảnh lên — model MobileNetV3-Large sẽ dự đoán loại trái cây
        kèm độ tin cậy chỉ trong vài giây.</p>
        <div class="hero-chips">
            <span>⚡ MobileNetV3-Large</span>
            <span>🎯 {n_classes} lớp</span>
            <span>🖼️ {image_size}</span>
            <span>🧠 PyTorch</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


if not model_ready:
    st.warning(
        f"Chưa tìm thấy model trong thư mục `{selected_model_dir.name}/`."
    )


# ==================== Tabs: Camera | Upload ====================
tab_camera, tab_upload = st.tabs(["📷 Camera", "🖼️ Tải ảnh lên"])

with tab_camera:
    st.markdown("#### Chụp ảnh từ webcam")
    camera_input = st.camera_input(
        "Chụp ảnh trái cây",
        help="Nhấn nút để bật camera, sau đó chụp ảnh trái cây.",
    )

    if camera_input is not None:
        display_results(
            Image.open(camera_input).convert("RGB"),
            caption="Ảnh từ camera",
            model_dir=selected_model_dir,
            use_ensemble=use_ensemble,
        )
    else:
        empty_state(
            "Chưa có ảnh",
            "Nhấn nút phía trên để bật webcam và chụp ảnh trái cây.",
            emoji="📷",
        )

with tab_upload:
    st.markdown("#### Tải ảnh từ thiết bị")
    uploaded_file = st.file_uploader(
        "Chọn ảnh trái cây",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Hỗ trợ JPG, PNG, BMP, WEBP.",
    )

    if uploaded_file is not None:
        display_results(
            Image.open(uploaded_file).convert("RGB"),
            caption=uploaded_file.name,
            model_dir=selected_model_dir,
            use_ensemble=use_ensemble,
        )
    else:
        empty_state(
            "Kéo thả hoặc chọn ảnh",
            "Ảnh rõ nét, có một loại trái cây sẽ cho kết quả tốt nhất. "
            "Hỗ trợ JPG, PNG, BMP, WEBP.",
            emoji="🍇",
        )


# ==================== Footer ====================
st.markdown(
    '<div class="footer-note">'
    "Fruit Recognition · Transfer Learning với MobileNetV3-Large · PyTorch"
    "</div>",
    unsafe_allow_html=True,
)
