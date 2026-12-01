"""
Streamlit App — Nhận diện trái cây.
Chạy: python -m streamlit run app/streamlit_app.py
"""
import base64
import html
import io
import sys
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

CONFIDENCE_THRESHOLD = 0.60
IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]
CLASS_NAMES_VI = {
    "apple": "Táo",
    "banana": "Chuối",
    "mango": "Xoài",
    "orange": "Cam",
    "watermelon": "Dưa hấu",
}


st.set_page_config(
    page_title="Nhận diện trái cây",
    layout="wide",
)


@st.cache_resource
def load_predictor(model_dir: str, use_ensemble: bool):
    from src.predict import EnsemblePredictor, FruitPredictor

    if use_ensemble:
        return EnsemblePredictor(model_dir)
    return FruitPredictor(model_dir)


def has_ensemble(model_dir: Path) -> bool:
    return any((Path(model_dir) / "folds").glob("fold_*.pt"))


def default_model_dir() -> Path:
    candidates = [
        d
        for d in (project_root / "models", project_root / "models_clean")
        if (d / "best_model.pt").exists() or has_ensemble(d)
    ]
    return candidates[0] if candidates else project_root / "models"


def display_name(label) -> str:
    key = str(label)
    return CLASS_NAMES_VI.get(key.lower(), key)


def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=Inter:wght@400;500;600;700&display=swap');

        :root {
            --fc-green: #2f5d3a;
            --fc-green-strong: #23462c;
            --fc-accent: #b9612f;
            --fc-bg: #f8f5ee;
            --fc-surface: #fffcf6;
            --fc-surface-2: #f1ece1;
            --fc-border: #ddd7c9;
            --fc-text: #23251f;
            --fc-muted: #6b6f62;
            --fc-bar: #a8bfaa;
            --fc-radius: 10px;
        }

        .stApp,
        .stApp p,
        .stApp li,
        .stApp label,
        .stApp [data-testid="stMarkdownContainer"],
        .stApp [data-testid="stWidgetLabel"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }
        .stApp h1,
        .stApp h2,
        .stApp h3,
        .app-title,
        .result-name {
            font-family: 'Fraunces', Georgia, 'Times New Roman', serif;
            letter-spacing: -0.015em;
        }
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        #MainMenu,
        footer {
            display: none !important;
        }
        .block-container {
            max-width: 960px;
            padding: 2.5rem 1.5rem 3rem;
        }
        @media (max-width: 720px) {
            .block-container { padding: 1.25rem 1rem 2rem; }
        }

        .app-head {
            margin-bottom: 24px;
        }
        .app-title {
            margin: 0;
            font-size: 1.5rem;
            font-weight: 600;
            line-height: 1.2;
            color: var(--fc-text);
        }
        .app-sub {
            margin: 8px 0 0;
            font-size: .95rem;
            color: var(--fc-muted);
        }

        .panel-label {
            margin: 0 0 8px;
            font-size: .8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: .06em;
            color: var(--fc-muted);
        }

        [data-testid="stFileUploaderDropzone"] {
            min-height: 300px;
            display: flex !important;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 16px;
            border: 1px dashed var(--fc-border);
            border-radius: var(--fc-radius);
            background: var(--fc-surface);
            padding: 24px;
            transition: border-color 160ms ease, background-color 160ms ease;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--fc-green);
            background: var(--fc-surface-2);
        }
        [data-testid="stFileUploaderDropzone"]::before {
            content: "Kéo thả ảnh vào đây hoặc bấm để chọn";
            font-size: .95rem;
            font-weight: 500;
            color: var(--fc-muted);
            text-align: center;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] {
            display: none !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            position: relative;
            min-width: 132px;
            color: transparent !important;
            border: 1px solid var(--fc-green);
            border-radius: 8px;
            background: var(--fc-green);
        }
        [data-testid="stFileUploaderDropzone"] button::after {
            content: "Chọn ảnh";
            position: absolute;
            inset: 0;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #ffffff;
            font-weight: 600;
        }
        [data-testid="stFileUploaderDropzone"] button:focus-visible {
            outline: 2px solid var(--fc-accent);
            outline-offset: 2px;
        }
        [data-testid="stFileUploaderDropzone"] button svg {
            display: none;
        }

        [data-testid="stCameraInput"] video,
        [data-testid="stCameraInput"] img,
        [data-testid="stImage"] img {
            border-radius: 8px;
        }

        .result-card {
            min-height: 300px;
            border: 1px solid var(--fc-border);
            border-radius: var(--fc-radius);
            background: var(--fc-surface);
            padding: 24px;
        }
        .result-eyebrow {
            text-transform: uppercase;
            letter-spacing: .08em;
            font-size: 11px;
            font-weight: 600;
            color: var(--fc-muted);
        }
        .result-top {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 16px;
            margin: 8px 0 4px;
        }
        .result-name {
            font-size: clamp(1.9rem, 4vw, 2.4rem);
            font-weight: 600;
            line-height: 1.05;
            color: var(--fc-text);
        }
        .result-conf {
            font-size: 1.4rem;
            font-weight: 600;
            color: var(--fc-green);
            white-space: nowrap;
        }
        .result-conf span {
            margin-left: 6px;
            font-size: .8rem;
            font-weight: 500;
            color: var(--fc-muted);
        }
        .result-note {
            margin: 16px 0 0;
            padding: 8px 12px;
            border: 1px solid var(--fc-border);
            border-radius: 8px;
            background: var(--fc-surface-2);
            color: var(--fc-muted);
            font-size: .85rem;
            line-height: 1.5;
        }

        .bars {
            display: flex;
            flex-direction: column;
            gap: 16px;
            margin-top: 24px;
        }
        .bar-row { display: flex; flex-direction: column; gap: 8px; }
        .bar-meta { display: flex; align-items: baseline; gap: 8px; }
        .bar-label { font-weight: 600; }
        .bar-pct {
            margin-left: auto;
            color: var(--fc-muted);
            font-size: .85rem;
            font-variant-numeric: tabular-nums;
        }
        .bar-track {
            height: 8px;
            border-radius: 4px;
            background: var(--fc-surface-2);
            overflow: hidden;
        }
        .bar-fill {
            display: block;
            height: 100%;
            border-radius: 4px;
            background: var(--fc-bar);
            transition: width 180ms ease;
        }
        .bar-fill.top { background: var(--fc-green); }

        .empty-card {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            min-height: 300px;
            padding: 24px;
            border: 1px dashed var(--fc-border);
            border-radius: var(--fc-radius);
            background: var(--fc-surface);
            text-align: center;
        }
        .empty-card strong {
            font-size: .95rem;
            color: var(--fc-text);
        }
        .empty-card p {
            margin: 8px 0 0;
            max-width: 320px;
            color: var(--fc-muted);
            font-size: .9rem;
            line-height: 1.5;
        }

        .msg {
            padding: 16px 20px;
            border: 1px solid var(--fc-border);
            border-radius: var(--fc-radius);
            background: var(--fc-surface);
            color: var(--fc-muted);
            font-size: .9rem;
        }

        [data-testid="stExpander"] {
            border: 1px solid var(--fc-border);
            border-radius: var(--fc-radius);
            background: var(--fc-surface);
            overflow: hidden;
        }
        [data-testid="stExpander"] summary { font-weight: 600; }
        [data-testid="stExpander"] summary:hover { color: var(--fc-green); }
        [data-testid="stAlert"] {
            border: 1px solid var(--fc-border);
            border-radius: var(--fc-radius);
        }
        [data-testid="stCode"] {
            border: 1px solid var(--fc-border);
            border-radius: var(--fc-radius);
        }

        @media (prefers-reduced-motion: reduce) {
            .stApp *,
            .stApp *::before,
            .stApp *::after {
                transition: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def build_result_card(results) -> str:
    results = sorted(results, key=lambda item: float(item[1]), reverse=True)
    top_label, top_conf = results[0]
    name = display_name(top_label)
    pct = max(0.0, min(float(top_conf), 1.0)) * 100

    note = ""
    if float(top_conf) < CONFIDENCE_THRESHOLD:
        note = (
            '<div class="result-note">'
            "Chưa chắc chắn, thử chụp lại với ánh sáng tốt và nền đơn giản"
            "</div>"
        )

    rows = []
    for index, (label, conf) in enumerate(results):
        label_name = display_name(label)
        value = max(0.0, min(float(conf), 1.0)) * 100
        fill_class = "bar-fill top" if index == 0 else "bar-fill"
        rows.append(
            '<div class="bar-row">'
            '<div class="bar-meta">'
            f'<span class="bar-label">{html.escape(label_name)}</span>'
            f'<span class="bar-pct">{value:.1f}%</span>'
            "</div>"
            '<div class="bar-track">'
            f'<span class="{fill_class}" style="width: {value:.2f}%"></span>'
            "</div>"
            "</div>"
        )

    return (
        '<div class="result-card">'
        '<div class="result-eyebrow">Kết quả nhận diện</div>'
        '<div class="result-top">'
        f'<div class="result-name">{html.escape(name)}</div>'
        f'<div class="result-conf">{pct:.1f}%<span>tin cậy</span></div>'
        "</div>"
        f"{note}"
        '<div class="bars">' + "".join(rows) + "</div>"
        "</div>"
    )


def render_empty(title: str, description: str) -> None:
    st.markdown(
        '<div class="empty-card">'
        f"<strong>{html.escape(title)}</strong>"
        f"<p>{html.escape(description)}</p>"
        "</div>",
        unsafe_allow_html=True,
    )


def render_short_message(message: str) -> None:
    st.markdown(
        f'<div class="msg">{html.escape(message)}</div>',
        unsafe_allow_html=True,
    )


def image_source_control() -> str:
    options = ["Tải ảnh", "Camera"]
    if hasattr(st, "segmented_control"):
        value = st.segmented_control(
            "Nguồn ảnh",
            options,
            default=options[0],
            key="image_source",
            label_visibility="collapsed",
        )
    else:
        value = st.radio(
            "Nguồn ảnh",
            options,
            horizontal=True,
            key="image_source_radio",
            label_visibility="collapsed",
        )
    return value or options[0]


def open_image(source) -> Image.Image | None:
    try:
        return Image.open(source).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def image_data_uri(image: Image.Image, max_size: int = 900) -> str:
    preview = image.copy()
    preview.thumbnail((max_size, max_size))
    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def inject_preview_css(image: Image.Image) -> None:
    uri = image_data_uri(image)
    st.markdown(
        f"""
        <style>
        [data-testid="stFileUploaderDropzone"] {{
            position: relative;
            padding-bottom: 56px;
            background-image: url("{uri}");
            background-repeat: no-repeat;
            background-position: center;
            background-size: contain;
        }}
        [data-testid="stFileUploaderDropzone"]::before {{ content: none !important; }}
        [data-testid="stFileUploaderFile"] {{ display: none !important; }}
        [data-testid="stFileUploaderDropzone"] button {{
            position: absolute;
            bottom: 16px;
            left: 50%;
            transform: translateX(-50%);
            z-index: 2;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_missing_model() -> None:
    st.warning("Chưa nạp được mô hình", icon=":material/warning:")


inject_css()

model_dir = default_model_dir()
use_ensemble = False
model_ready = (model_dir / "best_model.pt").exists() or has_ensemble(model_dir)

st.markdown(
    '<div class="app-head">'
    '<h1 class="app-title">Nhận diện trái cây</h1>'
    '<p class="app-sub">Tải ảnh lên để nhận diện loại trái cây</p>'
    "</div>",
    unsafe_allow_html=True,
)

if not model_ready:
    render_missing_model()

source = image_source_control()
preview_image = None

col_input, col_result = st.columns([1, 1], gap="large")

with col_input:
    st.markdown('<div class="panel-label">Thêm ảnh</div>', unsafe_allow_html=True)

    if source == "Camera":
        raw_input = st.camera_input(
            "Chụp ảnh trái cây",
            label_visibility="collapsed",
        )
        image = open_image(raw_input) if raw_input is not None else None
    else:
        raw_input = st.file_uploader(
            "Tải ảnh trái cây",
            type=IMAGE_TYPES,
            accept_multiple_files=False,
            label_visibility="collapsed",
        )
        image = open_image(raw_input) if raw_input is not None else None
        if image is not None:
            preview_image = image

with col_result:
    st.markdown('<div class="panel-label">Kết quả</div>', unsafe_allow_html=True)

    if raw_input is None:
        render_empty("Chưa có ảnh", "Thêm ảnh để xem kết quả nhận diện.")
    elif image is None:
        render_short_message("Không đọc được ảnh. Vui lòng chọn ảnh khác.")
    elif not model_ready:
        render_empty("Chưa nạp được mô hình", "Cần mô hình để nhận diện ảnh.")
    else:
        try:
            with st.spinner("Đang nhận diện..."):
                predictor = load_predictor(str(model_dir), use_ensemble)
                results = predictor.predict_from_pil(image, top_k=5)
        except Exception:
            render_short_message("Không thể nhận diện ảnh này. Vui lòng thử ảnh khác.")
        else:
            if not results:
                render_short_message("Không nhận được kết quả từ mô hình.")
            else:
                st.markdown(build_result_card(results), unsafe_allow_html=True)

if preview_image is not None:
    inject_preview_css(preview_image)
