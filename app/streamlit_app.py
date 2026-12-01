"""
Streamlit App — Nhận diện trái cây.
Chạy: python -m streamlit run app/streamlit_app.py
"""
import html
import json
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


def inject_css(dark_mode: bool) -> None:
    """Khai báo biến màu theo theme và CSS bổ sung cho toàn ứng dụng."""
    if dark_mode:
        palette = {
            "green": "#9ac7a3",
            "green_strong": "#b9dcc0",
            "green_soft": "#26382b",
            "on_green": "#122015",
            "accent": "#e2a27c",
            "accent_soft": "#3a2a21",
            "bg": "#141612",
            "surface": "#1c1f19",
            "surface_2": "#262b23",
            "border": "#343a30",
            "text": "#e9e9df",
            "muted": "#a4aa9c",
            "bar": "#4e6b54",
            "sidebar": "#181b16",
        }
    else:
        palette = {
            "green": "#2f5d3a",
            "green_strong": "#23462c",
            "green_soft": "#e4ece3",
            "on_green": "#ffffff",
            "accent": "#b9612f",
            "accent_soft": "#f4e6da",
            "bg": "#f8f5ee",
            "surface": "#fffcf6",
            "surface_2": "#f1ece1",
            "border": "#ddd7c9",
            "text": "#23251f",
            "muted": "#6b6f62",
            "bar": "#a8bfaa",
            "sidebar": "#f3efe5",
        }

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=Inter:wght@400;500;600;700&display=swap');

        :root, .stApp {{
            --fc-green: {palette["green"]};
            --fc-green-strong: {palette["green_strong"]};
            --fc-green-soft: {palette["green_soft"]};
            --fc-on-green: {palette["on_green"]};
            --fc-accent: {palette["accent"]};
            --fc-accent-soft: {palette["accent_soft"]};
            --fc-bg: {palette["bg"]};
            --fc-surface: {palette["surface"]};
            --fc-surface-2: {palette["surface_2"]};
            --fc-border: {palette["border"]};
            --fc-text: {palette["text"]};
            --fc-muted: {palette["muted"]};
            --fc-bar: {palette["bar"]};
            --fc-sidebar: {palette["sidebar"]};
            --fc-radius: 10px;

            --primary-color: {palette["green"]};
            --background-color: {palette["bg"]};
            --secondary-background-color: {palette["surface"]};
            --text-color: {palette["text"]};
            color-scheme: {"dark" if dark_mode else "light"};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <style>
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
        .stApp h4,
        .app-head h1,
        .result-name,
        .side-title,
        .doc-title {
            font-family: 'Fraunces', Georgia, 'Times New Roman', serif;
            letter-spacing: -0.015em;
        }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stToolbar"] { right: 1rem; }
        #MainMenu, footer { visibility: hidden; }
        .block-container {
            max-width: 1080px;
            padding: 2rem 2rem 3rem;
        }
        @media (max-width: 720px) {
            .block-container { padding: 1rem 1rem 2rem; }
        }
        .app-head {
            padding-bottom: 24px;
            margin-bottom: 24px;
            border-bottom: 1px solid var(--fc-border);
        }
        .app-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            text-transform: uppercase;
            letter-spacing: .08em;
            font-size: 12px;
            font-weight: 600;
            color: var(--fc-muted);
        }
        .app-mark {
            width: 8px;
            height: 8px;
            border-radius: 2px;
            background: var(--fc-accent);
            display: inline-block;
        }
        .app-head h1 {
            margin: 12px 0 8px;
            font-size: clamp(2rem, 4vw, 2.75rem);
            font-weight: 600;
            line-height: 1.05;
            color: var(--fc-text);
        }
        .app-head p {
            margin: 0;
            max-width: 640px;
            line-height: 1.6;
            color: var(--fc-muted);
        }
        .section-head { margin: 0 0 16px; }
        .section-head h2 { margin: 0 0 8px; font-size: 1.75rem; }
        .section-head p { margin: 0; color: var(--fc-muted); line-height: 1.6; }
        .section-head code, .app-head code {
            font-size: .85em;
            background: var(--fc-surface-2);
            border: 1px solid var(--fc-border);
            border-radius: 6px;
            padding: 1px 6px;
        }
        .doc-title {
            margin: 24px 0 8px;
            font-size: 1.25rem;
            font-weight: 600;
            color: var(--fc-text);
        }

        [data-testid="stSidebar"] {
            background: var(--fc-sidebar);
            border-right: 1px solid var(--fc-border);
        }
        [data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
        .side-brand {
            display: flex;
            align-items: center;
            gap: 8px;
            margin-bottom: 24px;
        }
        .side-brand strong { display: block; font-size: .95rem; line-height: 1.3; }
        .side-brand span { display: block; font-size: .75rem; color: var(--fc-muted); }
        .side-title {
            margin: 0 0 8px;
            font-size: 1.25rem;
            font-weight: 600;
        }
        .meta-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin: 16px 0;
        }
        .meta-chip {
            display: inline-block;
            padding: 4px 8px;
            border: 1px solid var(--fc-border);
            border-radius: 8px;
            background: var(--fc-surface);
            color: var(--fc-muted);
            font-size: .72rem;
            font-weight: 500;
        }

        .result-head {
            border: 1px solid var(--fc-border);
            border-left: 4px solid var(--fc-green);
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
        .result-name {
            margin: 8px 0 4px;
            font-size: clamp(2rem, 4vw, 2.5rem);
            font-weight: 600;
            line-height: 1.05;
            color: var(--fc-text);
        }
        .result-key {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: .78rem;
            color: var(--fc-muted);
        }
        .result-conf {
            display: flex;
            align-items: baseline;
            gap: 8px;
            margin-top: 16px;
        }
        .result-conf strong {
            font-size: 1.5rem;
            color: var(--fc-green);
        }
        .result-conf span { color: var(--fc-muted); font-size: .875rem; }

        .bars {
            display: flex;
            flex-direction: column;
            gap: 16px;
            margin-top: 8px;
        }
        .bar-row { display: flex; flex-direction: column; gap: 8px; }
        .bar-meta { display: flex; align-items: baseline; gap: 8px; }
        .bar-label { font-weight: 600; }
        .bar-key {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: .7rem;
            color: var(--fc-muted);
        }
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

        .empty-state {
            display: flex;
            align-items: flex-start;
            gap: 16px;
            padding: 24px;
            border: 1px dashed var(--fc-border);
            border-radius: var(--fc-radius);
            background: var(--fc-surface);
        }
        .empty-state svg { flex: none; color: var(--fc-green); }
        .empty-state strong { display: block; margin-bottom: 4px; }
        .empty-state p {
            margin: 0;
            max-width: 520px;
            color: var(--fc-muted);
            font-size: .9rem;
            line-height: 1.5;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            border-bottom: 1px solid var(--fc-border);
        }
        .stTabs [data-baseweb="tab"] {
            padding: 8px 4px;
            color: var(--fc-muted);
            font-weight: 600;
            transition: color 160ms ease, border-color 160ms ease;
        }
        .stTabs [data-baseweb="tab"]:hover { color: var(--fc-green); }
        .stTabs [aria-selected="true"] {
            color: var(--fc-green);
            border-bottom: 2px solid var(--fc-green);
        }

        [data-testid="stExpander"] {
            border: 1px solid var(--fc-border);
            border-radius: var(--fc-radius);
            background: var(--fc-surface);
            overflow: hidden;
        }
        [data-testid="stExpander"] summary { font-weight: 600; }
        [data-testid="stExpander"] summary:hover { color: var(--fc-green); }
        [data-testid="stExpander"] summary:focus-visible {
            outline: 2px solid var(--fc-accent);
            outline-offset: -2px;
        }

        .stButton > button,
        .stDownloadButton > button {
            border: 1px solid var(--fc-border);
            border-radius: 8px;
            background: var(--fc-surface);
            color: var(--fc-text);
            font-weight: 600;
            transition: border-color 160ms ease, background-color 160ms ease, color 160ms ease;
        }
        .stButton > button:hover,
        .stDownloadButton > button:hover {
            border-color: var(--fc-green);
            color: var(--fc-green);
        }
        .stButton > button:focus-visible,
        .stDownloadButton > button:focus-visible {
            outline: 2px solid var(--fc-accent);
            outline-offset: 2px;
        }
        .stButton > button[kind="primary"] {
            background: var(--fc-green);
            border-color: var(--fc-green);
            color: var(--fc-on-green);
        }
        .stButton > button[kind="primary"]:hover {
            background: var(--fc-green-strong);
            border-color: var(--fc-green-strong);
            color: var(--fc-on-green);
        }

        [data-testid="stFileUploaderDropzone"] {
            border: 1px dashed var(--fc-border);
            border-radius: var(--fc-radius);
            background: var(--fc-surface);
            padding: 16px;
            transition: border-color 160ms ease, background-color 160ms ease;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--fc-green);
            background: var(--fc-surface-2);
        }
        [data-testid="stFileUploaderDropzone"] button:focus-visible {
            outline: 2px solid var(--fc-accent);
            outline-offset: 2px;
        }
        [data-testid="stCameraInput"] video,
        [data-testid="stCameraInput"] img,
        [data-testid="stImage"] img {
            border-radius: 8px;
        }

        [data-baseweb="select"] > div {
            border-radius: 8px;
            border-color: var(--fc-border);
            background: var(--fc-surface);
            transition: border-color 160ms ease;
        }
        [data-baseweb="select"] > div:hover { border-color: var(--fc-green); }
        [data-baseweb="radio"] label { cursor: pointer; }

        [data-testid="stAlert"] {
            border: 1px solid var(--fc-border);
            border-radius: var(--fc-radius);
        }
        [data-testid="stCode"] {
            border: 1px solid var(--fc-border);
            border-radius: var(--fc-radius);
        }

        a {
            color: var(--fc-green);
            text-decoration-color: var(--fc-accent);
            transition: color 160ms ease;
        }
        a:hover { color: var(--fc-accent); }
        a:focus-visible {
            outline: 2px solid var(--fc-accent);
            outline-offset: 2px;
        }

        .app-foot {
            margin-top: 32px;
            padding-top: 16px;
            border-top: 1px solid var(--fc-border);
            color: var(--fc-muted);
            font-size: .78rem;
        }

        @media (prefers-reduced-motion: reduce) {
            .stApp *,
            .stApp *::before,
            .stApp *::after {
                transition: none !important;
                scroll-behavior: auto !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_predictor(model_dir: str, use_ensemble: bool):
    from src.predict import EnsemblePredictor, FruitPredictor

    if use_ensemble:
        return EnsemblePredictor(model_dir)
    return FruitPredictor(model_dir)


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


def has_ensemble(model_dir: Path) -> bool:
    return any((Path(model_dir) / "folds").glob("fold_*.pt"))


def display_name(label) -> str:
    key = str(label)
    return CLASS_NAMES_VI.get(key.lower(), key)


def build_result_html(results) -> str:
    top_label, top_conf = results[0]
    name = display_name(top_label)
    key = str(top_label)
    key_html = f'<div class="result-key">{html.escape(key)}</div>' if name != key else ""

    return (
        '<div class="result-head">'
        '<div class="result-eyebrow">Lớp dự đoán</div>'
        f'<div class="result-name">{html.escape(name)}</div>'
        f"{key_html}"
        '<div class="result-conf">'
        f"<strong>{float(top_conf) * 100:.1f}%</strong>"
        "<span>độ tin cậy</span>"
        "</div>"
        "</div>"
    )


def build_bars_html(results) -> str:
    rows = []
    for index, (label, conf) in enumerate(results):
        name = display_name(label)
        key = str(label)
        pct = max(0.0, min(float(conf), 1.0)) * 100
        key_html = f'<span class="bar-key">{html.escape(key)}</span>' if name != key else ""
        fill_class = "bar-fill top" if index == 0 else "bar-fill"
        rows.append(
            '<div class="bar-row">'
            '<div class="bar-meta">'
            f'<span class="bar-label">{html.escape(name)}</span>'
            f"{key_html}"
            f'<span class="bar-pct">{pct:.1f}%</span>'
            "</div>"
            '<div class="bar-track">'
            f'<span class="{fill_class}" style="width: {pct:.2f}%"></span>'
            "</div>"
            "</div>"
        )
    return '<div class="bars">' + "".join(rows) + "</div>"


def empty_state(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="empty-state">
            <svg viewBox="0 0 24 24" width="24" height="24" fill="none"
                 stroke="currentColor" stroke-width="1.5" stroke-linecap="round"
                 stroke-linejoin="round" aria-hidden="true">
                <rect x="3" y="4" width="18" height="16" rx="2"></rect>
                <circle cx="8.5" cy="9" r="1.5"></circle>
                <path d="m21 15-5-5L5 20"></path>
            </svg>
            <div>
                <strong>{html.escape(title)}</strong>
                <p>{html.escape(description)}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_missing_model(model_dir: Path) -> None:
    st.error(
        f"Chưa tìm thấy checkpoint trong `{model_dir.name}/`. "
        "Cần có `best_model.pt` hoặc thư mục `folds/fold_*.pt`.",
        icon=":material/error:",
    )
    st.markdown("**Tải model có sẵn**")
    st.code("python scripts/download_model.py", language="bash")
    st.markdown("**Hoặc huấn luyện lại**")
    st.code("python scripts/retrain.py", language="bash")


def render_preprocess(predictor, image: Image.Image) -> None:
    try:
        from src.data_preprocessing import denormalize

        tensor = predictor.transform(image.convert("RGB"))
        preview = (
            denormalize(tensor)
            .clamp(0, 1)
            .mul(255)
            .byte()
            .permute(1, 2, 0)
            .numpy()
        )
    except Exception:
        return

    with st.expander("Xem ảnh sau tiền xử lý"):
        col_original, col_processed = st.columns(2, gap="small")
        with col_original:
            st.image(image, caption="Ảnh gốc", width="stretch")
        with col_processed:
            size = getattr(predictor, "image_size", "?")
            st.image(preview, caption=f"Đầu vào model · {size}px", width="stretch")
        st.caption(
            "Resize cạnh ngắn, center crop và chuẩn hóa ImageNet "
            "theo cấu hình của model."
        )


def render_results(results) -> None:
    if not results:
        st.error("Không nhận được kết quả từ model.", icon=":material/error:")
        return

    top_conf = float(results[0][1])
    st.markdown(build_result_html(results), unsafe_allow_html=True)

    if top_conf < CONFIDENCE_THRESHOLD:
        st.warning(
            f"Chưa chắc chắn: độ tin cậy dưới {CONFIDENCE_THRESHOLD:.0%}. "
            "Chụp lại với đủ sáng, nền đơn giản và chỉ một loại quả trong khung hình.",
            icon=":material/info:",
        )

    st.markdown(
        '<div class="doc-title">Xác suất theo lớp</div>',
        unsafe_allow_html=True,
    )
    st.markdown(build_bars_html(results), unsafe_allow_html=True)


def render_prediction(
    image: Image.Image,
    caption: str,
    model_dir: Path,
    use_ensemble: bool,
    model_ready: bool,
) -> None:
    col_image, col_result = st.columns([5, 6], gap="large")

    with col_image:
        with st.container(border=True):
            st.image(image, caption=caption, width="stretch")
            st.caption(f"{image.width} × {image.height} px")

    with col_result:
        if not model_ready:
            st.caption("Chưa thể dự đoán vì thiếu checkpoint.")
            return

        try:
            with st.spinner("Đang phân tích ảnh..."):
                predictor = load_predictor(str(model_dir), use_ensemble)
                results = predictor.predict_from_pil(image, top_k=5)
        except Exception as exc:
            st.error(
                "Không thể dự đoán ảnh này.",
                icon=":material/error:",
            )
            st.caption(
                "Kiểm tra checkpoint trong thư mục model "
                "hoặc thử lại với ảnh khác."
            )
            with st.expander("Chi tiết lỗi"):
                st.code(str(exc), language="text")
            return

        render_results(results)

    render_preprocess(predictor, image)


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


def read_text(path: Path):
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def show_image(path: Path, caption: str) -> None:
    try:
        st.image(str(path), caption=caption, width="stretch")
    except Exception:
        st.caption(f"Không đọc được {path.name}.")


def render_about(model_dir: Path) -> None:
    model_dir = Path(model_dir)
    st.markdown(
        '<div class="section-head">'
        "<h2>Về mô hình</h2>"
        f"<p>Tài liệu huấn luyện và đánh giá trong <code>{html.escape(model_dir.name)}/</code>.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    run_config_path = model_dir / "run_config.json"
    report_path = model_dir / "classification_report.txt"
    cm_path = model_dir / "confusion_matrix.png"
    history_path = model_dir / "training_history.png"
    tta_path = model_dir / "tta_results.txt"
    kfold_path = model_dir / "kfold_results.txt"

    paths = [run_config_path, report_path, cm_path, history_path, tta_path, kfold_path]
    if not any(path.exists() for path in paths):
        empty_state(
            "Chưa có tài liệu mô hình",
            "Thư mục model hiện tại chưa có file đánh giá. "
            "Chạy đánh giá sau khi huấn luyện để tạo báo cáo.",
        )
        return

    if history_path.exists():
        st.markdown(
            '<div class="doc-title">Quá trình huấn luyện</div>',
            unsafe_allow_html=True,
        )
        show_image(history_path, "Loss và accuracy theo epoch")

    report_text = read_text(report_path) if report_path.exists() else None
    if report_text or cm_path.exists():
        st.markdown(
            '<div class="doc-title">Đánh giá trên tập test</div>',
            unsafe_allow_html=True,
        )
        if report_text and cm_path.exists():
            col_report, col_matrix = st.columns([1.1, 1], gap="large")
            with col_report:
                st.code(report_text, language="text")
            with col_matrix:
                show_image(cm_path, "Ma trận nhầm lẫn")
        elif report_text:
            st.code(report_text, language="text")
        else:
            show_image(cm_path, "Ma trận nhầm lẫn")

    tta_text = read_text(tta_path) if tta_path.exists() else None
    if tta_text:
        st.markdown(
            '<div class="doc-title">Test-time augmentation</div>',
            unsafe_allow_html=True,
        )
        st.code(tta_text, language="text")

    kfold_text = read_text(kfold_path) if kfold_path.exists() else None
    if kfold_text:
        st.markdown(
            '<div class="doc-title">K-fold ensemble</div>',
            unsafe_allow_html=True,
        )
        st.code(kfold_text, language="text")

    if run_config_path.exists():
        st.markdown(
            '<div class="doc-title">Cấu hình huấn luyện</div>',
            unsafe_allow_html=True,
        )
        run_config_text = read_text(run_config_path)
        if run_config_text:
            try:
                st.json(json.loads(run_config_text))
            except (ValueError, TypeError):
                st.code(run_config_text, language="json")


dark_mode = bool(st.session_state.get("dark_mode", False))
inject_css(dark_mode)

candidate_dirs = [
    d
    for d in (project_root / "models", project_root / "models_clean")
    if (d / "best_model.pt").exists() or has_ensemble(d)
]
if not candidate_dirs:
    candidate_dirs = [project_root / "models"]

with st.sidebar:
    st.markdown(
        '<div class="side-brand">'
        '<span class="app-mark"></span>'
        "<div><strong>Fruit Recognition</strong>"
        "<span>Đồ án Xử lý ảnh</span></div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-title">Cài đặt</div>', unsafe_allow_html=True)

    with st.expander("Mô hình & chế độ", expanded=True):
        selected_model_dir = st.selectbox(
            "Thư mục model",
            candidate_dirs,
            format_func=lambda path: path.name,
            help="Chọn thư mục chứa best_model.pt hoặc folds/fold_*.pt.",
        )

        ensemble_available = has_ensemble(selected_model_dir)
        if ensemble_available:
            mode = st.radio(
                "Chế độ dự đoán",
                ["Một mô hình", "Ensemble K-fold"],
                horizontal=True,
            )
            use_ensemble = mode == "Ensemble K-fold"
        else:
            use_ensemble = False
            st.caption("Chưa có model K-fold trong thư mục này.")

    n_classes, image_size = load_model_meta(selected_model_dir)
    model_ready = (selected_model_dir / "best_model.pt").exists() or ensemble_available

    chips = []
    if n_classes != "—":
        chips.append(f"{n_classes} lớp")
    if image_size != "—":
        chips.append(str(image_size))
    chips.append("Ensemble" if use_ensemble else "Một mô hình")
    if not model_ready:
        chips.append("Thiếu checkpoint")
    st.markdown(
        '<div class="meta-row">'
        + "".join(
            f'<span class="meta-chip">{html.escape(str(chip))}</span>' for chip in chips
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    st.toggle("Giao diện tối", key="dark_mode")


class_phrase = f"{n_classes} lớp" if n_classes != "—" else "các lớp đã huấn luyện"
st.markdown(
    f"""
    <div class="app-head">
        <div class="app-eyebrow">
            <span class="app-mark"></span>
            Đồ án Xử lý ảnh
        </div>
        <h1>Nhận diện trái cây</h1>
        <p>Tải ảnh hoặc chụp từ camera. MobileNetV3-Large trả về lớp dự đoán
        và độ tin cậy cho {class_phrase}.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_predict, tab_about = st.tabs(["Nhận diện", "Về mô hình"])

with tab_predict:
    if not model_ready:
        render_missing_model(selected_model_dir)

    source = image_source_control()

    if source == "Camera":
        camera_input = st.camera_input(
            "Chụp ảnh trái cây",
            help="Bật camera và chụp một loại quả trong khung hình.",
        )
        if camera_input is None:
            empty_state(
                "Chưa có ảnh",
                "Bật camera và chụp một loại quả trong khung hình.",
            )
        else:
            image = open_image(camera_input)
            if image is None:
                st.error(
                    "Tệp này không đọc được như ảnh. "
                    "Hãy chụp lại hoặc chọn JPG, PNG, BMP, WEBP.",
                    icon=":material/broken_image:",
                )
            else:
                render_prediction(
                    image,
                    "Ảnh từ camera",
                    selected_model_dir,
                    use_ensemble,
                    model_ready,
                )
    else:
        uploaded_file = st.file_uploader(
            "Chọn ảnh trái cây",
            type=IMAGE_TYPES,
            help="Hỗ trợ JPG, PNG, BMP, WEBP.",
        )
        if uploaded_file is None:
            empty_state(
                "Chưa có ảnh",
                "Chọn ảnh JPG, PNG, BMP hoặc WEBP có một loại quả rõ nét.",
            )
        else:
            image = open_image(uploaded_file)
            if image is None:
                st.error(
                    "Tệp này không đọc được như ảnh. "
                    "Hãy chọn JPG, PNG, BMP hoặc WEBP.",
                    icon=":material/broken_image:",
                )
            else:
                render_prediction(
                    image,
                    uploaded_file.name,
                    selected_model_dir,
                    use_ensemble,
                    model_ready,
                )

with tab_about:
    render_about(selected_model_dir)


st.markdown(
    '<div class="app-foot">MobileNetV3-Large · PyTorch · Streamlit</div>',
    unsafe_allow_html=True,
)
