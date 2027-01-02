from io import BytesIO
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_dir(primary: str, fallback: str) -> Path:
    candidates = [
        PROJECT_ROOT / primary,
        PROJECT_ROOT / fallback,
        Path(__file__).resolve().parent / primary,
        Path(__file__).resolve().parent / fallback,
        Path.cwd() / primary,
        Path.cwd() / fallback,
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return PROJECT_ROOT / primary


MODELS_DIR = _resolve_dir("Models", "models")
REPORTS_DIR = _resolve_dir("Reports", "reports")

st.set_page_config(
    page_title="Resume Classifier",
    page_icon="📄",
    layout="wide",
)


def _find_artifact_files() -> tuple[Path | None, Path | None, Path]:
    candidate_dirs = [
        PROJECT_ROOT / "Models",
        PROJECT_ROOT / "models",
        Path(__file__).resolve().parent / "Models",
        Path(__file__).resolve().parent / "models",
        Path.cwd() / "Models",
        Path.cwd() / "models",
    ]
    for directory in candidate_dirs:
        vec_path = directory / "tfidf_vectorizer.joblib"
        clf_path = directory / "resume_classifier.joblib"
        if vec_path.is_file() and clf_path.is_file():
            return vec_path, clf_path, directory
    return None, None, MODELS_DIR


@st.cache_resource
def load_artifacts():
    vec_path, clf_path, resolved_models_dir = _find_artifact_files()
    if vec_path is None or clf_path is None:
        present = sorted(
            str(p.relative_to(PROJECT_ROOT))
            for p in PROJECT_ROOT.rglob("*")
            if p.is_file()
        )[:50]
        raise FileNotFoundError(
            f"Missing joblib artifacts under {PROJECT_ROOT} (checked {resolved_models_dir}). "
            f"Files found: {present}"
        )
    vectorizer = joblib.load(vec_path)
    model = joblib.load(clf_path)
    return vectorizer, model, resolved_models_dir


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z0-9+#.\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_uploaded_text(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix.lower()
    raw_bytes = uploaded_file.getvalue()

    if suffix == ".txt":
        return raw_bytes.decode("utf-8", errors="ignore")

    if suffix == ".docx":
        try:
            import docx

            doc = docx.Document(BytesIO(raw_bytes))
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except Exception as exc:
            st.warning(f"DOCX parsing fallback used: {exc}")
            return raw_bytes.decode("utf-8", errors="ignore")

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(BytesIO(raw_bytes))
            extracted = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
            if extracted:
                return extracted
            st.warning("No extractable text found in this PDF (it may be scanned). Paste text manually.")
            return ""
        except Exception as exc:
            st.warning(f"PDF parsing fallback used: {exc}")
            return ""

    return raw_bytes.decode("utf-8", errors="ignore")


st.title("Intelligent Resume Classification System")
st.caption("TF-IDF (1,2-grams) + scikit-learn classifier trained on 77 deduplicated resumes")

try:
    vectorizer, model, active_models_dir = load_artifacts()
except Exception as exc:
    st.error(f"Failed to load model artifacts: {exc}")
    st.stop()

tab_predict, tab_eval = st.tabs(["Classify Resume", "Model Evaluation"])

with tab_predict:
    col_input, col_result = st.columns([1.3, 1])

    with col_input:
        uploaded = st.file_uploader(
            "Upload a resume (.txt, .docx, .pdf)",
            type=["txt", "docx", "pdf"],
        )
        default_text = ""
        if uploaded is not None:
            default_text = extract_uploaded_text(uploaded)

        resume_text = st.text_area(
            "Or paste resume text",
            value=default_text,
            height=280,
            placeholder="Paste skills, experience, tools (e.g., React, Redux, SQL, Workday, PeopleSoft)...",
        )
        classify_btn = st.button("Classify Resume", type="primary")

    with col_result:
        if classify_btn:
            cleaned = clean_text(resume_text)
            if not cleaned:
                st.warning("Please upload or paste non-empty resume text first.")
            else:
                features = vectorizer.transform([cleaned])
                prediction = model.predict(features)[0]
                st.subheader(f"Predicted Role: `{prediction}`")

                classes = list(getattr(model, "classes_", []))
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(features)[0]
                    df_scores = pd.DataFrame(
                        {"Category": classes, "Probability": np.round(probs, 4)}
                    ).sort_values("Probability", ascending=False)
                    st.bar_chart(df_scores.set_index("Category"))
                    st.dataframe(df_scores, use_container_width=True, hide_index=True)
                elif hasattr(model, "decision_function"):
                    scores = np.atleast_2d(model.decision_function(features))[0]
                    if len(scores) == len(classes):
                        df_scores = pd.DataFrame(
                            {"Category": classes, "Decision_Score": np.round(scores, 4)}
                        ).sort_values("Decision_Score", ascending=False)
                        st.dataframe(df_scores, use_container_width=True, hide_index=True)

with tab_eval:
    comp_path = REPORTS_DIR / "model_comparison.csv"
    cm_path = REPORTS_DIR / "confusion_matrix.png"

    if comp_path.exists():
        st.subheader("5-Model Benchmark (Stratified 5-Fold CV + Held-Out Test)")
        st.dataframe(pd.read_csv(comp_path), use_container_width=True, hide_index=True)

    if cm_path.exists():
        st.subheader("Best Model Confusion Matrix")
        st.image(str(cm_path), use_container_width=True)