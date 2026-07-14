import os
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from urllib.parse import urlparse

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import nltk
from nltk.corpus import stopwords

MODEL_PATH = "phishing_model.pkl"
SAMPLE_DATA_PATH = "emails.csv"

NUMERIC_FEATURE_COLS = [
    "url_count",
    "avg_domain_length",
    "avg_path_length",
    "https_ratio",
    "has_ip_address",
    "has_at_symbol",
    "suspicious_word_count",
]

SUSPICIOUS_WORDS = [
    "login", "verify", "secure", "account", "update",
    "confirm", "bank", "suspend", "urgent", "password",
]


@st.cache_resource(show_spinner=False)
def ensure_stopwords():
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)
    return set(stopwords.words("english"))


STOPWORDS = ensure_stopwords()

def clean_email_body(email_body: str) -> str:
    """Lowercase, strip non-alphabetic chars, remove stopwords."""
    if not isinstance(email_body, str):
        return ""
    text = re.sub(r"[^a-zA-Z\s]", "", email_body)
    words = [w.lower() for w in text.split() if w.lower() not in STOPWORDS]
    return " ".join(words)


def extract_url_features(email_body: str) -> dict:
    if not isinstance(email_body, str):
        email_body = ""

    urls = re.findall(r"(https?://[^\s]+)", email_body)

    if not urls:
        return {
            "url_count": 0,
            "avg_domain_length": 0,
            "avg_path_length": 0,
            "https_ratio": 0,
            "has_ip_address": 0,
            "has_at_symbol": 0,
            "suspicious_word_count": 0,
        }

    domain_lengths, path_lengths = [], []
    https_count = 0
    has_ip = 0
    has_at = 0
    suspicious_count = 0
    ip_pattern = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

    for url in urls:
        parsed = urlparse(url)
        domain_lengths.append(len(parsed.netloc))
        path_lengths.append(len(parsed.path))
        if parsed.scheme == "https":
            https_count += 1
        host = parsed.netloc.split(":")[0].split("@")[-1]
        if ip_pattern.match(host):
            has_ip = 1
        if "@" in parsed.netloc:
            has_at = 1
        lowered = url.lower()
        suspicious_count += sum(1 for w in SUSPICIOUS_WORDS if w in lowered)

    return {
        "url_count": len(urls),
        "avg_domain_length": float(np.mean(domain_lengths)),
        "avg_path_length": float(np.mean(path_lengths)),
        "https_ratio": https_count / len(urls),
        "has_ip_address": has_ip,
        "has_at_symbol": has_at,
        "suspicious_word_count": suspicious_count,
    }


def build_feature_frame(raw_bodies: pd.Series) -> pd.DataFrame:
    cleaned = raw_bodies.apply(clean_email_body)
    url_feats = raw_bodies.apply(extract_url_features).apply(pd.Series)
    frame = pd.DataFrame({"cleaned_body": cleaned})
    frame = pd.concat([frame.reset_index(drop=True), url_feats.reset_index(drop=True)], axis=1)
    return frame[["cleaned_body"] + NUMERIC_FEATURE_COLS]


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", CountVectorizer(), "cleaned_body"),
            ("num", MinMaxScaler(), NUMERIC_FEATURE_COLS),
        ]
    )
    return Pipeline(
        [
            ("features", preprocessor),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )


def train_model(data: pd.DataFrame):
    data = data.dropna(subset=["email_body", "label"]).copy()
    y = data["label"].astype(int)

    if y.nunique() < 2:
        raise ValueError(
            "Training data needs at least two classes (0 = safe, 1 = phishing)."
        )

    X = build_feature_frame(data["email_body"])

    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test) if len(X_test) else None

    joblib.dump(model, MODEL_PATH)
    return model, accuracy, len(data)


def predict_phishing(model, email_body: str):
    X = build_feature_frame(pd.Series([email_body]))

    prediction = model.predict(X)[0]
    phishing_probability = None

    try:
        proba_all = model.predict_proba(X)
        classes = list(model.classes_)
        if 1 in classes:
            phishing_probability = float(proba_all[0][classes.index(1)])
        else:
            phishing_probability = float(np.max(proba_all[0]))
    except Exception:
        phishing_probability = None

    label = "Phishing" if int(prediction) == 1 else "Safe"
    return label, phishing_probability


def load_model_from_disk():
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            return None
    return None


def risk_meter(phishing_probability: float):
    if phishing_probability is None:
        return

    pct = max(0.0, min(1.0, phishing_probability))

    if pct < 0.4:
        color, risk_word = "#10b981", "LOW RISK"
    elif pct < 0.7:
        color, risk_word = "#f59e0b", "MEDIUM RISK"
    else:
        color, risk_word = "#ef4444", "HIGH RISK"

    st.markdown(
        f"""
        <div style="margin-top: 20px; background: rgba(30, 41, 59, 0.5); padding: 16px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.05);">
            <div style="display:flex; justify-content:space-between; align-items: center; font-weight:600; font-family: system-ui, -apple-system, sans-serif;">
                <span style="color: #94a3b8; font-size: 13px; letter-spacing: 0.05em;">VERDICT ASSESSMENT</span>
                <span style="color:{color}; font-size: 14px; font-weight: 700;">{risk_word} ({pct:.0%})</span>
            </div>
            <div style="background: #1e293b; border-radius:999px; height:8px; margin-top:12px; width: 100%; overflow:hidden;">
                <div style="width:{pct*100:.0f}%; background:{color}; height:100%; border-radius:999px; transition: width 0.5s ease-in-out;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header():

    st.markdown(
        f"""
        <div style="display: flex; align-items: center; gap: 20px; flex-wrap: wrap; margin-bottom: 10px; font-family: system-ui, -apple-system, sans-serif;">
            <div style="flex: 1; min-width: 280px;">
                <h1 style="font-size: 28px; font-weight: 800; color: #fff; margin: 0; background: linear-gradient(135deg, #fff 0%, #94a3b8 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">AI Phishing Detection</h1>
                <p style="color: #94a3b8; font-size: 14px; margin: 4px 0 0 0; line-height: 1.5;">Instant real-time email security parsing heuristics backed by unified text NLP and structural URL logic models.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="AI Phishing Detection", page_icon="🛡️", layout="wide")

    # Ultra-Modern Responsive Styling System
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
        
        .stApp {
            background-color: #090d16 !important;
            font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
        }
        [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stVerticalBlock"] {
            background-color: transparent !important;
            color: #f1f5f9 !important;
        }
        [data-testid="stSidebar"] {
            background-color: #0f1524 !important;
            border-right: 1px solid rgba(255, 255, 255, 0.04) !important;
        }
        
        .card {
            background: #0f1626; 
            padding: 24px; 
            border-radius: 16px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.4);
            border: 1px solid rgba(255, 255, 255, 0.05);
            margin-bottom: 20px;
        }
        
        .stTextArea textarea, .stTextInput input {
            background: #070a12 !important;
            color: #f1f5f9 !important;
            border: 1px solid #1e293b !important;
            border-radius: 10px !important;
            padding: 14px !important;
            transition: all 0.2s ease;
        }
        .stTextArea textarea:focus, .stTextInput input:focus {
            border-color: #3b82f6 !important;
            box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.2) !important;
        }
        
        .stButton button {
            background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 10px 20px !important;
            font-weight: 600 !important;
            transition: all 0.2s ease !important;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.2) !important;
            width: 100%;
        }
        .stButton button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 20px rgba(37, 99, 235, 0.35) !important;
            background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%) !important;
        }
        .stButton button:active {
            transform: translateY(1px);
        }
        
        [data-testid="stSidebar"] .stButton button {
            background: #1e293b !important;
            border: 1px solid rgba(255,255,255,0.05) !important;
            box-shadow: none !important;
        }
        [data-testid="stSidebar"] .stButton button:hover {
            background: #273549 !important;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background-color: transparent;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: #111827 !important;
            border: 1px solid rgba(255,255,255,0.03) !important;
            color: #94a3b8 !important;
            border-radius: 8px !important;
            padding: 8px 16px !important;
            font-weight: 500 !important;
        }
        .stTabs [aria-selected="true"] {
            background-color: #2563eb !important;
            color: #fff !important;
            border-color: #2563eb !important;
            font-weight: 600 !important;
        }

        h1, h2, h3, h4, h5, h6, label, p, span, .stMarkdown {
            color: #f1f5f9 !important;
        }
        .stMarkdown h2 {
            font-size: 20px !important;
            font-weight: 700 !important;
            margin-bottom: 14px !important;
            letter-spacing: -0.02em;
        }
        .stCaption, [data-testid="stCaptionContainer"] {
            color: #64748b !important;
        }
        
        [data-testid="stFileUploaderDropzone"] {
            background-color: #070a12 !important;
            border: 2px dashed #1e293b !important;
            border-radius: 12px !important;
        }
        div[data-testid="stDataFrameDynamic"] div {
            border-color: #1e293b !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "model" not in st.session_state:
        st.session_state.model = load_model_from_disk()
    if "history" not in st.session_state:
        st.session_state.history = []
    if "last_accuracy" not in st.session_state:
        st.session_state.last_accuracy = None
    if "email_input" not in st.session_state:
        st.session_state.email_input = ""

    render_header()
    st.markdown("<div style='margin: 15px 0 25px 0; border-top: 1px solid rgba(255,255,255,0.06);'></div>", unsafe_allow_html=True)

    tab_detect, tab_train, tab_about = st.tabs(["🔍 Inspection Core", "📊 Training Control", "ℹ️ Engineering Specs"])

    with tab_detect:
        left, right = st.columns([3, 2])

        with left:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("<h2>Analyze Content Vector</h2>", unsafe_allow_html=True)
            email_input = st.text_area(
                "Email body",
                height=250,
                key="email_input",
                label_visibility="collapsed",
                placeholder="Paste the raw headers or full plaintext email body content here for inspection...",
            )
            check_clicked = st.button("Scan Packet", type="primary")
            st.markdown("</div>", unsafe_allow_html=True)

            if check_clicked:
                if not email_input.strip():
                    st.info("Input terminal empty. Paste contents or select playbooks to query.")
                elif st.session_state.model is None:
                    st.error("Operation aborted. An active pipeline model must be generated inside the Training tab first.")
                else:
                    with st.spinner("Executing heuristics processing..."):
                        label, phishing_probability = predict_phishing(st.session_state.model, email_input)

                    if label == "Phishing":
                        st.error(f"🚨 Threat Class Action Flagged: **{label}**")
                    else:
                        st.success(f"🛡️ Security Clearance Approved: **{label}**")

                    if phishing_probability is not None:
                        label_confidence = (
                            phishing_probability if label == "Phishing" else 1 - phishing_probability
                        )
                        st.caption(f"Statistical Certainty Score: {label_confidence:.1%}")
                        risk_meter(phishing_probability)
                    else:
                        st.caption("Heuristic telemetry tracking unavailable.")

                    st.session_state.history.insert(
                        0,
                        {
                            "Preview Line": (email_input[:50] + "…") if len(email_input) > 50 else email_input,
                            "Verdict": label,
                            "Score Metric": f"{label_confidence:.1%}" if phishing_probability is not None else "n/a",
                        },
                    )

        with right:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("<h2>Real-time Threat Logs</h2>", unsafe_allow_html=True)
            if st.session_state.history:
                st.dataframe(
                    pd.DataFrame(st.session_state.history),
                    hide_index=True,
                    use_container_width=True,
                    height=290,
                )
            else:
                st.caption("Telemetry pipeline ready. Incoming analytical runtime records will list here.")
            st.markdown("</div>", unsafe_allow_html=True)

    with tab_train:
        col1, col2 = st.columns([3, 2])
        uploaded_file = None
        data = None

        with col1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("<h2>Dataset Injection Node</h2>", unsafe_allow_html=True)
            st.caption("Expected structural layout: CSV containing text tokens `email_body` and binaries `label` (1/0).")
            uploaded_file = st.file_uploader("Upload CSV", type="csv", label_visibility="collapsed")

            if uploaded_file is not None:
                try:
                    data = pd.read_csv(uploaded_file)
                except Exception:
                    st.error("Malformed package parsing issue. Verify target file schema structure.")
                    data = None

                if data is not None:
                    if not {"email_body", "label"}.issubset(data.columns):
                        st.error("Invalid attributes structure. Missing required `email_body` or `label` headers.")
                    else:
                        st.success(f"Buffer verified successfully. Loaded {len(data)} vector rows.")
                        st.dataframe(data.head(5), use_container_width=True)

                        if st.button("Compile & Train Network", type="primary"):
                            try:
                                with st.spinner("Fitting mathematical pipeline..."):
                                    model, accuracy, n = train_model(data)
                                st.session_state.model = model
                                st.session_state.last_accuracy = accuracy
                                st.success(f"Pipeline successfully cached. Trained on {n} items saved as `{MODEL_PATH}`.")
                                if accuracy is not None:
                                    st.metric("Validation Accuracy achieved", f"{accuracy:.1%}")
                            except ValueError as e:
                                st.error(str(e))
                            except Exception as e:
                                st.error(f"Optimization Routine Error: {e}")
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("<h2>System Diagnostics Actions</h2>", unsafe_allow_html=True)
            if st.button("Synthesize using Local Sample Environment (`emails.csv`)"):
                if os.path.exists(SAMPLE_DATA_PATH):
                    try:
                        sample_data = pd.read_csv(SAMPLE_DATA_PATH)
                        with st.spinner("Compiling structural workspace..."):
                            model, accuracy, n = train_model(sample_data)
                        st.session_state.model = model
                        st.session_state.last_accuracy = accuracy
                        st.success(f"Localized baseline synchronized. Successfully trained over {n} iterations.")
                    except Exception as e:
                        st.error(f"Internal workspace mapping routine failed: {e}")
                else:
                    st.error(f"Local static asset resource missing at path: `{SAMPLE_DATA_PATH}`.")

            if st.session_state.model is not None and os.path.exists(MODEL_PATH):
                with open(MODEL_PATH, "rb") as f:
                    st.download_button(
                        "📦 Package Weights Export (.pkl)",
                        data=f,
                        file_name="phishing_model.pkl",
                    )
            st.markdown("</div>", unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("<h2>Heuristics Tips Matrix</h2>", unsafe_allow_html=True)
            st.markdown(
                """
                - **Raw Density**: Maintain pure un-truncated structural email lines for natural token maps.
                - **Class Layout**: `1` signifies explicit active vector phishing risks; `0` safe regular traffic.
                - **Optimizations**: Avoid skewed high-ratio target imbalance configurations for best performance metrics.
                """
            )
            if data is not None and "label" in data.columns:
                st.markdown("<h3 style='font-size:13px; color:#94a3b8;'>TARGET DISTRIBUTIONS</h3>", unsafe_allow_html=True)
                st.bar_chart(data["label"].value_counts())
            st.markdown("</div>", unsafe_allow_html=True)

    with tab_about:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("<h2>Technical Specifications Architecture</h2>", unsafe_allow_html=True)
        st.write(
            "This cyber security parsing client functions using two independent dimensional token structures:\n\n"
            "1. **NLP Text Tokenizer** — The cleaned token strings undergo structural filtration using standard stopword configurations, mapped via a sparse Bag-of-Words `CountVectorizer` model.\n"
            "2. **URL Structural Inspection** — Trailing links embedded inside string packets undergo analytical breakdown *without requesting servers* to intercept IP tricks, token schemes, tracking flags (`@`), keyword triggers, and security tier setups.\n\n"
            "The parallel feature arrays pass through standard normalized transformers mapped directly against an internal predictive `LogisticRegression` pipeline framework."
        )
        st.info(
            "Safety Guideline: Outbound zero-request security mode is active. Structural links are verified abstractly using regular expressions. The app makes no outbound HTTP queries, keeping your server safe from malicious code or SSRF loops."
        )
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()