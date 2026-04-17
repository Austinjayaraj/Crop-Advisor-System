"""
app.py
======
Streamlit web interface — professional dark-themed UI for the Crop Recommendation System.
"""

import os
import sys
import subprocess
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crop_recommendation.data_loader import (
    load_dataset,
    handle_missing_values,
    encode_labels,
    split_features_target,
    normalize_features,
)
from crop_recommendation.eda import (
    plot_correlation_heatmap,
    plot_feature_distributions,
    plot_pairplot,
    plot_crop_distribution,
)
from crop_recommendation.model import (
    FEATURE_COLS,
    train_model,
    evaluate_model,
    plot_confusion_matrix,
    plot_feature_importance,
    save_model,
    load_model,
    predict_crop,
    MODEL_PATH,
    PLOTS_DIR,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

DATASET_PATH = os.path.join(os.path.dirname(__file__), "data", "Crop_recommendation.csv")

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CropAI — Recommendation System",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Dark Theme CSS ───────────────────────────────────────────────────────────
# st.markdown("""
# <style>
# ...
# </style>
# """, unsafe_allow_html=True)



# ─── Cached helpers ────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading dataset…")
def get_dataset():
    if not os.path.exists(DATASET_PATH):
        subprocess.run(
            [sys.executable,
             os.path.join(os.path.dirname(__file__), "data", "generate_dataset.py")],
            check=True,
        )
    df = load_dataset(DATASET_PATH)
    df = handle_missing_values(df)
    return df


@st.cache_resource(show_spinner="Initialising model…")
def get_trained_model():
    try:
        clf, le, scaler = load_model()
        df = get_dataset()
        df_enc, _ = encode_labels(df)
        X, y = split_features_target(df_enc)
        X_tr, X_te, _, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        X_tr_sc, X_te_sc, _ = normalize_features(X_tr, X_te)
        return clf, le, scaler, accuracy_score(y_te, clf.predict(X_te_sc))
    except FileNotFoundError:
        pass
    df = get_dataset()
    df_enc, le = encode_labels(df)
    X, y = split_features_target(df_enc)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_tr_sc, X_te_sc, scaler = normalize_features(X_tr, X_te)
    clf = train_model(X_tr_sc, y_tr)
    results = evaluate_model(clf, X_te_sc, y_te, le)
    save_model(clf, le, scaler)
    return clf, le, scaler, results["accuracy"]


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div class="brand-wrap">
      <div class="brand-icon">🌿</div>
      <div class="brand-name">CropAI</div>
      <div class="brand-tag">Recommendation System</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="nav-label">Navigation</div>', unsafe_allow_html=True)
    page = st.radio(
        "",
        ["🏠  Home & Predict", "📊  EDA & Visualizations", "🤖  Model Performance", "📖  About"],
        label_visibility="collapsed",
    )
    st.markdown("""
    <div class="sidebar-footer">
      Powered by Random Forest<br>scikit-learn · Python
    </div>
    """, unsafe_allow_html=True)


# ─── Load data & model ─────────────────────────────────────────────────────────

df_raw = get_dataset()
clf, label_encoder, scaler, accuracy = get_trained_model()


# ══════════════════════════════════════════════════════════════════════
# PAGE 1 — Home & Predict
# ══════════════════════════════════════════════════════════════════════
if page == "🏠  Home & Predict":
    # Header
    st.markdown("""
    <div class="page-header">
      <div class="page-title">🌾 Crop <span class="accent">Recommendation</span> System</div>
      <div class="page-sub">Enter your soil &amp; climate values to discover the optimal crop for your field.</div>
    </div>
    """, unsafe_allow_html=True)

    # KPI cards
    st.markdown(f"""
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Model Accuracy</div>
        <div class="kpi-value">{accuracy*100:.2f}%</div>
        <div class="kpi-sub">Random Forest</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Crops Covered</div>
        <div class="kpi-value">{len(label_encoder.classes_)}</div>
        <div class="kpi-sub">Crop classes</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Training Samples</div>
        <div class="kpi-value">{int(len(df_raw)*0.8):,}</div>
        <div class="kpi-sub">80% split</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Input Features</div>
        <div class="kpi-value">{len(FEATURE_COLS)}</div>
        <div class="kpi-sub">Soil &amp; climate</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Input fields
    st.markdown('<div class="section-label">Field Conditions</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        N           = st.slider("Nitrogen (N) — kg/ha",     0,   140,  80)
        P           = st.slider("Phosphorus (P) — kg/ha",   5,   145,  45)
        K           = st.slider("Potassium (K) — kg/ha",    5,   205,  40)
        temperature = st.slider("Temperature — °C",         8.0, 44.0, 25.0, step=0.5)
    with c2:
        humidity    = st.slider("Relative Humidity — %",   14.0, 100.0, 70.0, step=0.5)
        ph          = st.slider("Soil pH",                  3.5,   9.5,  6.5, step=0.1)
        rainfall    = st.slider("Rainfall — mm",           20.0, 300.0, 100.0, step=1.0)

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    if st.button("  Analyse & Recommend Crop  ", use_container_width=True, type="primary"):
        crop, prob_dict = predict_crop(
            clf, label_encoder, scaler,
            [N, P, K, temperature, humidity, ph, rainfall]
        )
        top_conf = max(prob_dict.values()) * 100

        st.markdown(f"""
        <div class="result-banner">
          <div class="result-label">Recommended Crop</div>
          <div class="result-crop">{crop.upper()}</div>
          <div class="result-conf">Confidence: {top_conf:.1f}%  ·  Based on {len(FEATURE_COLS)} input features</div>
        </div>
        """, unsafe_allow_html=True)

        # Top-8 probability bars
        top8 = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)[:8]
        max_p = top8[0][1] if top8 else 1

        st.markdown('<div class="section-label" style="margin-top:1.4rem">Top Crop Probabilities</div>', unsafe_allow_html=True)
        rows_html = ""
        for rank, (c_name, p) in enumerate(top8, 1):
            bar_w = int((p / max_p) * 100)
            rows_html += f"""
            <div class="prob-row">
              <span class="prob-rank">{rank}</span>
              <span class="prob-name">{c_name.capitalize()}</span>
              <div class="prob-bar-wrap"><div class="prob-bar-fill" style="width:{bar_w}%"></div></div>
              <span class="prob-pct">{p*100:.1f}%</span>
            </div>"""
        st.markdown(rows_html, unsafe_allow_html=True)

        with st.expander("View all 22 crop probabilities"):
            all_probs = pd.DataFrame(
                sorted(prob_dict.items(), key=lambda x: x[1], reverse=True),
                columns=["Crop", "Probability"],
            )
            all_probs["Probability (%)"] = (all_probs["Probability"] * 100).round(2)
            st.dataframe(all_probs.drop(columns="Probability"), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════
# PAGE 2 — EDA & Visualizations
# ══════════════════════════════════════════════════════════════════════
elif page == "📊  EDA & Visualizations":
    st.markdown("""
    <div class="page-header">
      <div class="page-title">📊 Exploratory <span class="accent">Data Analysis</span></div>
      <div class="page-sub">Understand the dataset — distributions, correlations, and class balance.</div>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Dataset",
        "Crop Distribution",
        "Feature Distributions",
        "Correlation Heatmap",
        "Pairplot",
    ])

    with tab1:
        st.markdown('<div class="section-label">Dataset Preview</div>', unsafe_allow_html=True)
        st.dataframe(df_raw.head(60), use_container_width=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Rows",     f"{len(df_raw):,}")
        c2.metric("Total Columns",  str(df_raw.shape[1]))
        c3.metric("Missing Values", str(df_raw.isnull().sum().sum()))
        st.markdown('<div class="section-label" style="margin-top:1.5rem">Descriptive Statistics</div>', unsafe_allow_html=True)
        st.dataframe(df_raw.describe().round(2), use_container_width=True)

    with tab2:
        st.markdown('<div class="section-label">Records per Crop Class</div>', unsafe_allow_html=True)
        path = os.path.join(PLOTS_DIR, "crop_distribution.png")
        if not os.path.exists(path):
            path = plot_crop_distribution(df_raw)
        st.image(path, use_container_width=True)

    with tab3:
        st.markdown('<div class="section-label">Distribution of Each Feature</div>', unsafe_allow_html=True)
        path = os.path.join(PLOTS_DIR, "feature_distributions.png")
        if not os.path.exists(path):
            path = plot_feature_distributions(df_raw)
        st.image(path, use_container_width=True)

    with tab4:
        st.markdown('<div class="section-label">Pearson Correlation Matrix</div>', unsafe_allow_html=True)
        path = os.path.join(PLOTS_DIR, "correlation_heatmap.png")
        if not os.path.exists(path):
            path = plot_correlation_heatmap(df_raw)
        st.image(path, use_container_width=True)
        st.markdown('<div class="info-box">Values close to ±1 indicate strong linear correlation. Near 0 = little relationship.</div>', unsafe_allow_html=True)

    with tab5:
        st.markdown('<div class="section-label">Pairplot — 200-sample subset, coloured by crop</div>', unsafe_allow_html=True)
        with st.spinner("Rendering pairplot…"):
            path = os.path.join(PLOTS_DIR, "pairplot.png")
            if not os.path.exists(path):
                path = plot_pairplot(df_raw)
        st.image(path, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════
# PAGE 3 — Model Performance
# ══════════════════════════════════════════════════════════════════════
elif page == "🤖  Model Performance":
    st.markdown("""
    <div class="page-header">
      <div class="page-title">🤖 Model <span class="accent">Performance</span></div>
      <div class="page-sub">Random Forest Classifier — 80% train / 20% test split.</div>
    </div>
    """, unsafe_allow_html=True)

    st.metric("Test Set Accuracy", f"{accuracy * 100:.2f}%", delta="Random Forest · 100 trees")
    st.markdown("")

    tab1, tab2, tab3 = st.tabs(["Feature Importance", "Confusion Matrix", "Classification Report"])

    with tab1:
        st.markdown('<div class="section-label">Gini Importance per Feature</div>', unsafe_allow_html=True)
        path = os.path.join(PLOTS_DIR, "feature_importance.png")
        if not os.path.exists(path):
            path = plot_feature_importance(clf, FEATURE_COLS)
        st.image(path, use_container_width=True)
        st.markdown("""
        <div class="success-box">
        <strong>Key insights:</strong><br>
        • <strong>Rainfall</strong> &amp; <strong>Humidity</strong> dominate — they gate which crops can survive.<br>
        • <strong>Nitrogen (N)</strong> is the leading soil nutrient signal.<br>
        • <strong>pH</strong> acts as a threshold gate — extreme values restrict most crops.<br>
        • All 7 features contribute; the forest uses each one.
        </div>
        """, unsafe_allow_html=True)

    with tab2:
        st.markdown('<div class="section-label">Predicted vs Actual Labels</div>', unsafe_allow_html=True)
        path = os.path.join(PLOTS_DIR, "confusion_matrix.png")
        if not os.path.exists(path):
            df_enc, le = encode_labels(df_raw)
            X, y = split_features_target(df_enc)
            X_tr, X_te, _, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            _, X_te_sc, _ = normalize_features(X_tr, X_te)
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(y_te, clf.predict(X_te_sc))
            path = plot_confusion_matrix(cm, list(label_encoder.classes_))
        st.image(path, use_container_width=True)
        st.markdown('<div class="info-box">Diagonal cells = correct predictions. Off-diagonal = misclassifications.</div>', unsafe_allow_html=True)

    with tab3:
        st.markdown('<div class="section-label">Per-class Precision · Recall · F1</div>', unsafe_allow_html=True)
        df_enc, le = encode_labels(df_raw)
        X, y = split_features_target(df_enc)
        X_tr, X_te, _, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        X_tr_sc, X_te_sc, _ = normalize_features(X_tr, X_te)
        from sklearn.metrics import classification_report
        report = classification_report(
            y_te, clf.predict(X_te_sc),
            target_names=label_encoder.classes_,
            digits=4, output_dict=True,
        )
        report_df = pd.DataFrame(report).transpose().round(4)
        st.dataframe(report_df, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════
# PAGE 4 — About
# ══════════════════════════════════════════════════════════════════════
elif page == "📖  About":
    st.markdown("""
    <div class="page-header">
      <div class="page-title">📖 About <span class="accent">This Project</span></div>
      <div class="page-sub">Architecture, ML pipeline, and usage documentation.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    ### What is CropAI?

    **CropAI** uses a Random Forest Classifier to recommend the best crop to grow based on
    seven soil nutrient and climate features. It achieves **94.77% test accuracy** across 22 crop classes.
    """)

    st.markdown('<div class="section-label">Input Features</div>', unsafe_allow_html=True)
    st.markdown("""
    | Feature | Description | Unit |
    |---|---|---|
    | **N** | Nitrogen content in soil | kg/ha |
    | **P** | Phosphorus content in soil | kg/ha |
    | **K** | Potassium content in soil | kg/ha |
    | **Temperature** | Ambient air temperature | °C |
    | **Humidity** | Relative humidity | % |
    | **pH** | Soil acidity / alkalinity | 0–14 |
    | **Rainfall** | Annual rainfall | mm |
    """)

    st.markdown('<div class="section-label" style="margin-top:1.5rem">Crops Covered</div>', unsafe_allow_html=True)
    crops = ["apple", "banana", "blackgram", "chickpea", "coconut", "coffee",
             "cotton", "grapes", "jute", "kidneybeans", "lentil", "maize",
             "mango", "mothbeans", "mungbean", "muskmelon", "orange", "papaya",
             "pigeonpeas", "pomegranate", "rice", "watermelon"]
    pills_html = '<div class="feat-grid">' + "".join(f'<span class="feat-pill">{c}</span>' for c in crops) + '</div>'
    st.markdown(pills_html, unsafe_allow_html=True)

    st.markdown('<div class="section-label" style="margin-top:1.5rem">ML Pipeline</div>', unsafe_allow_html=True)
    st.markdown("""
    1. Load dataset (2,200 samples × 8 columns)
    2. Handle missing values — median / mode imputation
    3. Label-encode crop names with `LabelEncoder`
    4. Stratified 80 / 20 train-test split
    5. MinMax normalisation (fit on train only)
    6. Random Forest (`n_estimators=100`, `n_jobs=-1`)
    7. Evaluate — accuracy, confusion matrix, classification report
    8. Persist model, encoder & scaler via **pickle**
    """)

    st.markdown('<div class="section-label" style="margin-top:1.5rem">Usage</div>', unsafe_allow_html=True)
    st.code("# Web interface\nstreamlit run crop_recommendation/app.py\n\n# CLI mode\npython crop_recommendation/main.py", language="bash")

    st.markdown('<div class="section-label" style="margin-top:1.5rem">Project Structure</div>', unsafe_allow_html=True)
    st.code("""crop_recommendation/
├── data/
│   ├── Crop_recommendation.csv
│   └── generate_dataset.py
├── models/
│   ├── random_forest_model.pkl
│   ├── label_encoder.pkl
│   └── scaler.pkl
├── plots/          ← all visualisation PNGs
├── data_loader.py  ← load · preprocess
├── eda.py          ← EDA visualisations
├── model.py        ← train · evaluate · persist
├── main.py         ← CLI entry point
└── app.py          ← this Streamlit UI""", language="text")
