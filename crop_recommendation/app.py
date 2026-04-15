"""
app.py
======
Streamlit web interface for the Crop Recommendation System.

Run with:
    streamlit run crop_recommendation/app.py
"""

import os
import sys
import subprocess
import numpy as np
import pandas as pd
import streamlit as st

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crop_recommendation.data_loader import (
    load_dataset,
    inspect_dataset,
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
    MODELS_DIR,
    PLOTS_DIR,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ── Import the dataset path constant correctly ───────────────────────────────
DATASET_PATH = os.path.join(os.path.dirname(__file__), "data", "Crop_recommendation.csv")

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title { font-size: 2.4rem; font-weight: 800; color: #2e7d32; }
    .sub-title   { font-size: 1.1rem; color: #555; margin-bottom: 1.5rem; }
    .metric-card {
        background: linear-gradient(135deg, #e8f5e9, #f1f8e9);
        border-radius: 12px; padding: 1rem 1.5rem;
        border-left: 5px solid #43a047;
    }
    .predict-result {
        background: linear-gradient(135deg, #1b5e20, #2e7d32);
        color: white; border-radius: 16px;
        padding: 1.5rem 2rem; text-align: center;
        font-size: 2rem; font-weight: 900; letter-spacing: 2px;
    }
    .section-header { color: #2e7d32; font-weight: 700; font-size: 1.3rem; }
</style>
""", unsafe_allow_html=True)

# ─── Helpers (cached) ─────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading dataset…")
def get_dataset():
    """Load (and if necessary generate) the crop dataset."""
    if not os.path.exists(DATASET_PATH):
        subprocess.run(
            [sys.executable,
             os.path.join(os.path.dirname(__file__), "data", "generate_dataset.py")],
            check=True,
        )
    df = load_dataset(DATASET_PATH)
    df = handle_missing_values(df)
    return df


@st.cache_resource(show_spinner="Training model…")
def get_trained_model():
    """
    Return (clf, label_encoder, scaler, accuracy, results).
    Tries to load from disk first; trains from scratch if not found.
    """
    try:
        clf, le, scaler = load_model()
        # We still need accuracy → quick re-evaluation on full test set
        df = get_dataset()
        df_enc, le2 = encode_labels(df)
        X, y = split_features_target(df_enc)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        X_train_sc, X_test_sc, _ = normalize_features(X_train, X_test)
        y_pred   = clf.predict(X_test_sc)
        accuracy = accuracy_score(y_test, y_pred)
        return clf, le, scaler, accuracy
    except FileNotFoundError:
        pass

    # Train fresh
    df = get_dataset()
    df_enc, le = encode_labels(df)
    X, y = split_features_target(df_enc)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train_sc, X_test_sc, scaler = normalize_features(X_train, X_test)
    clf = train_model(X_train_sc, y_train)
    results = evaluate_model(clf, X_test_sc, y_test, le)
    save_model(clf, le, scaler)
    return clf, le, scaler, results["accuracy"]

# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://em-content.zobj.net/source/apple/354/sheaf-of-rice_1f33e.png", width=70)
    st.markdown("## 🌾 Crop Advisor")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Home & Predict", "📊 EDA & Visualizations", "🤖 Model Performance", "📖 About"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Powered by Random Forest + scikit-learn")

# ─── Load data & model ─────────────────────────────────────────────────────────

df_raw = get_dataset()
clf, label_encoder, scaler, accuracy = get_trained_model()

# ════════════════════════════════════════════════════════════════════
# PAGE 1 — Home & Predict
# ════════════════════════════════════════════════════════════════════
if page == "🏠 Home & Predict":
    st.markdown('<p class="main-title">🌾 Crop Recommendation System</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-title">Enter your soil & climate values to discover the '
        'best crop for your field.</p>',
        unsafe_allow_html=True,
    )

    # KPI strip
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Model Accuracy", f"{accuracy * 100:.2f}%")
    col2.metric("Crops Covered", str(len(label_encoder.classes_)))
    col3.metric("Training Samples", f"{int(len(df_raw) * 0.8):,}")
    col4.metric("Features Used", str(len(FEATURE_COLS)))

    st.markdown("---")
    st.markdown('<p class="section-header">🔬 Enter Field Conditions</p>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        N           = st.slider("Nitrogen (N) — kg/ha",        0,   140,  80)
        P           = st.slider("Phosphorus (P) — kg/ha",      5,   145,  45)
        K           = st.slider("Potassium (K) — kg/ha",       5,   205,  40)
        temperature = st.slider("Temperature — °C",            8.0, 44.0, 25.0, step=0.5)
    with c2:
        humidity    = st.slider("Relative Humidity — %",      14.0, 100.0, 70.0, step=0.5)
        ph          = st.slider("Soil pH",                     3.5,   9.5,  6.5, step=0.1)
        rainfall    = st.slider("Rainfall — mm",              20.0, 300.0, 100.0, step=1.0)

    st.markdown("---")

    if st.button("🌱 Recommend Crop", use_container_width=True, type="primary"):
        crop, prob_dict = predict_crop(
            clf, label_encoder, scaler,
            [N, P, K, temperature, humidity, ph, rainfall]
        )
        st.markdown(
            f'<div class="predict-result">🌿 Recommended Crop: {crop.upper()}</div>',
            unsafe_allow_html=True,
        )
        st.markdown("")

        # Probability chart
        top_n = 8
        top_crops = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)[:top_n]
        prob_df = pd.DataFrame(top_crops, columns=["Crop", "Probability"])
        prob_df["Probability (%)"] = prob_df["Probability"] * 100

        st.markdown("##### Top Crop Probabilities")
        st.bar_chart(prob_df.set_index("Crop")["Probability (%)"], height=280)

        with st.expander("📋 Full probability table"):
            all_probs = pd.DataFrame(
                sorted(prob_dict.items(), key=lambda x: x[1], reverse=True),
                columns=["Crop", "Probability"],
            )
            all_probs["Probability (%)"] = (all_probs["Probability"] * 100).round(2)
            st.dataframe(all_probs.drop(columns="Probability"), use_container_width=True)

# ════════════════════════════════════════════════════════════════════
# PAGE 2 — EDA & Visualizations
# ════════════════════════════════════════════════════════════════════
elif page == "📊 EDA & Visualizations":
    st.markdown('<p class="main-title">📊 Exploratory Data Analysis</p>', unsafe_allow_html=True)
    st.markdown("Understand the dataset distribution, feature correlations, and class balance.")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Dataset Preview",
        "Crop Distribution",
        "Feature Distributions",
        "Correlation Heatmap",
        "Pairplot",
    ])

    with tab1:
        st.subheader("Dataset Preview")
        st.dataframe(df_raw.head(50), use_container_width=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Rows", f"{len(df_raw):,}")
        c2.metric("Total Columns", str(df_raw.shape[1]))
        c3.metric("Missing Values", str(df_raw.isnull().sum().sum()))
        st.subheader("Descriptive Statistics")
        st.dataframe(df_raw.describe().round(2), use_container_width=True)

    with tab2:
        st.subheader("Number of Records per Crop")
        path = os.path.join(PLOTS_DIR, "crop_distribution.png")
        if not os.path.exists(path):
            path = plot_crop_distribution(df_raw)
        st.image(path, use_container_width=True)

    with tab3:
        st.subheader("Distribution of Each Feature")
        path = os.path.join(PLOTS_DIR, "feature_distributions.png")
        if not os.path.exists(path):
            path = plot_feature_distributions(df_raw)
        st.image(path, use_container_width=True)

    with tab4:
        st.subheader("Correlation Heatmap")
        path = os.path.join(PLOTS_DIR, "correlation_heatmap.png")
        if not os.path.exists(path):
            path = plot_correlation_heatmap(df_raw)
        st.image(path, use_container_width=True)
        st.caption(
            "Values close to +1 / -1 indicate strong positive / negative correlation. "
            "Near 0 indicates little to no linear relationship."
        )

    with tab5:
        st.subheader("Pairplot (200-sample subset, coloured by crop)")
        with st.spinner("Generating pairplot (may take ~15 s)…"):
            path = os.path.join(PLOTS_DIR, "pairplot.png")
            if not os.path.exists(path):
                path = plot_pairplot(df_raw)
        st.image(path, use_container_width=True)

# ════════════════════════════════════════════════════════════════════
# PAGE 3 — Model Performance
# ════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":
    st.markdown('<p class="main-title">🤖 Model Performance</p>', unsafe_allow_html=True)
    st.markdown("Random Forest Classifier — trained on 80 % of the dataset, evaluated on 20 %.")

    st.metric("Test Accuracy", f"{accuracy * 100:.2f}%", delta="Random Forest")

    tab1, tab2, tab3 = st.tabs([
        "Feature Importance",
        "Confusion Matrix",
        "Classification Report",
    ])

    with tab1:
        st.subheader("Feature Importance (Gini Impurity)")
        path = os.path.join(PLOTS_DIR, "feature_importance.png")
        if not os.path.exists(path):
            path = plot_feature_importance(clf, FEATURE_COLS)
        st.image(path, use_container_width=True)
        st.markdown("""
**Interpretation:**
- **Rainfall** and **humidity** typically rank highest — they most strongly determine
  which crop can thrive.
- **Nitrogen (N)** is the dominant soil nutrient signal.
- **pH** acts as a gating factor — extreme pH restricts most crops.
- Lower-ranked features still contribute; the forest uses all of them.
        """)

    with tab2:
        st.subheader("Confusion Matrix")
        path = os.path.join(PLOTS_DIR, "confusion_matrix.png")
        if not os.path.exists(path):
            df_enc, le = encode_labels(df_raw)
            X, y = split_features_target(df_enc)
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            _, X_te_sc, _ = normalize_features(X_tr, X_te)
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(y_te, clf.predict(X_te_sc))
            path = plot_confusion_matrix(cm, list(label_encoder.classes_))
        st.image(path, use_container_width=True)
        st.caption("Diagonal = correct predictions. Off-diagonal = misclassifications.")

    with tab3:
        st.subheader("Classification Report")
        df_enc, le = encode_labels(df_raw)
        X, y = split_features_target(df_enc)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        X_tr_sc, X_te_sc, _ = normalize_features(X_tr, X_te)
        from sklearn.metrics import classification_report
        report = classification_report(
            y_te, clf.predict(X_te_sc),
            target_names=label_encoder.classes_,
            digits=4,
            output_dict=True,
        )
        report_df = pd.DataFrame(report).transpose().round(4)
        st.dataframe(report_df, use_container_width=True)

# ════════════════════════════════════════════════════════════════════
# PAGE 4 — About
# ════════════════════════════════════════════════════════════════════
elif page == "📖 About":
    st.markdown('<p class="main-title">📖 About This Project</p>', unsafe_allow_html=True)
    st.markdown("""
### Crop Recommendation System

This system uses a **Random Forest Classifier** to recommend the best crop to grow
based on soil nutrient levels and climate conditions.

#### 🌱 Input Features
| Feature | Description | Unit |
|---|---|---|
| N | Nitrogen content | kg/ha |
| P | Phosphorus content | kg/ha |
| K | Potassium content | kg/ha |
| Temperature | Ambient temperature | °C |
| Humidity | Relative humidity | % |
| pH | Soil acidity/alkalinity | 0–14 |
| Rainfall | Annual rainfall | mm |

#### 🌿 Crops Covered
22 crops including rice, maize, chickpea, kidney beans, lentil, pomegranate,
banana, mango, grapes, watermelon, apple, orange, papaya, coconut, cotton, jute,
coffee, and more.

#### 🔬 ML Pipeline
1. Load & inspect dataset
2. Handle missing values (median / mode imputation)
3. Label-encode crop names
4. 80/20 train-test split (stratified)
5. MinMax normalisation (fit on train only)
6. Random Forest with 100 trees
7. Evaluate: accuracy, confusion matrix, classification report
8. Persist model, encoder, scaler via **pickle**

#### 🖥️ Command-Line Mode
```bash
python crop_recommendation/main.py
```

#### 🌐 Web Mode (this interface)
```bash
streamlit run crop_recommendation/app.py
```

#### 📁 Project Structure
```
crop_recommendation/
├── data/
│   ├── Crop_recommendation.csv     ← dataset
│   └── generate_dataset.py         ← synthetic data generator
├── models/
│   ├── random_forest_model.pkl
│   ├── label_encoder.pkl
│   └── scaler.pkl
├── plots/
│   ├── correlation_heatmap.png
│   ├── feature_distributions.png
│   ├── pairplot.png
│   ├── crop_distribution.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
├── data_loader.py   ← loading, preprocessing
├── eda.py           ← EDA visualisations
├── model.py         ← training, evaluation, persistence
├── main.py          ← CLI entry point
└── app.py           ← Streamlit web app (this file)
```
    """)
