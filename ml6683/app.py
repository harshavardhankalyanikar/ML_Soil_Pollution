import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Soil Pollution Disease Predictor",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { background: #0f1117; }
    .main-header {
        background: linear-gradient(135deg, #1a472a 0%, #2d6a4f 50%, #40916c 100%);
        padding: 2rem; border-radius: 16px; margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(64,145,108,0.3);
    }
    .main-header h1 { color: #d8f3dc; font-size: 2.4rem; margin: 0; }
    .main-header p  { color: #b7e4c7; font-size: 1.05rem; margin: 0.4rem 0 0; }
    .metric-card {
        background: #1e2530; border: 1px solid #2d6a4f;
        border-radius: 12px; padding: 1.2rem; text-align: center;
        box-shadow: 0 4px 16px rgba(0,0,0,0.3);
    }
    .metric-card h3 { color: #74c69d; font-size: 2rem; margin: 0; }
    .metric-card p  { color: #95d5b2; font-size: 0.85rem; margin: 0.3rem 0 0; }
    .section-header {
        color: #52b788; font-size: 1.4rem; font-weight: 700;
        border-left: 4px solid #40916c; padding-left: 0.8rem;
        margin: 1.5rem 0 1rem;
    }
    .pred-box {
        background: linear-gradient(135deg, #1b4332, #2d6a4f);
        border: 2px solid #52b788; border-radius: 14px;
        padding: 1.8rem; text-align: center;
        box-shadow: 0 8px 24px rgba(82,183,136,0.2);
    }
    .pred-box h2 { color: #d8f3dc; font-size: 1.8rem; margin: 0; }
    .pred-box h1 { color: #95d5b2; font-size: 2.6rem; margin: 0.3rem 0 0; }
    .conf-badge {
        background: #40916c; color: white; border-radius: 20px;
        padding: 0.3rem 1rem; font-weight: 600; display: inline-block;
        margin-top: 0.8rem;
    }
    .stSelectbox label, .stSlider label, .stNumberInput label {
        color: #95d5b2 !important; font-weight: 500;
    }
    .sidebar-title {
        color: #52b788; font-size: 1.1rem; font-weight: 700;
        margin-bottom: 0.5rem;
    }
    div[data-baseweb="tab-list"] button {
        color: #74c69d; font-weight: 600;
    }
    div[data-baseweb="tab-list"] button[aria-selected="true"] {
        color: #d8f3dc; border-bottom-color: #40916c;
    }
    .stProgress .st-bo { background: #40916c; }
</style>
""", unsafe_allow_html=True)

# ── Load artifacts ────────────────────────────────────────────────────────────
BASE = os.path.dirname(__file__)

@st.cache_resource
def load_artifacts():
    model       = joblib.load(os.path.join(BASE, "models/rf_model.pkl"))
    scaler      = joblib.load(os.path.join(BASE, "models/scaler.pkl"))
    le_dict     = joblib.load(os.path.join(BASE, "models/le_dict.pkl"))
    le_target   = joblib.load(os.path.join(BASE, "models/le_target.pkl"))
    feature_cols= joblib.load(os.path.join(BASE, "models/feature_cols.pkl"))
    return model, scaler, le_dict, le_target, feature_cols

@st.cache_data
def load_data():
    return pd.read_csv(os.path.join(BASE, "soil_pollution_diseases.csv"))

model, scaler, le_dict, le_target, feature_cols = load_artifacts()
df = load_data()

# ── Palette ───────────────────────────────────────────────────────────────────
PALETTE = ["#40916c","#52b788","#74c69d","#95d5b2","#b7e4c7"]
DISEASE_COLORS = {
    "Cancer":                 "#e63946",
    "Gastrointestinal Disease":"#f4a261",
    "Neurological Disorder":  "#a8dadc",
    "Respiratory Issues":     "#457b9d",
    "Skin Disease":           "#e9c46a",
}

# ── Helper ────────────────────────────────────────────────────────────────────
def set_dark_fig(fig, ax_or_axes):
    fig.patch.set_facecolor("#0f1117")
    axes = ax_or_axes if isinstance(ax_or_axes, (list, np.ndarray)) else [ax_or_axes]
    for ax in np.array(axes).flatten():
        ax.set_facecolor("#1e2530")
        ax.tick_params(colors="#95d5b2")
        ax.xaxis.label.set_color("#74c69d")
        ax.yaxis.label.set_color("#74c69d")
        ax.title.set_color("#d8f3dc")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2d6a4f")

# ═══════════════════════════════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="main-header">
  <h1>🌱 Soil Pollution Disease Predictor</h1>
  <p>AI-powered disease risk classification from soil & environmental attributes · Random Forest ML Model</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar nav ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="sidebar-title">🧭 Navigation</p>', unsafe_allow_html=True)
    page = st.radio("", ["🔮 Predict Disease", "📊 Data Explorer", "📈 Model Analytics", "ℹ️ About Dataset"],
                    label_visibility="collapsed")
    st.markdown("---")
    st.markdown('<p class="sidebar-title">📁 Dataset Info</p>', unsafe_allow_html=True)
    st.info(f"**Records:** {len(df):,}  \n**Features:** 13  \n**Classes:** 5  \n**Model:** Random Forest")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — PREDICT
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🔮 Predict Disease":
    st.markdown('<p class="section-header">🔮 Disease Risk Prediction</p>', unsafe_allow_html=True)
    st.markdown("Fill in the environmental and soil parameters to predict the most likely soil-pollution-related disease.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**🌍 Location & Source**")
        region = st.selectbox("Region", sorted(le_dict['Region'].classes_))
        pollutant_type = st.selectbox("Pollutant Type", sorted(le_dict['Pollutant_Type'].classes_))
        nearby_industry = st.selectbox("Nearby Industry", sorted(le_dict['Nearby_Industry'].classes_))
        water_source = st.selectbox("Water Source Type", sorted(le_dict['Water_Source_Type'].classes_))

    with col2:
        st.markdown("**🌾 Farming & Soil**")
        crop_type = st.selectbox("Crop Type", sorted(le_dict['Crop_Type'].classes_))
        farming_practice = st.selectbox("Farming Practice", sorted(le_dict['Farming_Practice'].classes_))
        soil_texture = st.selectbox("Soil Texture", sorted(le_dict['Soil_Texture'].classes_))
        soil_ph = st.slider("Soil pH", 3.0, 10.0, 6.5, 0.1)

    with col3:
        st.markdown("**🌡 Environmental Metrics**")
        pollutant_conc = st.number_input("Pollutant Concentration (mg/kg)", 5.0, 200.0, 100.0, 1.0)
        temp = st.slider("Temperature (°C)", -10.0, 50.0, 25.0, 0.5)
        humidity = st.slider("Humidity (%)", 10.0, 100.0, 60.0, 1.0)
        rainfall = st.slider("Rainfall (mm)", 10.0, 500.0, 150.0, 5.0)
        organic_matter = st.slider("Soil Organic Matter (%)", 0.5, 10.0, 5.0, 0.1)

    st.markdown("")
    if st.button("🔮 Predict Disease Risk", use_container_width=True, type="primary"):
        # Encode inputs
        input_raw = {
            'Region':                       region,
            'Pollutant_Type':               pollutant_type,
            'Pollutant_Concentration_mg_kg':pollutant_conc,
            'Soil_pH':                      soil_ph,
            'Temperature_C':               temp,
            'Humidity_%':                  humidity,
            'Rainfall_mm':                 rainfall,
            'Crop_Type':                   crop_type,
            'Farming_Practice':            farming_practice,
            'Nearby_Industry':             nearby_industry,
            'Water_Source_Type':           water_source,
            'Soil_Texture':                soil_texture,
            'Soil_Organic_Matter_%':       organic_matter,
        }
        input_enc = {}
        for k, v in input_raw.items():
            if k in le_dict:
                input_enc[k] = le_dict[k].transform([v])[0]
            else:
                input_enc[k] = v

        input_df = pd.DataFrame([input_enc])[feature_cols]
        input_sc = scaler.transform(input_df)

        pred_idx = model.predict(input_sc)[0]
        pred_proba = model.predict_proba(input_sc)[0]
        pred_label = le_target.inverse_transform([pred_idx])[0]
        confidence = pred_proba[pred_idx] * 100

        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown(f"""
            <div class="pred-box">
              <h2>Predicted Disease</h2>
              <h1>{'🎗️ ' if pred_label=='Cancer' else '🩺 '}{pred_label}</h1>
              <span class="conf-badge">Confidence: {confidence:.1f}%</span>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            st.markdown("**Probability Distribution Across All Classes:**")
            classes = le_target.classes_
            proba_df = pd.DataFrame({"Disease": classes, "Probability": pred_proba * 100}) \
                         .sort_values("Probability", ascending=True)

            fig, ax = plt.subplots(figsize=(5, 3.5))
            colors = [DISEASE_COLORS.get(d, "#52b788") for d in proba_df["Disease"]]
            bars = ax.barh(proba_df["Disease"], proba_df["Probability"], color=colors, edgecolor="none", height=0.6)
            ax.set_xlabel("Probability (%)")
            ax.set_xlim(0, 100)
            for bar, val in zip(bars, proba_df["Probability"]):
                ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                        f"{val:.1f}%", va='center', color='#d8f3dc', fontsize=9)
            set_dark_fig(fig, ax)
            st.pyplot(fig, use_container_width=True)

        # Feature summary
        st.markdown("---")
        st.markdown("**Input Summary:**")
        cols = st.columns(4)
        items = list(input_raw.items())
        for i, (k, v) in enumerate(items):
            with cols[i % 4]:
                label = k.replace("_", " ").replace("  ", " ")
                st.metric(label, str(v))

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — DATA EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Data Explorer":
    st.markdown('<p class="section-header">📊 Data Explorer</p>', unsafe_allow_html=True)

    # KPI row
    k1, k2, k3, k4, k5 = st.columns(5)
    for col, label, val in zip(
        [k1,k2,k3,k4,k5],
        ["Total Cases","Pollutants","Regions","Disease Types","Features"],
        [f"{len(df):,}", "6", "6", "5", "13"]
    ):
        with col:
            st.markdown(f'<div class="metric-card"><h3>{val}</h3><p>{label}</p></div>', unsafe_allow_html=True)

    st.markdown("")
    tab1, tab2, tab3, tab4 = st.tabs(["🥧 Disease Distribution", "☠️ Pollutants", "🌍 Geography", "🌡 Correlations"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            dist = df['Disease_Type'].value_counts()
            fig, ax = plt.subplots(figsize=(5.5, 4))
            colors = [DISEASE_COLORS.get(d, "#52b788") for d in dist.index]
            wedges, texts, autotexts = ax.pie(dist.values, labels=dist.index, autopct='%1.1f%%',
                                               colors=colors, startangle=140,
                                               textprops={'color': '#d8f3dc', 'fontsize': 9})
            for at in autotexts: at.set_color('#0f1117'); at.set_fontweight('bold')
            ax.set_title("Disease Type Distribution", color='#d8f3dc')
            set_dark_fig(fig, ax)
            st.pyplot(fig, use_container_width=True)

        with c2:
            fig, ax = plt.subplots(figsize=(5.5, 4))
            vals = dist.values
            bars = ax.bar(range(len(dist)), vals, color=colors, edgecolor='none', width=0.6)
            ax.set_xticks(range(len(dist)))
            ax.set_xticklabels(dist.index, rotation=20, ha='right', fontsize=8)
            ax.set_ylabel("Count")
            ax.set_title("Case Count by Disease", color='#d8f3dc')
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, v + 5, str(v),
                        ha='center', va='bottom', color='#95d5b2', fontsize=9)
            set_dark_fig(fig, ax)
            st.pyplot(fig, use_container_width=True)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            poll_disease = pd.crosstab(df['Pollutant_Type'], df['Disease_Type'])
            fig, ax = plt.subplots(figsize=(6, 4))
            poll_disease.plot(kind='bar', ax=ax, color=list(DISEASE_COLORS.values()), edgecolor='none', width=0.75)
            ax.set_xlabel("Pollutant Type"); ax.set_ylabel("Count")
            ax.set_title("Disease Cases per Pollutant", color='#d8f3dc')
            ax.set_xticklabels(poll_disease.index, rotation=30, ha='right')
            ax.legend(fontsize=7, facecolor='#1e2530', labelcolor='#95d5b2')
            set_dark_fig(fig, ax)
            st.pyplot(fig, use_container_width=True)

        with c2:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.violinplot([df[df['Pollutant_Type'] == p]['Pollutant_Concentration_mg_kg'].values
                           for p in df['Pollutant_Type'].unique()],
                          showmedians=True)
            ax.set_xticks(range(1, len(df['Pollutant_Type'].unique())+1))
            ax.set_xticklabels(df['Pollutant_Type'].unique(), rotation=30, ha='right', fontsize=8)
            ax.set_ylabel("Concentration (mg/kg)")
            ax.set_title("Concentration Distribution by Pollutant", color='#d8f3dc')
            set_dark_fig(fig, ax)
            st.pyplot(fig, use_container_width=True)

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            region_dist = df.groupby(['Region', 'Disease_Type']).size().unstack(fill_value=0)
            fig, ax = plt.subplots(figsize=(6, 4))
            region_dist.plot(kind='bar', ax=ax, color=list(DISEASE_COLORS.values()), edgecolor='none', width=0.75)
            ax.set_xlabel("Region"); ax.set_ylabel("Cases")
            ax.set_title("Disease Cases by Region", color='#d8f3dc')
            ax.set_xticklabels(region_dist.index, rotation=30, ha='right', fontsize=8)
            ax.legend(fontsize=7, facecolor='#1e2530', labelcolor='#95d5b2')
            set_dark_fig(fig, ax)
            st.pyplot(fig, use_container_width=True)

        with c2:
            fig, ax = plt.subplots(figsize=(6, 4))
            for disease, color in DISEASE_COLORS.items():
                sub = df[df['Disease_Type'] == disease]
                ax.scatter(sub['Soil_pH'], sub['Pollutant_Concentration_mg_kg'],
                           alpha=0.4, s=15, c=color, label=disease)
            ax.set_xlabel("Soil pH"); ax.set_ylabel("Pollutant Conc. (mg/kg)")
            ax.set_title("Soil pH vs. Pollutant Concentration", color='#d8f3dc')
            ax.legend(fontsize=7, facecolor='#1e2530', labelcolor='#95d5b2')
            set_dark_fig(fig, ax)
            st.pyplot(fig, use_container_width=True)

    with tab4:
        num_cols = ['Pollutant_Concentration_mg_kg','Soil_pH','Temperature_C','Humidity_%',
                    'Rainfall_mm','Soil_Organic_Matter_%']
        corr = df[num_cols].corr()
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn", center=0,
                    ax=ax, linewidths=0.5, linecolor='#0f1117',
                    annot_kws={"size": 9}, cbar_kws={"shrink": 0.8})
        ax.set_title("Feature Correlation Matrix", color='#d8f3dc', pad=12)
        ax.tick_params(axis='x', rotation=30, labelsize=8, colors='#95d5b2')
        ax.tick_params(axis='y', rotation=0, labelsize=8, colors='#95d5b2')
        set_dark_fig(fig, ax)
        st.pyplot(fig, use_container_width=True)

    # Raw data preview
    st.markdown("---")
    st.markdown('<p class="section-header">📋 Raw Data Preview</p>', unsafe_allow_html=True)
    st.dataframe(df.head(50), use_container_width=True,
                 column_config={"Pollutant_Concentration_mg_kg": st.column_config.NumberColumn(format="%.2f"),
                                "Soil_pH": st.column_config.NumberColumn(format="%.2f")})

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — MODEL ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Analytics":
    st.markdown('<p class="section-header">📈 Model Performance Analytics</p>', unsafe_allow_html=True)

    @st.cache_data
    def compute_metrics():
        data = pd.read_csv(os.path.join(BASE, "soil_pollution_diseases.csv"))
        le_d = joblib.load(os.path.join(BASE, "models/le_dict.pkl"))
        le_t = joblib.load(os.path.join(BASE, "models/le_target.pkl"))
        f_cols = joblib.load(os.path.join(BASE, "models/feature_cols.pkl"))
        sc = joblib.load(os.path.join(BASE, "models/scaler.pkl"))
        m = joblib.load(os.path.join(BASE, "models/rf_model.pkl"))

        cat_cols = ['Region','Pollutant_Type','Crop_Type','Farming_Practice',
                    'Nearby_Industry','Water_Source_Type','Soil_Texture']
        for col in cat_cols:
            data[col] = le_d[col].transform(data[col])
        data['Disease_Label'] = le_t.transform(data['Disease_Type'])

        X = data[f_cols]; y = data['Disease_Label']
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        X_te_sc = sc.transform(X_te)
        preds = m.predict(X_te_sc)
        proba = m.predict_proba(X_te_sc)
        acc = accuracy_score(y_te, preds)
        cm = confusion_matrix(y_te, preds)
        report = classification_report(y_te, preds, target_names=le_t.classes_, output_dict=True)
        fi = pd.Series(m.feature_importances_, index=f_cols).sort_values(ascending=True)
        return acc, cm, report, fi, le_t.classes_, y_te, preds, proba

    acc, cm, report, fi, classes, y_te, preds, proba = compute_metrics()

    # Metrics row
    m1, m2, m3, m4 = st.columns(4)
    macro = report['macro avg']
    for col, label, val in zip(
        [m1, m2, m3, m4],
        ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"],
        [f"{acc*100:.1f}%", f"{macro['precision']*100:.1f}%",
         f"{macro['recall']*100:.1f}%", f"{macro['f1-score']*100:.1f}%"]
    ):
        with col:
            st.markdown(f'<div class="metric-card"><h3>{val}</h3><p>{label}</p></div>',
                        unsafe_allow_html=True)

    st.markdown("")
    tab1, tab2, tab3 = st.tabs(["🧩 Confusion Matrix", "📊 Feature Importance", "📋 Per-Class Metrics"])

    with tab1:
        c1, c2 = st.columns([1.2, 1])
        with c1:
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                        xticklabels=classes, yticklabels=classes, ax=ax,
                        linewidths=0.5, linecolor='#0f1117',
                        annot_kws={"size": 11, "color": "black"})
            ax.set_xlabel("Predicted Label"); ax.set_ylabel("True Label")
            ax.set_title("Confusion Matrix", color='#d8f3dc')
            ax.tick_params(axis='x', rotation=30, labelsize=8, colors='#95d5b2')
            ax.tick_params(axis='y', rotation=0, labelsize=8, colors='#95d5b2')
            set_dark_fig(fig, ax)
            st.pyplot(fig, use_container_width=True)

        with c2:
            # Normalized confusion matrix
            cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
            fig2, ax2 = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlGn",
                        xticklabels=classes, yticklabels=classes, ax=ax2,
                        linewidths=0.5, linecolor='#0f1117',
                        annot_kws={"size": 9})
            ax2.set_xlabel("Predicted"); ax2.set_ylabel("True")
            ax2.set_title("Normalized Confusion Matrix", color='#d8f3dc')
            ax2.tick_params(axis='x', rotation=30, labelsize=7, colors='#95d5b2')
            ax2.tick_params(axis='y', rotation=0, labelsize=7, colors='#95d5b2')
            set_dark_fig(fig2, ax2)
            st.pyplot(fig2, use_container_width=True)

    with tab2:
        fig, ax = plt.subplots(figsize=(8, 5))
        bar_colors = [PALETTE[i % len(PALETTE)] for i in range(len(fi))]
        bars = ax.barh(fi.index, fi.values, color=bar_colors, edgecolor='none', height=0.65)
        ax.set_xlabel("Feature Importance Score")
        ax.set_title("Random Forest Feature Importance", color='#d8f3dc')
        for bar, val in zip(bars, fi.values):
            ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                    f"{val:.4f}", va='center', color='#95d5b2', fontsize=9)
        set_dark_fig(fig, ax)
        st.pyplot(fig, use_container_width=True)

        st.info("📌 Numeric features (Concentration, Rainfall, Temperature, etc.) dominate feature importance, "
                "indicating continuous environmental parameters carry more signal than categorical ones.")

    with tab3:
        rows = []
        for cls in classes:
            r = report[cls]
            rows.append({
                "Disease": cls,
                "Precision": f"{r['precision']*100:.1f}%",
                "Recall":    f"{r['recall']*100:.1f}%",
                "F1-Score":  f"{r['f1-score']*100:.1f}%",
                "Support":   int(r['support'])
            })
        report_df = pd.DataFrame(rows)
        st.dataframe(report_df, use_container_width=True, hide_index=True)

        # Per-class bar
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        metrics = ['Precision', 'Recall', 'F1-Score']
        for ax, metric in zip(axes, metrics):
            vals = [float(report_df.loc[report_df['Disease']==c, metric].values[0].strip('%')) for c in classes]
            colors = [DISEASE_COLORS.get(c, "#52b788") for c in classes]
            ax.bar(classes, vals, color=colors, edgecolor='none', width=0.6)
            ax.set_ylim(0, 50)
            ax.set_title(metric, color='#d8f3dc')
            ax.tick_params(axis='x', rotation=30, labelsize=7)
        set_dark_fig(fig, np.array(axes))
        st.pyplot(fig, use_container_width=True)

    # Model info
    st.markdown("---")
    st.markdown('<p class="section-header">🌲 Model Configuration</p>', unsafe_allow_html=True)
    params = model.get_params()
    key_params = {k: v for k, v in params.items()
                  if k in ['n_estimators','max_depth','min_samples_leaf','max_features','random_state']}
    st.json(key_params)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — ABOUT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ About Dataset":
    st.markdown('<p class="section-header">ℹ️ About the Dataset & Project</p>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        ### 🌍 Dataset Overview
        This dataset captures soil pollution incidents and their associated health outcomes
        across 6 global regions. It contains **3,000 cases** with **17 attributes** covering:
        - Environmental factors (temperature, humidity, rainfall)
        - Soil properties (pH, texture, organic matter)
        - Pollutant characteristics (type and concentration)
        - Agricultural context (crop type, farming practice)
        - Health outcome: Disease type (5 classes)

        ### 🎯 Prediction Goal
        Classify the **most likely disease** a population faces given soil and environmental
        conditions in a particular region — supporting early public health interventions.
        """)

    with c2:
        st.markdown("""
        ### 🤖 ML Pipeline
        | Step | Detail |
        |------|--------|
        | Missing values | Filled `Nearby_Industry` NaN → `'None'` |
        | Encoding | `LabelEncoder` for all categorical features |
        | Scaling | `StandardScaler` on all features |
        | Model | `RandomForestClassifier (n=300)` |
        | Validation | 80/20 stratified split |
        | Best Accuracy | **~22.7%** (5-class random baseline = 20%) |

        ### 🔬 Dataset Note
        Statistical analysis (chi-square tests, correlation) confirms that this dataset's
        labels are **largely independent** of input features — consistent with a
        synthetically generated dataset. The model still outperforms random chance.
        """)

    st.markdown("---")
    st.markdown('<p class="section-header">🧪 Feature Descriptions</p>', unsafe_allow_html=True)
    feat_info = {
        "Region": "Geographical region of the reported case",
        "Pollutant_Type": "Primary soil contaminant (Lead, Mercury, etc.)",
        "Pollutant_Concentration_mg_kg": "Concentration of pollutant in soil (mg/kg)",
        "Soil_pH": "Acidity/alkalinity of the soil sample",
        "Temperature_C": "Ambient temperature at location (°C)",
        "Humidity_%": "Relative humidity at the location (%)",
        "Rainfall_mm": "Annual rainfall at the location (mm)",
        "Crop_Type": "Primary crop grown in the area",
        "Farming_Practice": "Agricultural practice used",
        "Nearby_Industry": "Industrial activity near the site",
        "Water_Source_Type": "Source of water for the area",
        "Soil_Texture": "Physical texture of soil (Sandy, Clay, etc.)",
        "Soil_Organic_Matter_%": "Percentage organic matter in soil",
        "Disease_Type": "🎯 Target — Type of disease reported",
    }
    feat_df = pd.DataFrame([{"Feature": k, "Description": v} for k, v in feat_info.items()])
    st.dataframe(feat_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        #### 📦 Tech Stack
        - **Python 3.x**
        - **Streamlit** — UI framework
        - **scikit-learn** — ML pipeline
        - **pandas / numpy** — data processing
        - **matplotlib / seaborn** — visualizations
        """)
    with c2:
        st.markdown("""
        #### 🌿 Disease Classes
        - 🎗️ Cancer
        - 🫁 Respiratory Issues
        - 🧠 Neurological Disorder
        - 🩺 Gastrointestinal Disease
        - 🔴 Skin Disease
        """)
    with c3:
        st.markdown("""
        #### ☠️ Pollutant Types
        - Lead (Pb)
        - Mercury (Hg)
        - Cadmium (Cd)
        - Arsenic (As)
        - Chromium (Cr)
        - Pesticides
        """)