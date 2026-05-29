# ============================================================
#   CREDIT CARD FRAUD DETECTION — Streamlit Dashboard
#   Final Year Project | Data Analytics
# ============================================================
#
#   Run: streamlit run app.py
#
#   Make sure creditcard.csv is in the same folder.
#   Install: pip install streamlit pandas numpy scikit-learn
#            xgboost imbalanced-learn matplotlib seaborn plotly
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve, f1_score,
    precision_score, recall_score
)
from imblearn.over_sampling import SMOTE

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1rem;
        color: #6c757d;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
    }
    .fraud-alert {
        background-color: #ffe0e0;
        border-left: 5px solid #e74c3c;
        padding: 1rem 1.2rem;
        border-radius: 6px;
        font-size: 1.1rem;
        font-weight: 600;
        color: #c0392b;
    }
    .safe-alert {
        background-color: #e0f7ea;
        border-left: 5px solid #2ecc71;
        padding: 1rem 1.2rem;
        border-radius: 6px;
        font-size: 1.1rem;
        font-weight: 600;
        color: #1a7a3f;
    }
    .section-header {
        font-size: 1.3rem;
        font-weight: 600;
        color: #2c3e50;
        border-bottom: 2px solid #667eea;
        padding-bottom: 0.3rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD & CACHE DATA
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv('creditcard.csv')
    return df

@st.cache_resource
def train_models(df):
    scaler_amount = StandardScaler()
    scaler_time   = StandardScaler()
    df = df.copy()
    df['Amount_scaled'] = scaler_amount.fit_transform(df[['Amount']])
    df['Time_scaled']   = scaler_time.fit_transform(df[['Time']])
    df.drop(['Amount', 'Time'], axis=1, inplace=True)

    X = df.drop('Class', axis=1)
    y = df['Class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest'      : RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'XGBoost'            : XGBClassifier(n_estimators=100, random_state=42,
                                              eval_metric='logloss', use_label_encoder=False)
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_sm, y_train_sm)
        y_pred      = model.predict(X_test)
        y_pred_prob = model.predict_proba(X_test)[:, 1]
        results[name] = {
            'model'    : model,
            'y_pred'   : y_pred,
            'y_prob'   : y_pred_prob,
            'precision': precision_score(y_test, y_pred),
            'recall'   : recall_score(y_test, y_pred),
            'f1'       : f1_score(y_test, y_pred),
            'roc_auc'  : roc_auc_score(y_test, y_pred_prob),
        }

    return results, X_test, y_test, X.columns.tolist(), scaler_amount, scaler_time

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/bank-card-front-side.png", width=80)
    st.markdown("## 🛡️ Fraud Detection")
    st.markdown("**Final Year Project**")
    st.markdown("*Data Analytics*")
    st.markdown("---")

    page = st.radio("Navigate", [
        "📊 Overview",
        "🔍 EDA",
        "🤖 Model Results",
        "🧪 Live Prediction"
    ])
    st.markdown("---")
    st.markdown("**Dataset:** Kaggle ULB")
    st.markdown("**Records:** 284,807")
    st.markdown("**Fraud rate:** 0.17%")

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
try:
    df = load_data()
    data_loaded = True
except FileNotFoundError:
    data_loaded = False

if not data_loaded:
    st.error("⚠️ `creditcard.csv` not found. Please place it in the same folder as `app.py`.")
    st.info("Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
    st.stop()

with st.spinner("Training models... (first run only, ~30 seconds)"):
    results, X_test, y_test, feature_names, scaler_amount, scaler_time = train_models(df)

best_model_name = max(results, key=lambda x: results[x]['roc_auc'])

# ═══════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ═══════════════════════════════════════════════
if page == "📊 Overview":
    st.markdown('<p class="main-title">🛡️ Credit Card Fraud Detection</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">End-to-end machine learning pipeline for detecting fraudulent transactions</p>', unsafe_allow_html=True)

    # Top KPI cards
    col1, col2, col3, col4 = st.columns(4)
    total       = len(df)
    fraud       = df['Class'].sum()
    normal      = total - fraud
    best_auc    = results[best_model_name]['roc_auc']

    col1.metric("📁 Total Transactions", f"{total:,}")
    col2.metric("✅ Normal", f"{normal:,}", f"{normal/total*100:.2f}%")
    col3.metric("🚨 Fraudulent", f"{fraud:,}", f"{fraud/total*100:.3f}%")
    col4.metric("🏆 Best ROC-AUC", f"{best_auc:.4f}", best_model_name)

    st.markdown("---")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<p class="section-header">📌 Project Pipeline</p>', unsafe_allow_html=True)
        steps = [
            ("1️⃣", "Data Collection",    "Kaggle Credit Card Fraud dataset"),
            ("2️⃣", "EDA",                "Class imbalance, distributions, correlations"),
            ("3️⃣", "Preprocessing",      "Scaling + SMOTE oversampling"),
            ("4️⃣", "Model Training",     "Logistic Regression, Random Forest, XGBoost"),
            ("5️⃣", "Evaluation",         "Confusion Matrix, ROC-AUC, F1-Score"),
            ("6️⃣", "Live Prediction",    "Predict fraud on new transactions"),
        ]
        for icon, title, desc in steps:
            st.markdown(f"{icon} **{title}** — {desc}")

    with col_b:
        st.markdown('<p class="section-header">📊 Model Scorecard</p>', unsafe_allow_html=True)
        scorecard = pd.DataFrame({
            'Model'    : list(results.keys()),
            'Precision': [f"{results[m]['precision']:.4f}" for m in results],
            'Recall'   : [f"{results[m]['recall']:.4f}"    for m in results],
            'F1-Score' : [f"{results[m]['f1']:.4f}"        for m in results],
            'ROC-AUC'  : [f"{results[m]['roc_auc']:.4f}"   for m in results],
        })
        st.dataframe(scorecard, use_container_width=True, hide_index=True)
        st.success(f"🏆 Best Model: **{best_model_name}** with ROC-AUC = {best_auc:.4f}")

# ═══════════════════════════════════════════════
# PAGE 2 — EDA
# ═══════════════════════════════════════════════
elif page == "🔍 EDA":
    st.markdown('<p class="main-title">🔍 Exploratory Data Analysis</p>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["Class Balance", "Amount Analysis", "Time Analysis", "Correlation"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            counts = df['Class'].value_counts().reset_index()
            counts.columns = ['Class', 'Count']
            counts['Class'] = counts['Class'].map({0: 'Normal', 1: 'Fraud'})
            fig = px.bar(counts, x='Class', y='Count',
                         color='Class',
                         color_discrete_map={'Normal': '#2ecc71', 'Fraud': '#e74c3c'},
                         title='Transaction Class Distribution',
                         text='Count')
            fig.update_traces(texttemplate='%{text:,}', textposition='outside')
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = px.pie(counts, values='Count', names='Class',
                         color='Class',
                         color_discrete_map={'Normal': '#2ecc71', 'Fraud': '#e74c3c'},
                         title='Fraud vs Normal (%)',
                         hole=0.4)
            st.plotly_chart(fig, use_container_width=True)

        st.info("⚠️ The dataset is **highly imbalanced** — only 0.17% fraud. This is why we use SMOTE and evaluate with F1/ROC-AUC instead of accuracy.")

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(df[df['Class'] == 0].sample(5000), x='Amount',
                               nbins=60, title='Normal Transaction Amounts',
                               color_discrete_sequence=['#2ecc71'])
            fig.update_layout(xaxis_range=[0, 1000])
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.histogram(df[df['Class'] == 1], x='Amount',
                               nbins=60, title='Fraud Transaction Amounts',
                               color_discrete_sequence=['#e74c3c'])
            st.plotly_chart(fig, use_container_width=True)

        col3, col4, col5 = st.columns(3)
        col3.metric("Avg Normal Amount",  f"${df[df['Class']==0]['Amount'].mean():.2f}")
        col4.metric("Avg Fraud Amount",   f"${df[df['Class']==1]['Amount'].mean():.2f}")
        col5.metric("Max Fraud Amount",   f"${df[df['Class']==1]['Amount'].max():.2f}")

    with tab3:
        df_sample = df.copy()
        df_sample['Hour']  = (df_sample['Time'] / 3600).astype(int)
        df_sample['Label'] = df_sample['Class'].map({0: 'Normal', 1: 'Fraud'})
        fig = px.histogram(df_sample, x='Hour', color='Label', nbins=48, barmode='overlay',
                           color_discrete_map={'Normal': '#3498db', 'Fraud': '#e74c3c'},
                           title='Transaction Frequency by Hour',
                           labels={'Hour': 'Hours since first transaction'})
        fig.update_layout(bargap=0.1)
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        top_feat = ['V1','V2','V3','V4','V10','V11','V12','V14','V17','Amount','Class']
        corr = df[top_feat].corr()
        fig = px.imshow(corr, text_auto='.2f', aspect='auto',
                        color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                        title='Feature Correlation Heatmap')
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════
# PAGE 3 — MODEL RESULTS
# ═══════════════════════════════════════════════
elif page == "🤖 Model Results":
    st.markdown('<p class="main-title">🤖 Model Evaluation Results</p>', unsafe_allow_html=True)

    selected_model = st.selectbox("Select a model to inspect:", list(results.keys()))
    r = results[selected_model]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Precision", f"{r['precision']:.4f}")
    col2.metric("Recall",    f"{r['recall']:.4f}")
    col3.metric("F1-Score",  f"{r['f1']:.4f}")
    col4.metric("ROC-AUC",   f"{r['roc_auc']:.4f}")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Confusion Matrix**")
        cm  = confusion_matrix(y_test, r['y_pred'])
        fig = px.imshow(cm, text_auto=True,
                        x=['Predicted Normal', 'Predicted Fraud'],
                        y=['Actual Normal',    'Actual Fraud'],
                        color_continuous_scale='Blues',
                        title=f'Confusion Matrix — {selected_model}')
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown("**ROC Curve**")
        fpr, tpr, _ = roc_curve(y_test, r['y_prob'])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines',
                                 name=f'AUC = {r["roc_auc"]:.4f}',
                                 line=dict(color='#667eea', width=2),
                                 fill='tozeroy', fillcolor='rgba(102,126,234,0.1)'))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines',
                                 name='Random',
                                 line=dict(color='gray', width=1, dash='dash')))
        fig.update_layout(title=f'ROC Curve — {selected_model}',
                          xaxis_title='False Positive Rate',
                          yaxis_title='True Positive Rate')
        st.plotly_chart(fig, use_container_width=True)

    # Feature importance (RF and XGBoost only)
    if selected_model in ['Random Forest', 'XGBoost']:
        st.markdown("**Feature Importance**")
        importances = r['model'].feature_importances_
        feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
        feat_df = feat_df.sort_values('Importance', ascending=False).head(15)
        fig = px.bar(feat_df, x='Importance', y='Feature', orientation='h',
                     color='Importance', color_continuous_scale='Viridis',
                     title=f'Top 15 Feature Importances — {selected_model}')
        fig.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)

    # Model comparison
    st.markdown("---")
    st.markdown("**All Models — Side-by-Side Comparison**")
    metrics_list = ['precision', 'recall', 'f1', 'roc_auc']
    compare_df = pd.DataFrame({
        'Model'    : list(results.keys()),
        'Precision': [results[m]['precision'] for m in results],
        'Recall'   : [results[m]['recall']    for m in results],
        'F1-Score' : [results[m]['f1']        for m in results],
        'ROC-AUC'  : [results[m]['roc_auc']   for m in results],
    })
    fig = px.bar(compare_df.melt(id_vars='Model', var_name='Metric', value_name='Score'),
                 x='Model', y='Score', color='Metric', barmode='group',
                 title='Model Comparison — All Metrics',
                 color_discrete_sequence=['#3498db','#2ecc71','#e74c3c','#9b59b6'])
    fig.update_layout(yaxis_range=[0, 1.1])
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════
# PAGE 4 — LIVE PREDICTION
# ═══════════════════════════════════════════════
elif page == "🧪 Live Prediction":
    st.markdown('<p class="main-title">🧪 Live Transaction Prediction</p>', unsafe_allow_html=True)
    st.markdown("Adjust the transaction features below and click **Predict** to check for fraud.")

    col_cfg, col_result = st.columns([2, 1])

    with col_cfg:
        selected = st.selectbox("Choose model for prediction:", list(results.keys()))

        st.markdown("**Transaction Details**")
        c1, c2 = st.columns(2)
        amount = c1.number_input("Transaction Amount (USD)", min_value=0.0, max_value=25000.0, value=150.0, step=10.0)
        time   = c2.number_input("Time (seconds from first txn)", min_value=0, max_value=172800, value=50000)

        st.markdown("**PCA Features (V1 – V10)**")
        cols = st.columns(5)
        v_vals = {}
        defaults = [-1.36, -0.07, 2.54, 1.38, -0.34, 0.46, 0.24, 0.10, 0.36, 0.09]
        for i in range(1, 11):
            v_vals[f'V{i}'] = cols[(i-1) % 5].number_input(
                f"V{i}", value=float(defaults[i-1]), format="%.2f", key=f"v{i}"
            )

        st.markdown("**PCA Features (V11 – V28)**")
        cols2 = st.columns(6)
        defaults2 = [-0.55, -0.62, -0.99, -0.31, 1.47, -0.47, 0.21, 0.03,
                     0.40, 0.25, -0.02, 0.28, -0.11, 0.07, 0.13, 0.01, 0.01, 0.00]
        for i in range(11, 29):
            v_vals[f'V{i}'] = cols2[(i-11) % 6].number_input(
                f"V{i}", value=float(defaults2[i-11]), format="%.2f", key=f"v{i}"
            )

        predict_btn = st.button("🔍 Predict Transaction", type="primary", use_container_width=True)

    with col_result:
        st.markdown("**Prediction Result**")

        if predict_btn:
            # Build input
            input_dict = {'Time': time, **{f'V{i}': v_vals[f'V{i}'] for i in range(1, 29)}, 'Amount': amount}
            input_df   = pd.DataFrame([input_dict])

            # Scale Amount and Time same way as training
            input_df['Amount_scaled'] = scaler_amount.transform(input_df[['Amount']])
            input_df['Time_scaled']   = scaler_time.transform(input_df[['Time']])
            input_df.drop(['Amount', 'Time'], axis=1, inplace=True)

            # Align columns
            input_df = input_df[feature_names]

            model      = results[selected]['model']
            prediction = model.predict(input_df)[0]
            prob_fraud  = model.predict_proba(input_df)[0][1]
            prob_normal = 1 - prob_fraud

            if prediction == 1:
                st.markdown(f'<div class="fraud-alert">🚨 FRAUD DETECTED<br/>Confidence: {prob_fraud*100:.1f}%</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="safe-alert">✅ LEGITIMATE<br/>Confidence: {prob_normal*100:.1f}%</div>',
                            unsafe_allow_html=True)

            st.markdown("---")

            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode  = "gauge+number",
                value = prob_fraud * 100,
                title = {'text': "Fraud Probability (%)"},
                gauge = {
                    'axis'  : {'range': [0, 100]},
                    'bar'   : {'color': '#e74c3c' if prediction == 1 else '#2ecc71'},
                    'steps' : [
                        {'range': [0, 30],  'color': '#d5f5e3'},
                        {'range': [30, 70], 'color': '#fef9e7'},
                        {'range': [70, 100],'color': '#fde8e8'},
                    ],
                    'threshold': {
                        'line' : {'color': 'black', 'width': 3},
                        'thickness': 0.75,
                        'value': 50
                    }
                }
            ))
            fig.update_layout(height=250, margin=dict(t=40, b=10, l=20, r=20))
            st.plotly_chart(fig, use_container_width=True)

            st.markdown(f"**Model:** {selected}")
            st.markdown(f"**Amount:** ${amount:.2f}")
            st.markdown(f"**Fraud prob.:** {prob_fraud:.4f}")
            st.markdown(f"**Normal prob.:** {prob_normal:.4f}")

        else:
            st.info("👈 Fill in the transaction details and click **Predict**.")

            # Show sample fraud values hint
            with st.expander("💡 Load a sample fraud transaction"):
                st.markdown("Set these V-values to simulate a known fraud case:")
                st.code("-1.36, 1.19, -0.73, 0.70, -0.82, ...", language="text")
                st.markdown("Then set **Amount = 2.69** and click Predict.")