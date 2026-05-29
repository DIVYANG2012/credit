import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import sklearn.metrics
from imblearn.over_sampling import SMOTE

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
print("=" * 55)
print("  CREDIT CARD FRAUD DETECTION PIPELINE")
print("=" * 55)

df = pd.read_csv('creditcard.csv')

print(f"\n[1] Dataset loaded")
print(f"    Shape      : {df.shape}")
print(f"    Columns    : {list(df.columns[:5])} ... {list(df.columns[-3:])}")
print(f"    Missing    : {df.isnull().sum().sum()}")

# ─────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────
print("\n[2] Exploratory Data Analysis")

# Class distribution
fraud_count   = df['Class'].value_counts()
fraud_percent = df['Class'].value_counts(normalize=True) * 100
print(f"    Normal transactions : {fraud_count[0]} ({fraud_percent[0]:.2f}%)")
print(f"    Fraud  transactions : {fraud_count[1]} ({fraud_percent[1]:.2f}%)")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Credit Card Fraud Detection — EDA', fontsize=15, fontweight='bold')

# Plot 1: Class distribution
axes[0, 0].bar(['Normal (0)', 'Fraud (1)'], fraud_count.values,
               color=['#2ecc71', '#e74c3c'], edgecolor='white', linewidth=1.5)
axes[0, 0].set_title('Class Distribution')
axes[0, 0].set_ylabel('Count')
for i, v in enumerate(fraud_count.values):
    axes[0, 0].text(i, v + 1000, f'{v:,}', ha='center', fontweight='bold')

# Plot 2: Transaction Amount distribution
axes[0, 1].hist(df[df['Class'] == 0]['Amount'], bins=60, alpha=0.7,
                label='Normal', color='#2ecc71')
axes[0, 1].hist(df[df['Class'] == 1]['Amount'], bins=60, alpha=0.7,
                label='Fraud', color='#e74c3c')
axes[0, 1].set_title('Transaction Amount Distribution')
axes[0, 1].set_xlabel('Amount (USD)')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].set_xlim(0, 1000)
axes[0, 1].legend()

# Plot 3: Transaction Time distribution
axes[1, 0].hist(df[df['Class'] == 0]['Time'] / 3600, bins=48, alpha=0.7,
                label='Normal', color='#3498db')
axes[1, 0].hist(df[df['Class'] == 1]['Time'] / 3600, bins=48, alpha=0.7,
                label='Fraud', color='#e74c3c')
axes[1, 0].set_title('Transaction Time Distribution (Hours)')
axes[1, 0].set_xlabel('Hours since first transaction')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].legend()

# Plot 4: Correlation heatmap (top features)
top_features = ['V1','V2','V3','V4','V10','V11','V12','V14','V17','Amount','Class']
corr = df[top_features].corr()
sns.heatmap(corr, ax=axes[1, 1], cmap='coolwarm', center=0,
            annot=True, fmt='.2f', annot_kws={'size': 7},
            linewidths=0.5, square=False)
axes[1, 1].set_title('Correlation Heatmap (Top Features)')

plt.tight_layout()
plt.savefig('eda_analysis.png', dpi=150, bbox_inches='tight')
plt.show()
print("    EDA plots saved → eda_analysis.png")

# ─────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────
print("\n[3] Preprocessing")

# Scale Amount and Time
scaler = StandardScaler()
df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
df['Time_scaled']   = scaler.fit_transform(df[['Time']])
df.drop(['Amount', 'Time'], axis=1, inplace=True)

# Features and target
X = df.drop('Class', axis=1)
y = df['Class']

# Train-Test split (stratified to preserve class ratio)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"    Train size : {X_train.shape[0]:,}  |  Test size : {X_test.shape[0]:,}")

# Handle class imbalance with SMOTE (only on training data)
print("    Applying SMOTE to balance training data...")
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print(f"    After SMOTE — Normal: {sum(y_train_sm==0):,} | Fraud: {sum(y_train_sm==1):,}")

# ─────────────────────────────────────────────
# 4. MODEL BUILDING
# ─────────────────────────────────────────────
print("\n[4] Training Models...")

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest'      : RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'XGBoost'            : XGBClassifier(n_estimators=100, random_state=42,
                                          eval_metric='logloss', use_label_encoder=False)
}

results = {}

for name, model in models.items():
    print(f"    Training {name}...", end='')
    model.fit(X_train_sm, y_train_sm)
    y_pred      = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]

    results[name] = {
        'model'     : model,
        'y_pred'    : y_pred,
        'y_prob'    : y_pred_prob,
        'precision' : sklearn.metrics.precision_score(y_test, y_pred),
        'recall'    : sklearn.metrics.recall_score(y_test, y_pred),
        'f1'        : sklearn.metrics.f1_score(y_test, y_pred),
        'roc_auc'   : sklearn.metrics.roc_auc_score(y_test, y_pred_prob),
    }
    print(f" done  |  F1: {results[name]['f1']:.4f}  |  ROC-AUC: {results[name]['roc_auc']:.4f}")

# ─────────────────────────────────────────────
# 5. EVALUATION
# ─────────────────────────────────────────────
print("\n[5] Model Evaluation\n")
print(f"  {'Model':<25} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'ROC-AUC':>10}")
print("  " + "-" * 65)
for name, r in results.items():
    print(f"  {name:<25} {r['precision']:>10.4f} {r['recall']:>10.4f} {r['f1']:>10.4f} {r['roc_auc']:>10.4f}")

# Detailed report for best model (Random Forest)
best_model_name = max(results, key=lambda x: results[x]['roc_auc'])
print(f"\n  Best Model: {best_model_name}")
print(f"\n  Classification Report — {best_model_name}:")
print(sklearn.metrics.classification_report(y_test, results[best_model_name]['y_pred'],
                             target_names=['Normal', 'Fraud']))

# ─────────────────────────────────────────────
# 6. VISUALIZATIONS — Confusion Matrices & ROC
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('Model Evaluation — Credit Card Fraud Detection', fontsize=15, fontweight='bold')

colors = ['#3498db', '#2ecc71', '#e67e22']

for idx, (name, r) in enumerate(results.items()):
    # Confusion Matrix
    cm = sklearn.metrics.confusion_matrix(y_test, r['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, idx],
                xticklabels=['Normal', 'Fraud'],
                yticklabels=['Normal', 'Fraud'],
                linewidths=1, linecolor='white')
    axes[0, idx].set_title(f'{name}\nConfusion Matrix')
    axes[0, idx].set_xlabel('Predicted')
    axes[0, idx].set_ylabel('Actual')

    # ROC Curve
    fpr, tpr, _ = sklearn.metrics.roc_curve(y_test, r['y_prob'])
    axes[1, idx].plot(fpr, tpr, color=colors[idx], lw=2,
                      label=f'AUC = {r["roc_auc"]:.4f}')
    axes[1, idx].plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    axes[1, idx].fill_between(fpr, tpr, alpha=0.1, color=colors[idx])
    axes[1, idx].set_title(f'{name}\nROC Curve')
    axes[1, idx].set_xlabel('False Positive Rate')
    axes[1, idx].set_ylabel('True Positive Rate')
    axes[1, idx].legend(loc='lower right')
    axes[1, idx].set_xlim([0, 1])
    axes[1, idx].set_ylim([0, 1.02])

plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n    Evaluation plots saved → model_evaluation.png")

# ─────────────────────────────────────────────
# 7. FEATURE IMPORTANCE (Random Forest)
# ─────────────────────────────────────────────
print("\n[6] Feature Importance (Random Forest)")

rf_model       = results['Random Forest']['model']
importances    = rf_model.feature_importances_
feature_names  = X.columns
feat_df        = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feat_df        = feat_df.sort_values('Importance', ascending=False).head(15)

plt.figure(figsize=(10, 6))
bars = plt.barh(feat_df['Feature'][::-1], feat_df['Importance'][::-1],
                color=plt.cm.RdYlGn(np.linspace(0.3, 0.9, 15)))
plt.xlabel('Importance Score')
plt.title('Top 15 Feature Importances — Random Forest', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("    Feature importance plot saved → feature_importance.png")

# Print top 10 features
print("\n    Top 10 most important features:")
for i, row in feat_df.head(10).iterrows():
    print(f"      {row['Feature']:<20} {row['Importance']:.4f}")

# ─────────────────────────────────────────────
# 8. MODEL COMPARISON CHART
# ─────────────────────────────────────────────
metrics     = ['Precision', 'Recall', 'F1-Score', 'ROC-AUC']
model_names = list(results.keys())

scores = {
    'Precision': [results[m]['precision'] for m in model_names],
    'Recall'   : [results[m]['recall']    for m in model_names],
    'F1-Score' : [results[m]['f1']        for m in model_names],
    'ROC-AUC'  : [results[m]['roc_auc']   for m in model_names],
}

x     = np.arange(len(model_names))
width = 0.2
fig, ax = plt.subplots(figsize=(12, 6))
palette = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6']

for i, (metric, vals) in enumerate(scores.items()):
    bars = ax.bar(x + i * width, vals, width, label=metric, color=palette[i], alpha=0.85)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)

ax.set_xlabel('Model')
ax.set_ylabel('Score')
ax.set_title('Model Comparison — All Metrics', fontsize=13, fontweight='bold')
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(model_names)
ax.set_ylim(0, 1.12)
ax.legend(loc='lower right')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n    Model comparison chart saved → model_comparison.png")

# ─────────────────────────────────────────────
# 9. PREDICT ON NEW TRANSACTION (Demo)
# ─────────────────────────────────────────────
print("\n[7] Demo — Predict a single transaction")

# Use a real fraud transaction from test set for demo
fraud_idx   = y_test[y_test == 1].index[0]
sample      = X_test.loc[[fraud_idx]]
actual      = y_test.loc[fraud_idx]

best   = results[best_model_name]['model']
pred   = best.predict(sample)[0]
prob   = best.predict_proba(sample)[0][1]

print(f"    Model used     : {best_model_name}")
print(f"    Actual label   : {'FRAUD' if actual == 1 else 'NORMAL'}")
print(f"    Predicted      : {'FRAUD' if pred == 1 else 'NORMAL'}")
print(f"    Fraud prob.    : {prob:.4f} ({prob*100:.1f}%)")

# ─────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("  PIPELINE COMPLETE")
print("=" * 55)
print(f"  Best model  : {best_model_name}")
print(f"  ROC-AUC     : {results[best_model_name]['roc_auc']:.4f}")
print(f"  F1-Score    : {results[best_model_name]['f1']:.4f}")
print(f"  Recall      : {results[best_model_name]['recall']:.4f}")
print("\n  Saved files :")
print("    → eda_analysis.png")
print("    → model_evaluation.png")
print("    → feature_importance.png")
print("    → model_comparison.png")
print("=" * 55)
