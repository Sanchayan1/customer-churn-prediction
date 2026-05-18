"""
========================================================
CUSTOMER CHURN PREDICTION - COMPLETE ML PIPELINE
========================================================
Author  : Data Science Team
Dataset : Telecom Customer Churn (7,043 records, 21 features)
Models  : Logistic Regression, Decision Tree, Random Forest,
          Gradient Boosting, XGBoost, LightGBM, SVM, KNN,
          Naive Bayes, Neural Network (MLP), Voting Ensemble
========================================================
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

# ── Scikit-learn ──────────────────────────────────────
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_val_score, GridSearchCV)
from sklearn.preprocessing import (LabelEncoder, StandardScaler,
                                   MinMaxScaler, RobustScaler)
from sklearn.linear_model  import LogisticRegression
from sklearn.tree          import DecisionTreeClassifier
from sklearn.ensemble      import (RandomForestClassifier,
                                   GradientBoostingClassifier,
                                   VotingClassifier, AdaBoostClassifier)
from sklearn.svm           import SVC
from sklearn.neighbors     import KNeighborsClassifier
from sklearn.naive_bayes   import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics       import (accuracy_score, precision_score,
                                   recall_score, f1_score,
                                   roc_auc_score, confusion_matrix,
                                   classification_report,
                                   roc_curve, precision_recall_curve,
                                   average_precision_score)
from sklearn.inspection    import permutation_importance
from sklearn.pipeline      import Pipeline
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE

import xgboost as xgb
import lightgbm as lgb
import shap

# ── Output directory ──────────────────────────────────
OUT = Path("/home/cchurn/charts")
OUT.mkdir(exist_ok=True)

PALETTE = {"Yes": "#E63946", "No": "#2A9D8F"}
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)

# ─────────────────────────────────────────────────────
# 1. LOAD & FIRST LOOK
# ─────────────────────────────────────────────────────
print("=" * 60)
print("LOADING DATA …")
print("=" * 60)
df_raw = pd.read_excel('/mnt/user-data/uploads/RawDataset_for_Intenship.xlsx')
print(f"Shape : {df_raw.shape}")
print(df_raw.head(3))

df = df_raw.copy()

# ─────────────────────────────────────────────────────
# 2. EDA VISUALISATIONS
# ─────────────────────────────────────────────────────
print("\n[EDA] Generating charts …")

# ---------- 2a. Churn Distribution ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
churn_counts = df['Churn'].value_counts()
axes[0].pie(churn_counts, labels=churn_counts.index,
            autopct='%1.1f%%', colors=[PALETTE['No'], PALETTE['Yes']],
            startangle=140, explode=(0, 0.06),
            textprops={'fontsize': 13})
axes[0].set_title('Churn Distribution', fontsize=15, fontweight='bold')
churn_counts.plot(kind='bar', ax=axes[1],
                  color=[PALETTE['No'], PALETTE['Yes']],
                  edgecolor='white', width=0.5)
axes[1].set_title('Churn Count', fontsize=15, fontweight='bold')
axes[1].set_ylabel('Number of Customers')
axes[1].set_xlabel('Churn')
axes[1].tick_params(axis='x', rotation=0)
for p in axes[1].patches:
    axes[1].annotate(f'{int(p.get_height()):,}',
                     (p.get_x() + p.get_width() / 2, p.get_height()),
                     ha='center', va='bottom', fontsize=12)
plt.tight_layout()
plt.savefig(OUT / 'chart1_churn_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ chart1_churn_distribution.png")

# ---------- 2b. Numerical distributions by Churn ----------
num_cols = ['Tenure_Months', 'MonthlyCharges', 'TotalCharges']
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, col in zip(axes, num_cols):
    for churn_val, colour in PALETTE.items():
        subset = df[df['Churn'] == churn_val][col]
        ax.hist(subset, bins=30, alpha=0.6, color=colour,
                label=f'Churn={churn_val}', edgecolor='white')
    ax.set_title(col, fontsize=13, fontweight='bold')
    ax.set_xlabel(col)
    ax.set_ylabel('Count')
    ax.legend()
plt.suptitle('Numerical Feature Distributions by Churn', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(OUT / 'chart2_numerical_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ chart2_numerical_distributions.png")

# ---------- 2c. Box-plots ----------
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, col in zip(axes, num_cols):
    df.boxplot(column=col, by='Churn', ax=ax,
               boxprops=dict(color='#264653'),
               medianprops=dict(color='#E63946', linewidth=2))
    ax.set_title(col, fontsize=12, fontweight='bold')
    ax.set_xlabel('Churn')
    ax.set_ylabel(col)
plt.suptitle('Box Plots – Numerical Features vs Churn', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT / 'chart3_boxplots.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ chart3_boxplots.png")

# ---------- 2d. Categorical features churn rate ----------
cat_cols = ['Gender', 'SeniorCitizen', 'Partner', 'Dependents',
            'PhoneService', 'InternetService', 'Contract',
            'PaperlessBilling', 'PaymentMethod']
fig, axes = plt.subplots(3, 3, figsize=(18, 14))
axes = axes.flatten()
for ax, col in zip(axes, cat_cols):
    ct = df.groupby(col)['Churn'].value_counts(normalize=True).unstack()
    ct.plot(kind='bar', stacked=True, ax=ax,
            color=[PALETTE['No'], PALETTE['Yes']],
            edgecolor='white', width=0.6)
    ax.set_title(col, fontsize=12, fontweight='bold')
    ax.set_ylabel('Proportion')
    ax.set_xlabel('')
    ax.tick_params(axis='x', rotation=30)
    ax.legend(['No Churn', 'Churn'], fontsize=9)
plt.suptitle('Churn Rate by Categorical Features', fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(OUT / 'chart4_categorical_churn_rates.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ chart4_categorical_churn_rates.png")

# ---------- 2e. Correlation heatmap ----------
df_corr = df.copy()
df_corr['Churn_bin'] = (df_corr['Churn'] == 'Yes').astype(int)
corr_data = df_corr[['Tenure_Months', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen', 'Churn_bin']]
corr_matrix = corr_data.corr()
fig, ax = plt.subplots(figsize=(8, 6))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdYlGn',
            mask=mask, ax=ax, linewidths=0.5,
            vmin=-1, vmax=1, center=0,
            annot_kws={'size': 12})
ax.set_title('Correlation Heatmap', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT / 'chart5_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ chart5_correlation_heatmap.png")

# ---------- 2f. Tenure segments ----------
df['Tenure_Segment'] = pd.cut(df['Tenure_Months'],
                               bins=[0, 12, 24, 48, 72],
                               labels=['0-12m', '13-24m', '25-48m', '49-72m'])
fig, ax = plt.subplots(figsize=(10, 5))
ct = df.groupby('Tenure_Segment', observed=True)['Churn'].value_counts().unstack()
ct.plot(kind='bar', ax=ax,
        color=[PALETTE['No'], PALETTE['Yes']],
        edgecolor='white', width=0.6)
ax.set_title('Churn Count by Tenure Segment', fontsize=15, fontweight='bold')
ax.set_xlabel('Tenure Segment')
ax.set_ylabel('Count')
ax.tick_params(axis='x', rotation=0)
ax.legend(['No Churn', 'Churn'])
plt.tight_layout()
plt.savefig(OUT / 'chart6_tenure_segments.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ chart6_tenure_segments.png")

# ─────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────
print("\n[FEATURE ENGINEERING] …")

df2 = df_raw.copy()

# Derived features
df2['ChargesPerMonth']      = df2['TotalCharges'] / (df2['Tenure_Months'] + 1)
df2['AvgDailyCharge']       = df2['MonthlyCharges'] / 30
df2['TenureGroup']          = pd.cut(df2['Tenure_Months'],
                                     bins=[-1, 12, 24, 48, 72],
                                     labels=[0, 1, 2, 3]).astype(int)
df2['IsNewCustomer']        = (df2['Tenure_Months'] <= 3).astype(int)
df2['IsLongTermCustomer']   = (df2['Tenure_Months'] >= 60).astype(int)
df2['HighMonthlyCharge']    = (df2['MonthlyCharges'] > df2['MonthlyCharges'].quantile(.75)).astype(int)

service_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                'TechSupport', 'StreamingTV', 'StreamingMovies']
df2['NumServices'] = df2[service_cols].apply(
    lambda x: (x == 'Yes').sum(), axis=1)

df2['HasMultipleLines']  = (df2['MultipleLines']  == 'Yes').astype(int)
df2['HasPhoneService']   = (df2['PhoneService']   == 'Yes').astype(int)
df2['HasFiberOptic']     = (df2['InternetService'] == 'Fiber optic').astype(int)
df2['IsMonthToMonth']    = (df2['Contract']        == 'Month-to-month').astype(int)
df2['IsTwoYear']         = (df2['Contract']        == 'Two year').astype(int)
df2['HasPaperless']      = (df2['PaperlessBilling'] == 'Yes').astype(int)
df2['InteractionTenureCharge'] = df2['Tenure_Months'] * df2['MonthlyCharges']

print(f"  Features after engineering: {df2.shape[1]}")

# ─────────────────────────────────────────────────────
# 4. PREPROCESSING
# ─────────────────────────────────────────────────────
print("\n[PREPROCESSING] …")

TARGET = 'Churn'
DROP   = ['CustomerID', 'Tenure_Segment']

df_model = df2.drop(columns=DROP, errors='ignore').copy()
df_model[TARGET] = (df_model[TARGET] == 'Yes').astype(int)

# Encode categoricals
le = LabelEncoder()
cat_feats = df_model.select_dtypes(include='object').columns.tolist()
for col in cat_feats:
    if col != TARGET:
        df_model[col] = le.fit_transform(df_model[col].astype(str))

X = df_model.drop(columns=[TARGET])
y = df_model[TARGET]
print(f"  X shape: {X.shape} | y churn rate: {y.mean():.3f}")

# Train / Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# SMOTE on training set
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print(f"  After SMOTE: {y_train_sm.value_counts().to_dict()}")

# Scale
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train_sm)
X_test_sc  = scaler.transform(X_test)

# ─────────────────────────────────────────────────────
# 5. MODEL TRAINING
# ─────────────────────────────────────────────────────
print("\n[TRAINING MODELS] …")

models = {
    "Logistic Regression"      : LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    "Decision Tree"            : DecisionTreeClassifier(max_depth=8, random_state=42),
    "Random Forest"            : RandomForestClassifier(n_estimators=300, max_depth=10,
                                                        random_state=42, n_jobs=-1),
    "Gradient Boosting"        : GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                                            max_depth=5, random_state=42),
    "XGBoost"                  : xgb.XGBClassifier(n_estimators=300, learning_rate=0.05,
                                                    max_depth=6, use_label_encoder=False,
                                                    eval_metric='logloss', random_state=42,
                                                    verbosity=0, n_jobs=-1),
    "LightGBM"                 : lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                                     num_leaves=63, random_state=42,
                                                     verbose=-1, n_jobs=-1),
    "AdaBoost"                 : AdaBoostClassifier(n_estimators=200, learning_rate=0.5,
                                                    random_state=42),
    "SVM"                      : SVC(C=1.0, kernel='rbf', probability=True, random_state=42),
    "K-Nearest Neighbors"      : KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
    "Naive Bayes"              : GaussianNB(),
    "Neural Network (MLP)"     : MLPClassifier(hidden_layer_sizes=(128, 64, 32),
                                               activation='relu', max_iter=500,
                                               early_stopping=True, random_state=42),
}

results = {}

for name, model in models.items():
    use_scaled = name in ["Logistic Regression", "SVM",
                           "K-Nearest Neighbors", "Neural Network (MLP)"]
    Xtr = X_train_sc if use_scaled else X_train_sm.values
    Xte = X_test_sc  if use_scaled else X_test.values

    model.fit(Xtr, y_train_sm)
    y_pred  = model.predict(Xte)
    y_proba = model.predict_proba(Xte)[:, 1]

    results[name] = {
        "model"    : model,
        "Accuracy" : accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall"   : recall_score(y_test, y_pred, zero_division=0),
        "F1"       : f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC"  : roc_auc_score(y_test, y_proba),
        "PR-AUC"   : average_precision_score(y_test, y_proba),
        "y_pred"   : y_pred,
        "y_proba"  : y_proba,
        "scaled"   : use_scaled,
    }
    print(f"  {name:30s} | Acc={results[name]['Accuracy']:.4f} "
          f"| Recall={results[name]['Recall']:.4f} "
          f"| ROC-AUC={results[name]['ROC-AUC']:.4f}")

# ── Voting Ensemble (top 3 by ROC-AUC) ───────────────
sorted_models = sorted(results.items(), key=lambda x: x[1]['ROC-AUC'], reverse=True)
top3 = [(n, r['model']) for n, r in sorted_models[:3]]
# All top-3 use unscaled data for the ensemble (mix → use unscaled)
voting = VotingClassifier(
    estimators=top3, voting='soft', n_jobs=-1)
voting.fit(X_train_sm, y_train_sm)
y_pred_v  = voting.predict(X_test.values)
y_proba_v = voting.predict_proba(X_test.values)[:, 1]
results["Voting Ensemble"] = {
    "model"    : voting,
    "Accuracy" : accuracy_score(y_test, y_pred_v),
    "Precision": precision_score(y_test, y_pred_v, zero_division=0),
    "Recall"   : recall_score(y_test, y_pred_v, zero_division=0),
    "F1"       : f1_score(y_test, y_pred_v, zero_division=0),
    "ROC-AUC"  : roc_auc_score(y_test, y_proba_v),
    "PR-AUC"   : average_precision_score(y_test, y_proba_v),
    "y_pred"   : y_pred_v,
    "y_proba"  : y_proba_v,
    "scaled"   : False,
}
print(f"  {'Voting Ensemble':30s} | Acc={results['Voting Ensemble']['Accuracy']:.4f} "
      f"| Recall={results['Voting Ensemble']['Recall']:.4f} "
      f"| ROC-AUC={results['Voting Ensemble']['ROC-AUC']:.4f}")

# ─────────────────────────────────────────────────────
# 6. MODEL COMPARISON CHARTS
# ─────────────────────────────────────────────────────
print("\n[CHARTS] Model comparison …")

metrics_df = pd.DataFrame({
    name: {k: v for k, v in r.items()
           if k in ['Accuracy','Precision','Recall','F1','ROC-AUC','PR-AUC']}
    for name, r in results.items()
}).T.sort_values('ROC-AUC', ascending=False)

# Bar chart – all metrics
fig, ax = plt.subplots(figsize=(16, 7))
x = np.arange(len(metrics_df))
width = 0.13
metric_cols   = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC', 'PR-AUC']
metric_colors = ['#264653', '#2A9D8F', '#E9C46A', '#F4A261', '#E63946', '#7B2D8B']
for i, (m, c) in enumerate(zip(metric_cols, metric_colors)):
    ax.bar(x + i * width, metrics_df[m], width, label=m,
           color=c, alpha=0.85, edgecolor='white')
ax.set_xticks(x + width * 2.5)
ax.set_xticklabels(metrics_df.index, rotation=35, ha='right', fontsize=10)
ax.set_ylim(0, 1.12)
ax.set_ylabel('Score')
ax.set_title('Model Performance Comparison (All Metrics)', fontsize=15, fontweight='bold')
ax.legend(loc='upper right', ncol=3)
plt.tight_layout()
plt.savefig(OUT / 'chart7_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ chart7_model_comparison.png")

# ROC curves
fig, ax = plt.subplots(figsize=(10, 8))
colors_roc = plt.cm.tab20.colors
for (name, r), col in zip(results.items(), colors_roc):
    fpr, tpr, _ = roc_curve(y_test, r['y_proba'])
    ax.plot(fpr, tpr, lw=1.8, color=col,
            label=f"{name} (AUC={r['ROC-AUC']:.3f})")
ax.plot([0, 1], [0, 1], 'k--', lw=1)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves – All Models', fontsize=15, fontweight='bold')
ax.legend(loc='lower right', fontsize=8)
plt.tight_layout()
plt.savefig(OUT / 'chart8_roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ chart8_roc_curves.png")

# Precision-Recall curves
fig, ax = plt.subplots(figsize=(10, 8))
for (name, r), col in zip(results.items(), colors_roc):
    prec, rec, _ = precision_recall_curve(y_test, r['y_proba'])
    ax.plot(rec, prec, lw=1.8, color=col,
            label=f"{name} (AP={r['PR-AUC']:.3f})")
ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Precision-Recall Curves – All Models', fontsize=15, fontweight='bold')
ax.legend(loc='upper right', fontsize=8)
plt.tight_layout()
plt.savefig(OUT / 'chart9_precision_recall_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ chart9_precision_recall_curves.png")

# Confusion matrices for top-4 models
top4_names = metrics_df.index[:4].tolist()
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
for ax, name in zip(axes.flatten(), top4_names):
    cm = confusion_matrix(y_test, results[name]['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', ax=ax,
                cmap='Blues', linewidths=0.5,
                xticklabels=['No Churn', 'Churn'],
                yticklabels=['No Churn', 'Churn'],
                annot_kws={'size': 14})
    ax.set_title(name, fontsize=13, fontweight='bold')
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
plt.suptitle('Confusion Matrices – Top 4 Models', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT / 'chart10_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ chart10_confusion_matrices.png")

# ─────────────────────────────────────────────────────
# 7. BEST MODEL – XGBoost deep dive
# ─────────────────────────────────────────────────────
best_name = metrics_df['ROC-AUC'].idxmax()
best_res  = results[best_name]
print(f"\n[BEST MODEL] → {best_name}  ROC-AUC={best_res['ROC-AUC']:.4f}")

# Feature importance (XGBoost)
if best_name in ["XGBoost", "LightGBM", "Random Forest", "Gradient Boosting"]:
    feat_imp = pd.Series(best_res['model'].feature_importances_,
                         index=X.columns).sort_values(ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(10, 8))
    feat_imp.sort_values().plot(kind='barh', ax=ax,
                                color='#2A9D8F', edgecolor='white')
    ax.set_title(f'Top-20 Feature Importances – {best_name}', fontsize=14, fontweight='bold')
    ax.set_xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig(OUT / 'chart11_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ chart11_feature_importance.png")

# Permutation importance
perm = permutation_importance(
    best_res['model'],
    X_test.values if not best_res['scaled'] else X_test_sc,
    y_test, n_repeats=10, random_state=42, n_jobs=-1)
perm_df = pd.Series(perm.importances_mean,
                    index=X.columns).sort_values(ascending=False).head(20)
fig, ax = plt.subplots(figsize=(10, 8))
perm_df.sort_values().plot(kind='barh', ax=ax,
                           color='#E9C46A', edgecolor='white')
ax.set_title(f'Permutation Importance – {best_name}', fontsize=14, fontweight='bold')
ax.set_xlabel('Mean Accuracy Drop')
plt.tight_layout()
plt.savefig(OUT / 'chart12_permutation_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ chart12_permutation_importance.png")

# SHAP
print("  Computing SHAP values …")
try:
    explainer  = shap.TreeExplainer(best_res['model'])
    shap_vals  = explainer.shap_values(X_test)
    shap_arr   = shap_vals if not isinstance(shap_vals, list) else shap_vals[1]
    fig, ax    = plt.subplots(figsize=(10, 8))
    shap.summary_plot(shap_arr, X_test, plot_type='bar',
                      feature_names=X.columns.tolist(),
                      show=False, max_display=20)
    plt.title(f'SHAP Feature Importance – {best_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUT / 'chart13_shap_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ chart13_shap_importance.png")

    fig, ax = plt.subplots(figsize=(12, 9))
    shap.summary_plot(shap_arr, X_test,
                      feature_names=X.columns.tolist(),
                      show=False, max_display=20)
    plt.title(f'SHAP Summary Plot (Beeswarm) – {best_name}',
              fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUT / 'chart14_shap_beeswarm.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ chart14_shap_beeswarm.png")
except Exception as e:
    print(f"  SHAP skipped: {e}")

# ─────────────────────────────────────────────────────
# 8. CROSS-VALIDATION
# ─────────────────────────────────────────────────────
print("\n[CROSS-VALIDATION] Top 5 models …")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
top5_names = metrics_df.index[:5].tolist()
cv_results = {}
for name in top5_names:
    r = results[name]
    Xall = scaler.transform(X) if r['scaled'] else X.values
    scores = cross_val_score(r['model'], Xall, y,
                             cv=cv, scoring='roc_auc', n_jobs=-1)
    cv_results[name] = scores
    print(f"  {name:30s} | CV ROC-AUC: {scores.mean():.4f} ± {scores.std():.4f}")

# CV box plot
fig, ax = plt.subplots(figsize=(12, 6))
ax.boxplot([cv_results[n] for n in top5_names],
           labels=[n.replace(' ', '\n') for n in top5_names],
           patch_artist=True,
           boxprops=dict(facecolor='#2A9D8F', alpha=0.6),
           medianprops=dict(color='#E63946', linewidth=2),
           whiskerprops=dict(color='#264653'),
           capprops=dict(color='#264653'))
ax.set_title('5-Fold Cross-Validation ROC-AUC – Top 5 Models', fontsize=14, fontweight='bold')
ax.set_ylabel('ROC-AUC')
plt.tight_layout()
plt.savefig(OUT / 'chart15_crossvalidation.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ chart15_crossvalidation.png")

# ─────────────────────────────────────────────────────
# 9. CHURN RISK SEGMENTATION
# ─────────────────────────────────────────────────────
print("\n[RISK SEGMENTATION] …")

# Best model on full feature-engineered data
proba_all = best_res['model'].predict_proba(X.values)[:, 1]
df_risk = df_raw.copy()
df_risk['Churn_Probability'] = proba_all
df_risk['Risk_Segment'] = pd.cut(proba_all,
                                  bins=[0, 0.30, 0.60, 1.0],
                                  labels=['Low Risk', 'Medium Risk', 'High Risk'])
seg_counts = df_risk['Risk_Segment'].value_counts().sort_index()
seg_colors = ['#2A9D8F', '#E9C46A', '#E63946']
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].pie(seg_counts, labels=seg_counts.index,
            autopct='%1.1f%%', colors=seg_colors,
            startangle=140, explode=(0, 0.03, 0.06),
            textprops={'fontsize': 12})
axes[0].set_title('Customer Risk Segments', fontsize=14, fontweight='bold')
axes[1].hist(proba_all, bins=50, color='#264653', edgecolor='white', alpha=0.85)
axes[1].axvline(0.30, color='#2A9D8F', lw=2, linestyle='--', label='Low/Med boundary')
axes[1].axvline(0.60, color='#E63946', lw=2, linestyle='--', label='Med/High boundary')
axes[1].set_xlabel('Churn Probability')
axes[1].set_ylabel('Count')
axes[1].set_title('Churn Probability Distribution', fontsize=14, fontweight='bold')
axes[1].legend()
plt.tight_layout()
plt.savefig(OUT / 'chart16_risk_segmentation.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ chart16_risk_segmentation.png")

# ─────────────────────────────────────────────────────
# 10. PCA VISUALISATION
# ─────────────────────────────────────────────────────
print("\n[PCA VISUALISATION] …")
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(scaler.transform(X))
fig, ax = plt.subplots(figsize=(9, 7))
for label, col, marker in [(0, '#2A9D8F', 'o'), (1, '#E63946', 'x')]:
    mask = y == label
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
               c=col, label='No Churn' if label == 0 else 'Churn',
               alpha=0.4, s=20, marker=marker)
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
ax.set_title('PCA – 2D Projection of Feature Space', fontsize=14, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(OUT / 'chart17_pca.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ chart17_pca.png")

# ─────────────────────────────────────────────────────
# 11. SUMMARY METRICS TABLE (print)
# ─────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("FINAL METRICS SUMMARY")
print("=" * 70)
print(metrics_df.round(4).to_string())

# ─────────────────────────────────────────────────────
# 12. SAVE OUTPUT EXCEL
# ─────────────────────────────────────────────────────
print("\n[SAVING] Results Excel …")
out_excel = "/home/cchurn/Customer_Churn_Complete_Dataset.xlsx"
with pd.ExcelWriter(out_excel, engine='openpyxl') as writer:
    df_raw.to_excel(writer, sheet_name='Raw_Data', index=False)
    df_risk[['CustomerID','Gender','Tenure_Months','MonthlyCharges',
             'TotalCharges','Contract','Churn','Churn_Probability',
             'Risk_Segment']].to_excel(writer, sheet_name='Risk_Scores', index=False)
    metrics_df.reset_index().rename(columns={'index':'Model'}).to_excel(
        writer, sheet_name='Model_Metrics', index=False)
    # Use best tree-based model for feature importance
    fi_model = None
    for n in metrics_df.index:
        if hasattr(results[n]['model'], 'feature_importances_'):
            fi_model = results[n]['model']
            break
    if fi_model:
        feat_imp_out = pd.DataFrame({'Feature': X.columns,
                                     'Importance': fi_model.feature_importances_}
                                    ).sort_values('Importance', ascending=False)
    else:
        feat_imp_out = pd.DataFrame({'Feature': X.columns, 'Importance': 0.0})
    feat_imp_out.to_excel(writer, sheet_name='Feature_Importance', index=False)
print(f"  ✓ Saved: {out_excel}")
print("\n✅  PIPELINE COMPLETE — all charts saved to /home/cchurn/charts/")
