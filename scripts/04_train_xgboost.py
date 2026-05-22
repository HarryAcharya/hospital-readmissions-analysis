"""
Phase 3 (Step A): XGBoost model for 30-day readmission.

Compared to logistic regression, XGBoost:
- Captures non-linear patterns (e.g. risk spikes above a threshold)
- Captures feature interactions (e.g. age + prior_inpatient together)
- Typically adds 2-4 AUC points on tabular data
- BUT is harder to explain to clinicians (we'll fix that in Step B with SHAP)

Reads:  data/processed/diabetic_clean.csv
Writes: data/processed/xgb_predictions.csv
        data/processed/xgb_metrics.csv
        data/processed/model_comparison.csv  (side-by-side of LR vs XGB)
"""

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
import xgboost as xgb

# -------------------------------------------------------------
# 0. Paths
# -------------------------------------------------------------
PROJECT_ROOT  = Path(__file__).resolve().parent.parent
INPUT_FILE    = PROJECT_ROOT / "data" / "processed" / "diabetic_clean.csv"
PREDS_OUT     = PROJECT_ROOT / "data" / "processed" / "xgb_predictions.csv"
METRICS_OUT   = PROJECT_ROOT / "data" / "processed" / "xgb_metrics.csv"
COMPARE_OUT   = PROJECT_ROOT / "data" / "processed" / "model_comparison.csv"
LR_METRICS    = PROJECT_ROOT / "data" / "processed" / "model_metrics.csv"

print(f"Loading: {INPUT_FILE}")
df = pd.read_csv(INPUT_FILE)
print(f"  Loaded {len(df):,} rows\n")


# -------------------------------------------------------------
# 1. Same features as logistic regression (for fair comparison)
# -------------------------------------------------------------
NUMERIC_FEATURES = [
    'age_num', 'time_in_hospital', 'num_medications',
    'num_lab_procedures', 'num_procedures',
    'number_inpatient', 'number_outpatient', 'number_emergency',
    'number_diagnoses',
]
CATEGORICAL_FEATURES = [
    'race', 'gender', 'admission_type_id', 'discharge_disposition_id',
    'admission_source_id', 'diag1_bucket', 'A1Cresult', 'max_glu_serum',
    'insulin', 'change', 'diabetesMed',
]
TARGET = 'readmit_30'

# Same encoding pipeline as before
df_model = df.copy()
for col in CATEGORICAL_FEATURES:
    df_model[col] = df_model[col].astype(str).fillna('Unknown')
for col in NUMERIC_FEATURES:
    df_model[col] = df_model[col].fillna(0)

X_numeric = df_model[NUMERIC_FEATURES].copy()
X_cat     = pd.get_dummies(df_model[CATEGORICAL_FEATURES], drop_first=True)
X = pd.concat([X_numeric, X_cat], axis=1)
y = df_model[TARGET]

print(f"Feature matrix: {X.shape}")
print(f"Target balance: {y.mean():.2%} positive\n")


# -------------------------------------------------------------
# 2. SAME train/test split as logistic regression
# -------------------------------------------------------------
# Critical: we use random_state=42 same as before so train/test
# splits are IDENTICAL across both models. This makes the
# comparison apples-to-apples.

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42,
)
print(f"Train: {len(X_train):,}  Test: {len(X_test):,}\n")


# -------------------------------------------------------------
# 3. Train XGBoost
# -------------------------------------------------------------
# Key hyperparameters (kept simple - we are not tuning aggressively):
#   n_estimators=300   - 300 trees built in sequence
#   max_depth=4        - each tree is shallow (only 4 levels deep)
#   learning_rate=0.05 - small steps prevent overfitting
#   scale_pos_weight   - tells XGB to weight the minority class
#                        (analog of class_weight='balanced' in sklearn)

scale_pos = (1 - y_train.mean()) / y_train.mean()
print(f"scale_pos_weight = {scale_pos:.2f}  "
      f"(accounts for {y_train.mean():.1%} positive class)\n")

print("Training XGBoost (300 trees, depth=4)...")
model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    scale_pos_weight=scale_pos,
    eval_metric='auc',
    random_state=42,
    n_jobs=-1,           # use all CPU cores
    tree_method='hist',  # faster training method
)
model.fit(X_train, y_train)
print("  Training complete.\n")


# -------------------------------------------------------------
# 4. Predictions and metrics
# -------------------------------------------------------------
y_pred_proba = model.predict_proba(X_test)[:, 1]

auc = roc_auc_score(y_test, y_pred_proba)
ap  = average_precision_score(y_test, y_pred_proba)

print("=" * 60)
print("XGBOOST PERFORMANCE")
print("=" * 60)
print(f"AUC-ROC:            {auc:.3f}")
print(f"Average Precision:  {ap:.3f}")
print()


# -------------------------------------------------------------
# 5. Top-K precision
# -------------------------------------------------------------
test_results = pd.DataFrame({
    'risk_score': y_pred_proba,
    'actual':     y_test.values,
})
test_results = test_results.sort_values('risk_score', ascending=False).reset_index(drop=True)

print("=" * 60)
print("PRECISION AT TOP-K (XGBoost)")
print("=" * 60)
topk_results = {}
for k in [100, 250, 500, 1000, 2000]:
    if k > len(test_results):
        continue
    top_k = test_results.head(k)
    p = top_k['actual'].mean()
    catch = top_k['actual'].sum() / test_results['actual'].sum()
    topk_results[k] = p
    print(f"Top {k:>4}: precision = {p:.1%}  "
          f"({int(top_k['actual'].sum())} hits)  "
          f"-- captures {catch:.1%} of all readmissions")
print()


# -------------------------------------------------------------
# 6. Decile analysis
# -------------------------------------------------------------
test_results['decile'] = pd.qcut(
    test_results.index, q=10,
    labels=['1 (highest)','2','3','4','5','6','7','8','9','10 (lowest)']
)
decile_summary = test_results.groupby('decile', observed=True).agg(
    n=('actual','count'), readmissions=('actual','sum'), rate=('actual','mean')
).reset_index()
decile_summary['rate_pct'] = (decile_summary['rate'] * 100).round(1)
decile_summary['share_pct'] = (decile_summary['readmissions'] / decile_summary['readmissions'].sum() * 100).round(1)

print("=" * 60)
print("DECILE ANALYSIS (XGBoost)")
print("=" * 60)
print(decile_summary[['decile','n','readmissions','rate_pct','share_pct']].to_string(index=False))
print()


# -------------------------------------------------------------
# 7. Top-10 features by importance
# -------------------------------------------------------------
# XGBoost reports "feature importance" - which features contributed
# most to splitting the trees. Not as precise as SHAP (next step)
# but a quick gut-check on what the model is leaning on.

importances = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_,
}).sort_values('importance', ascending=False).head(15)

print("=" * 60)
print("TOP 15 FEATURES BY XGBOOST IMPORTANCE")
print("=" * 60)
print(importances.to_string(index=False))
print()


# -------------------------------------------------------------
# 8. Save outputs
# -------------------------------------------------------------
test_results.to_csv(PREDS_OUT, index=False)
print(f"✓ Saved XGB predictions to: {PREDS_OUT}")

xgb_metrics = pd.DataFrame([
    {'metric': 'AUC-ROC',           'value': round(auc, 3)},
    {'metric': 'Average Precision', 'value': round(ap, 3)},
    {'metric': 'Top-100 precision', 'value': round(topk_results[100], 3)},
    {'metric': 'Top-500 precision', 'value': round(topk_results[500], 3)},
    {'metric': 'Top-1000 precision','value': round(topk_results[1000], 3)},
])
xgb_metrics.to_csv(METRICS_OUT, index=False)
print(f"✓ Saved XGB metrics to:     {METRICS_OUT}")


# -------------------------------------------------------------
# 9. Side-by-side comparison vs Logistic Regression
# -------------------------------------------------------------
try:
    lr_metrics_df = pd.read_csv(LR_METRICS)
    lr_dict = dict(zip(lr_metrics_df['metric'], lr_metrics_df['value']))

    comparison = pd.DataFrame([
        {'Metric': 'AUC-ROC',
         'Logistic Regression': lr_dict.get('AUC-ROC', '-'),
         'XGBoost':              round(auc, 3),
         'Delta':                round(auc - lr_dict.get('AUC-ROC', 0), 3)},
        {'Metric': 'Average Precision',
         'Logistic Regression': lr_dict.get('Average Precision', '-'),
         'XGBoost':              round(ap, 3),
         'Delta':                round(ap - lr_dict.get('Average Precision', 0), 3)},
        {'Metric': 'Top-100 precision',
         'Logistic Regression': lr_dict.get('Top-100 precision', '-'),
         'XGBoost':              round(topk_results[100], 3),
         'Delta':                round(topk_results[100] - lr_dict.get('Top-100 precision', 0), 3)},
        {'Metric': 'Top-500 precision',
         'Logistic Regression': lr_dict.get('Top-500 precision', '-'),
         'XGBoost':              round(topk_results[500], 3),
         'Delta':                round(topk_results[500] - lr_dict.get('Top-500 precision', 0), 3)},
        {'Metric': 'Top-1000 precision',
         'Logistic Regression': lr_dict.get('Top-1000 precision', '-'),
         'XGBoost':              round(topk_results[1000], 3),
         'Delta':                round(topk_results[1000] - lr_dict.get('Top-1000 precision', 0), 3)},
    ])
    print("=" * 60)
    print("HEAD-TO-HEAD: LOGISTIC REGRESSION vs XGBOOST")
    print("=" * 60)
    print(comparison.to_string(index=False))
    comparison.to_csv(COMPARE_OUT, index=False)
    print(f"\n✓ Saved comparison table to: {COMPARE_OUT}")
except FileNotFoundError:
    print(f"(Couldn't find {LR_METRICS} — skipping comparison table.)")