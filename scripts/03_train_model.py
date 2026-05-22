"""
Phase 3: Train a logistic regression model to predict 30-day readmission.

This is the BASELINE model. It is intentionally simple and interpretable.
Healthcare deployments require explainability, so logistic regression is
always the right starting point, even if a fancier model performs better.

Reads:  data/processed/diabetic_clean.csv
Writes: data/processed/model_predictions.csv  (patient-level risk scores
                                                for the test set)
        data/processed/model_metrics.csv      (summary of evaluation stats)
"""

from pathlib import Path
import numpy as np
import pandas as pd

# scikit-learn: the standard Python machine learning library
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    precision_recall_curve, average_precision_score,
)

# -------------------------------------------------------------
# 0. Paths
# -------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE   = PROJECT_ROOT / "data" / "processed" / "diabetic_clean.csv"
PREDS_OUT    = PROJECT_ROOT / "data" / "processed" / "model_predictions.csv"
METRICS_OUT  = PROJECT_ROOT / "data" / "processed" / "model_metrics.csv"

print(f"Loading: {INPUT_FILE}")
df = pd.read_csv(INPUT_FILE)
print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns\n")


# -------------------------------------------------------------
# 1. Pick the features (based on what Phase 2 showed us)
# -------------------------------------------------------------
# We're choosing features that BOTH have predictive signal AND are
# available at the moment of discharge (you can't use a feature in
# a real-time model that you don't have data for yet).
#
# Numeric features:
NUMERIC_FEATURES = [
    'age_num',                # midpoint of age bucket
    'time_in_hospital',       # length of stay (Phase 2: moderate signal)
    'num_medications',        # higher med count = more complex patient
    'num_lab_procedures',     # more tests = sicker patient
    'num_procedures',         # surgical/medical procedures during stay
    'number_inpatient',       # *** the hero variable from Phase 2 ***
    'number_outpatient',      # prior outpatient visits
    'number_emergency',       # prior ED visits (often near-readmissions)
    'number_diagnoses',       # how many active diagnoses
]

# Categorical features (these will be one-hot encoded):
CATEGORICAL_FEATURES = [
    'race',
    'gender',
    'admission_type_id',      # emergency vs elective etc.
    'discharge_disposition_id',  # *** very strong signal from Phase 2 ***
    'admission_source_id',    # ED, referral, transfer
    'diag1_bucket',           # primary diagnosis category
    'A1Cresult',              # diabetes lab marker
    'max_glu_serum',          # diabetes lab marker
    'insulin',                # whether insulin was given
    'change',                 # whether meds were changed during stay
    'diabetesMed',            # whether any diabetes med was given
]

TARGET = 'readmit_30'

print(f"Using {len(NUMERIC_FEATURES)} numeric features and "
      f"{len(CATEGORICAL_FEATURES)} categorical features")
print(f"Target: {TARGET}\n")


# -------------------------------------------------------------
# 2. Build the feature matrix
# -------------------------------------------------------------
# pd.get_dummies expands a categorical column into multiple 0/1 columns.
# E.g. race='Caucasian' becomes 4 columns: race_Caucasian=1, race_African=0,
# race_Hispanic=0, race_Asian=0. This is called "one-hot encoding" and it
# is required because most models can't process text directly.

# Cast categoricals to string so get_dummies treats them uniformly
df_model = df.copy()
for col in CATEGORICAL_FEATURES:
    df_model[col] = df_model[col].astype(str).fillna('Unknown')

# Numeric features: fill missing with 0 (these are mostly counts where 0
# is a meaningful default)
for col in NUMERIC_FEATURES:
    df_model[col] = df_model[col].fillna(0)

X_numeric = df_model[NUMERIC_FEATURES].copy()
X_cat     = pd.get_dummies(df_model[CATEGORICAL_FEATURES], drop_first=True)

X = pd.concat([X_numeric, X_cat], axis=1)
y = df_model[TARGET]

print(f"Feature matrix shape: {X.shape}")
print(f"  ({X.shape[0]:,} patients × {X.shape[1]:,} features after one-hot encoding)")
print(f"Target balance: {y.mean():.2%} positive class (readmitted)\n")


# -------------------------------------------------------------
# 3. Train/test split
# -------------------------------------------------------------
# Why split: we need to evaluate the model on data it has NEVER SEEN.
# If we evaluated on training data, the model would look great but
# would fail on new patients (overfitting).
#
# stratify=y means the train/test split preserves the 9%/91% class
# balance in both sets. Without this, the random split could end up
# with a different readmission rate in train vs. test, biasing results.

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,            # 80% train, 20% test
    stratify=y,                # preserve class balance
    random_state=42,           # for reproducibility
)
print(f"Train: {len(X_train):,} patients  ({y_train.mean():.2%} positive)")
print(f"Test:  {len(X_test):,} patients  ({y_test.mean():.2%} positive)\n")


# -------------------------------------------------------------
# 4. Scale the features
# -------------------------------------------------------------
# Logistic regression works best when numeric features are on
# similar scales. StandardScaler subtracts the mean and divides by
# the std deviation, so every feature ends up centered around 0
# with std=1. We fit the scaler on training data only (to avoid
# leakage of test-set info into training).

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)


# -------------------------------------------------------------
# 5. Train logistic regression
# -------------------------------------------------------------
# class_weight='balanced' tells the model to weight the minority
# class (readmitted=1) more heavily during training. Without this,
# the model learns to just predict "0" for everyone — because 91%
# accuracy is achievable by ignoring the problem.

model = LogisticRegression(
    max_iter=1000,
    class_weight='balanced',
    random_state=42,
    solver='lbfgs',
)
print("Training logistic regression...")
model.fit(X_train_s, y_train)
print("  Training complete.\n")


# -------------------------------------------------------------
# 6. Get predictions
# -------------------------------------------------------------
# predict_proba returns probabilities. Column 1 is "probability of
# readmission" (the positive class). We want this — not the
# threshold-based predict() output.

y_pred_proba = model.predict_proba(X_test_s)[:, 1]


# -------------------------------------------------------------
# 7. Evaluate — overall metrics
# -------------------------------------------------------------
auc = roc_auc_score(y_test, y_pred_proba)
ap  = average_precision_score(y_test, y_pred_proba)

print("=" * 60)
print("OVERALL MODEL PERFORMANCE")
print("=" * 60)
print(f"AUC-ROC:               {auc:.3f}")
print(f"Average Precision:     {ap:.3f}")
print(f"Test set base rate:    {y_test.mean():.3f}")
print()


# -------------------------------------------------------------
# 8. Evaluate — precision at top-K (the metric the VP cares about)
# -------------------------------------------------------------
# The VP's intervention has capacity for 500 patients per month.
# So the relevant question is: of the 500 highest-risk patients
# your model flags, how many actually get readmitted?
#
# That is "precision at top-K" — and it's what matters operationally.

test_results = pd.DataFrame({
    'risk_score': y_pred_proba,
    'actual':     y_test.values,
})
test_results = test_results.sort_values('risk_score', ascending=False).reset_index(drop=True)

print("=" * 60)
print("PRECISION AT TOP-K  (what the VP actually cares about)")
print("=" * 60)
for k in [100, 250, 500, 1000, 2000]:
    if k > len(test_results):
        continue
    top_k = test_results.head(k)
    precision_at_k = top_k['actual'].mean()
    catch_rate = top_k['actual'].sum() / test_results['actual'].sum()
    print(f"Top {k:>4}:  precision = {precision_at_k:.1%}  "
          f"({int(top_k['actual'].sum())} hits)  "
          f"-- captures {catch_rate:.1%} of all readmissions in test set")
print()


# -------------------------------------------------------------
# 9. Decile analysis  (Pareto-style for the model)
# -------------------------------------------------------------
test_results['decile'] = pd.qcut(
    test_results.index, q=10,
    labels=['1 (highest risk)', '2', '3', '4', '5', '6', '7', '8', '9', '10 (lowest risk)']
)
decile_summary = test_results.groupby('decile', observed=True).agg(
    n            = ('actual', 'count'),
    readmissions = ('actual', 'sum'),
    rate         = ('actual', 'mean'),
).reset_index()
decile_summary['rate_pct'] = (decile_summary['rate'] * 100).round(1)
decile_summary['share_of_readmissions_pct'] = (
    decile_summary['readmissions'] / decile_summary['readmissions'].sum() * 100
).round(1)

print("=" * 60)
print("DECILE ANALYSIS  (concentration of readmissions by model decile)")
print("=" * 60)
print(decile_summary[['decile', 'n', 'readmissions', 'rate_pct',
                      'share_of_readmissions_pct']].to_string(index=False))
print()


# -------------------------------------------------------------
# 10. Save outputs
# -------------------------------------------------------------
# Patient-level predictions for the dashboard
test_results.to_csv(PREDS_OUT, index=False)
print(f"✓ Saved patient-level predictions to: {PREDS_OUT}")

# Summary metrics for the README and the memo
metrics_df = pd.DataFrame([
    {'metric': 'AUC-ROC',                    'value': round(auc, 3)},
    {'metric': 'Average Precision',          'value': round(ap, 3)},
    {'metric': 'Top-100 precision',          'value': round(test_results.head(100)['actual'].mean(), 3)},
    {'metric': 'Top-500 precision',          'value': round(test_results.head(500)['actual'].mean(), 3)},
    {'metric': 'Top-1000 precision',         'value': round(test_results.head(1000)['actual'].mean(), 3)},
    {'metric': 'Test set base rate',         'value': round(y_test.mean(), 3)},
    {'metric': 'Train size',                 'value': len(X_train)},
    {'metric': 'Test size',                  'value': len(X_test)},
    {'metric': 'Features used',              'value': X.shape[1]},
])
metrics_df.to_csv(METRICS_OUT, index=False)
print(f"✓ Saved metrics summary to: {METRICS_OUT}")