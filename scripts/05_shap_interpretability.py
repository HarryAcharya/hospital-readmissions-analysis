"""
Phase 3 (Step B): SHAP interpretability for the deployed model.

For a healthcare deployment, clinicians need to know WHY the model
flagged a specific patient. SHAP provides:
  - Global view: what does the model lean on across all patients?
  - Local view:  why did THIS patient get THIS risk score?

We use the same logistic regression as Step A (the deployed model).

Reads:  data/processed/diabetic_clean.csv
Writes: dashboard/shap_global_summary.png
        dashboard/shap_example_patient.png
        data/processed/shap_global_importance.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# -------------------------------------------------------------
# 0. Paths
# -------------------------------------------------------------
PROJECT_ROOT  = Path(__file__).resolve().parent.parent
INPUT_FILE    = PROJECT_ROOT / "data" / "processed" / "diabetic_clean.csv"
PLOTS_DIR     = PROJECT_ROOT / "dashboard"
SHAP_GLOBAL_CSV = PROJECT_ROOT / "data" / "processed" / "shap_global_importance.csv"

PLOTS_DIR.mkdir(exist_ok=True)

print(f"Loading: {INPUT_FILE}")
df = pd.read_csv(INPUT_FILE)
print(f"  Loaded {len(df):,} rows\n")


# -------------------------------------------------------------
# 1. Same feature engineering as the deployed model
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

df_model = df.copy()
for col in CATEGORICAL_FEATURES:
    df_model[col] = df_model[col].astype(str).fillna('Unknown')
for col in NUMERIC_FEATURES:
    df_model[col] = df_model[col].fillna(0)

X_numeric = df_model[NUMERIC_FEATURES].copy()
X_cat     = pd.get_dummies(df_model[CATEGORICAL_FEATURES], drop_first=True)
X = pd.concat([X_numeric, X_cat], axis=1)
y = df_model[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42,
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# Wrap scaled arrays back into DataFrames so SHAP keeps column names
X_train_s = pd.DataFrame(X_train_s, columns=X.columns, index=X_train.index)
X_test_s  = pd.DataFrame(X_test_s,  columns=X.columns, index=X_test.index)

print("Training logistic regression...")
model = LogisticRegression(max_iter=1000, class_weight='balanced',
                           random_state=42, solver='lbfgs')
model.fit(X_train_s, y_train)
print("  Training complete.\n")


# -------------------------------------------------------------
# 2. SHAP global explanation
# -------------------------------------------------------------
# LinearExplainer is the fast path for linear models like logistic
# regression. For a tree model we'd use TreeExplainer.
print("Computing SHAP values (this takes ~30 seconds)...")
explainer = shap.LinearExplainer(model, X_train_s)
shap_values = explainer.shap_values(X_test_s)
print("  SHAP computation complete.\n")


# -------------------------------------------------------------
# 3. Global SHAP summary plot
# -------------------------------------------------------------
# This is the headline plot. It shows the top features by mean
# absolute SHAP value, with the color showing whether high values
# of the feature push the prediction up (red) or down (blue).

print("Generating global SHAP summary plot...")
plt.figure(figsize=(10, 7))
shap.summary_plot(shap_values, X_test_s, max_display=15, show=False)
plt.title('Global SHAP Summary — What Drives Readmission Risk?', fontsize=13, pad=20)
plt.tight_layout()
plot_path = PLOTS_DIR / 'shap_global_summary.png'
plt.savefig(plot_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Saved: {plot_path}\n")


# -------------------------------------------------------------
# 4. SHAP global importance as a CSV (for the dashboard)
# -------------------------------------------------------------
# The summary plot is visual; we also want a numeric table.
mean_abs_shap = np.abs(shap_values).mean(axis=0)
shap_importance = pd.DataFrame({
    'feature':         X.columns,
    'mean_abs_shap':   mean_abs_shap,
}).sort_values('mean_abs_shap', ascending=False).head(20)

print("Top 20 features by SHAP importance:")
print(shap_importance.to_string(index=False))
print()
shap_importance.to_csv(SHAP_GLOBAL_CSV, index=False)
print(f"✓ Saved SHAP importance table: {SHAP_GLOBAL_CSV}\n")


# -------------------------------------------------------------
# 5. Patient-level explanation (the local view)
# -------------------------------------------------------------
# Pick one example patient from the high-risk decile and show
# why the model flagged them. We use a "waterfall" plot - it
# starts at the base rate and shows each feature pushing the
# prediction up or down to the final score.

y_pred_proba = model.predict_proba(X_test_s)[:, 1]

# Find a high-risk patient who actually was readmitted (good example)
test_with_pred = X_test_s.copy()
test_with_pred['pred'] = y_pred_proba
test_with_pred['actual'] = y_test.values

high_risk_actuals = test_with_pred[test_with_pred['actual'] == 1].sort_values('pred', ascending=False)
example_idx_in_test = high_risk_actuals.index[5]  # 6th highest-risk actual readmit
example_position    = X_test_s.index.get_loc(example_idx_in_test)

print(f"Generating patient-level explanation for example patient...")
print(f"  Model risk score:  {y_pred_proba[example_position]:.1%}")
print(f"  Actually readmitted: Yes\n")

# SHAP Explanation object for the example
example_explanation = shap.Explanation(
    values=shap_values[example_position],
    base_values=explainer.expected_value,
    data=X_test_s.iloc[example_position].values,
    feature_names=X.columns.tolist(),
)

plt.figure(figsize=(11, 7))
shap.plots.waterfall(example_explanation, max_display=12, show=False)
plt.title(f'Why was this patient flagged? '
          f'(Model risk: {y_pred_proba[example_position]:.1%})',
          fontsize=13, pad=20)
plt.tight_layout()
patient_plot_path = PLOTS_DIR / 'shap_example_patient.png'
plt.savefig(patient_plot_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Saved: {patient_plot_path}\n")


print("=" * 60)
print("PHASE 3 (Step B) COMPLETE")
print("=" * 60)
print(f"Two plots saved to: {PLOTS_DIR}")
print(f"  - shap_global_summary.png  (for the memo)")
print(f"  - shap_example_patient.png (for the appendix)")
print(f"SHAP importance table saved to: {SHAP_GLOBAL_CSV}")