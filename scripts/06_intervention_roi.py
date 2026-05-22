"""
Phase 3 (Step C): Intervention targeting + ROI calculation.

Translates the model's risk scores into a business case for the
transitional care intervention program.

Assumptions (all documented and stress-tested below):
  - Intervention capacity:        500 patients per month
  - Average readmission cost:     $15,000 (industry standard)
  - Intervention effectiveness:   30% relative reduction in readmissions
                                  (Naylor et al., Coleman Care Transitions)
  - Per-patient program cost:     $400

Reads:  data/processed/model_predictions.csv  (from Phase 3 Step A)
Writes: data/processed/roi_scenarios.csv
        data/processed/targeted_patient_profile.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREDS_FILE   = PROJECT_ROOT / "data" / "processed" / "model_predictions.csv"
CLEAN_FILE   = PROJECT_ROOT / "data" / "processed" / "diabetic_clean.csv"
ROI_OUT      = PROJECT_ROOT / "data" / "processed" / "roi_scenarios.csv"
PROFILE_OUT  = PROJECT_ROOT / "data" / "processed" / "targeted_patient_profile.csv"

# -------------------------------------------------------------
# Core assumptions (all documented in the memo)
# -------------------------------------------------------------
INTERVENTION_CAPACITY_MONTHLY = 500
COST_PER_READMISSION          = 15_000
INTERVENTION_EFFECTIVENESS    = 0.30   # 30% relative reduction
PROGRAM_COST_PER_PATIENT      = 400


# -------------------------------------------------------------
# 1. Load model predictions
# -------------------------------------------------------------
preds = pd.read_csv(PREDS_FILE)
print(f"Loaded {len(preds):,} test-set predictions\n")

# preds has columns: risk_score, actual, decile (from Phase 3 Step A)


# -------------------------------------------------------------
# 2. Base case: target the top 500 risk-scored patients
# -------------------------------------------------------------
# The test set is ~14K patients (20% of cleaned data). To extrapolate
# to a full year, we need to think about what 500/month means
# operationally.
#
# Our test set represents 1 unit of time (20% of all annual discharges).
# So in a full year, we'd be enrolling 500 × 12 = 6,000 patients.
# But within the test set's smaller scale, we look at top 500 directly.

top_500 = preds.head(INTERVENTION_CAPACITY_MONTHLY)

# Without intervention: how many in the top 500 actually got readmitted?
baseline_readmits_in_top500 = top_500['actual'].sum()
baseline_rate_top500        = top_500['actual'].mean()

# With intervention: 30% fewer
avoided_readmits_top500 = baseline_readmits_in_top500 * INTERVENTION_EFFECTIVENESS
remaining_readmits_top500 = baseline_readmits_in_top500 - avoided_readmits_top500

# Financial impact
gross_savings_per_test_period = avoided_readmits_top500 * COST_PER_READMISSION
program_cost_per_test_period  = INTERVENTION_CAPACITY_MONTHLY * PROGRAM_COST_PER_PATIENT
net_savings_per_test_period   = gross_savings_per_test_period - program_cost_per_test_period

# Annualize: test set is 20% of one year of discharges, so
# annual impact = test_period_impact / 0.20 = test_period * 5
ANNUALIZATION = 1 / 0.20  # = 5
annual_avoided        = avoided_readmits_top500 * ANNUALIZATION
annual_gross_savings  = gross_savings_per_test_period * ANNUALIZATION
annual_program_cost   = program_cost_per_test_period * ANNUALIZATION
annual_net_savings    = net_savings_per_test_period * ANNUALIZATION
annual_enrolled       = INTERVENTION_CAPACITY_MONTHLY * ANNUALIZATION

print("=" * 65)
print("BASE CASE: Target the top 500 model-scored patients")
print("=" * 65)
print(f"In the test-set sample (20% of annual volume):")
print(f"  Top-500 baseline readmissions:    {int(baseline_readmits_in_top500):>5}")
print(f"  Top-500 baseline readmit rate:    {baseline_rate_top500:>6.1%}")
print(f"  Avoided (30% effectiveness):      {avoided_readmits_top500:>5.0f}")
print()
print(f"Annualized impact (extrapolated to full year):")
print(f"  Patients enrolled:                {int(annual_enrolled):>7,}")
print(f"  Avoided readmissions:             {int(annual_avoided):>7,}")
print(f"  Gross savings:                    ${annual_gross_savings:>10,.0f}")
print(f"  Program cost:                     ${annual_program_cost:>10,.0f}")
print(f"  NET ANNUAL SAVINGS:               ${annual_net_savings:>10,.0f}")
print(f"  ROI multiple:                     {annual_gross_savings / annual_program_cost:>9.1f}x")
print()


# -------------------------------------------------------------
# 3. Stress test: vary the assumptions
# -------------------------------------------------------------
# Stakeholders always push back on assumptions. The memo answers
# the pushback in advance by showing the recommendation holds up
# across pessimistic scenarios.

print("=" * 65)
print("STRESS TEST: How sensitive is the result?")
print("=" * 65)

scenarios = []
effectiveness_levels = [0.20, 0.30, 0.40]  # pessimistic / base / optimistic
cost_levels          = [10_000, 15_000, 20_000]  # readmission cost range

for eff in effectiveness_levels:
    for cost in cost_levels:
        avoided    = baseline_readmits_in_top500 * eff * ANNUALIZATION
        gross_save = avoided * cost
        net_save   = gross_save - annual_program_cost
        scenarios.append({
            'effectiveness':         f"{eff:.0%}",
            'cost_per_readmit':      cost,
            'annual_avoided':        int(avoided),
            'annual_gross_savings':  int(gross_save),
            'annual_program_cost':   int(annual_program_cost),
            'annual_net_savings':    int(net_save),
            'roi_multiple':          round(gross_save / annual_program_cost, 1),
        })

scenarios_df = pd.DataFrame(scenarios)
print(scenarios_df.to_string(index=False))
print()
print(f"In the WORST-case stress test (effectiveness=20%, cost=$10K):")
worst = scenarios_df.iloc[0]
print(f"  Annual net savings:  ${worst['annual_net_savings']:,}")
print(f"  ROI:                 {worst['roi_multiple']}x")
print()


# -------------------------------------------------------------
# 4. Profile of the targeted patients (the "who" of the rule)
# -------------------------------------------------------------
# We need to regenerate the SAME train/test split AND the same
# risk scores, then join the clean rows to the predictions by
# their shared positional index — not by .index, which got lost
# in the previous version.

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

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

clean = pd.read_csv(CLEAN_FILE)
df_model = clean.copy()
for col in CATEGORICAL_FEATURES:
    df_model[col] = df_model[col].astype(str).fillna('Unknown')
for col in NUMERIC_FEATURES:
    df_model[col] = df_model[col].fillna(0)

X = pd.concat([
    df_model[NUMERIC_FEATURES],
    pd.get_dummies(df_model[CATEGORICAL_FEATURES], drop_first=True)
], axis=1)
y = df_model['readmit_30']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# Re-train the model and re-score the test set IN-PLACE,
# so the risk scores and the clean rows are aligned by their
# original index from the cleaned dataframe.
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)
model_for_profile = LogisticRegression(
    max_iter=1000, class_weight='balanced',
    random_state=42, solver='lbfgs'
)
model_for_profile.fit(X_train_s, y_train)
test_scores = model_for_profile.predict_proba(X_test_s)[:, 1]

# Now both come from the same X_test - use its index to look up clean rows
test_clean = clean.loc[X_test.index].copy()
test_clean['risk_score'] = test_scores
test_clean['actual']     = y_test.values
test_clean = test_clean.sort_values('risk_score', ascending=False)

top_500_full = test_clean.head(500)
overall      = test_clean

profile = pd.DataFrame([
    {'characteristic': 'Avg age',
     'top_500_value':       f"{top_500_full['age_num'].mean():.1f}",
     'overall_book_value':  f"{overall['age_num'].mean():.1f}"},
    {'characteristic': 'Avg prior inpatient stays (12mo)',
     'top_500_value':       f"{top_500_full['number_inpatient'].mean():.2f}",
     'overall_book_value':  f"{overall['number_inpatient'].mean():.2f}"},
    {'characteristic': 'Avg prior ED visits (12mo)',
     'top_500_value':       f"{top_500_full['number_emergency'].mean():.2f}",
     'overall_book_value':  f"{overall['number_emergency'].mean():.2f}"},
    {'characteristic': 'Avg length of stay (days)',
     'top_500_value':       f"{top_500_full['time_in_hospital'].mean():.1f}",
     'overall_book_value':  f"{overall['time_in_hospital'].mean():.1f}"},
    {'characteristic': 'Avg number of medications',
     'top_500_value':       f"{top_500_full['num_medications'].mean():.1f}",
     'overall_book_value':  f"{overall['num_medications'].mean():.1f}"},
    {'characteristic': '% discharged to SNF',
     'top_500_value':       f"{(top_500_full['discharge_disposition_id'] == 3).mean():.1%}",
     'overall_book_value':  f"{(overall['discharge_disposition_id'] == 3).mean():.1%}"},
    {'characteristic': '% discharged to rehab',
     'top_500_value':       f"{(top_500_full['discharge_disposition_id'] == 22).mean():.1%}",
     'overall_book_value':  f"{(overall['discharge_disposition_id'] == 22).mean():.1%}"},
    {'characteristic': '% discharged home',
     'top_500_value':       f"{(top_500_full['discharge_disposition_id'] == 1).mean():.1%}",
     'overall_book_value':  f"{(overall['discharge_disposition_id'] == 1).mean():.1%}"},
    {'characteristic': 'Actual readmission rate',
     'top_500_value':       f"{top_500_full['actual'].mean():.1%}",
     'overall_book_value':  f"{overall['actual'].mean():.1%}"},
])

print("=" * 65)
print("PROFILE: Who are the top-500 targeted patients?")
print("=" * 65)
print(profile.to_string(index=False))
print()


# -------------------------------------------------------------
# 5. Save outputs
# -------------------------------------------------------------
scenarios_df.to_csv(ROI_OUT, index=False)
print(f"✓ Saved ROI scenarios to:           {ROI_OUT}")
profile.to_csv(PROFILE_OUT, index=False)
print(f"✓ Saved targeted patient profile to: {PROFILE_OUT}")

print()
print("=" * 65)
print("PHASE 3 COMPLETE — model, interpretation, and business case")
print("=" * 65)