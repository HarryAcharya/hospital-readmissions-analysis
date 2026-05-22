"""
Phase 1: Data Loading and Cleaning

Reads:  data/raw/diabetic_data.csv
Writes: data/processed/diabetic_clean.csv

This script handles the three healthcare-specific cleaning steps that
matter most for readmission analysis:
  1. Removes expired patients (they have readmitted=NO but cannot be
     readmitted - they died in the hospital. Including them corrupts
     the model.)
  2. Deduplicates to first encounter per patient (prevents data leakage
     where a model 'memorizes' patients by seeing them in both train
     and test sets).
  3. Maps ICD-9 diagnosis codes to broad clinical categories
     (Circulatory, Respiratory, Diabetes, etc.) instead of leaving
     them as 5-digit codes the model can't generalize from.
"""

from pathlib import Path
import pandas as pd
import numpy as np

# -------------------------------------------------------------
# 0. Path setup
# -------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE   = PROJECT_ROOT / "data" / "raw" / "diabetic_data.csv"
OUTPUT_FILE  = PROJECT_ROOT / "data" / "processed" / "diabetic_clean.csv"

print(f"Loading: {INPUT_FILE}")
# 'na_values=?' tells pandas to treat the literal character ? as missing.
# The UCI dataset uses ? instead of empty cells for missing values.
df = pd.read_csv(INPUT_FILE, na_values=['?'])
print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns\n")


# -------------------------------------------------------------
# 1. Create the target variable
# -------------------------------------------------------------
# The 'readmitted' column has three values: 'NO', '<30', '>30'.
# Our business question is about 30-day readmissions, so we collapse
# this into a binary 0/1 target:
#   '<30'  -> 1 (readmitted within 30 days = what CMS penalizes)
#   'NO'   -> 0
#   '>30'  -> 0 (readmitted later, but not in the penalty window)
df['readmit_30'] = (df['readmitted'] == '<30').astype(int)

print(f"Target distribution before any cleaning:")
print(f"  Readmitted within 30 days: {df['readmit_30'].sum():,} "
      f"({df['readmit_30'].mean():.1%})")
print(f"  Not readmitted within 30 days: {(1 - df['readmit_30']).sum():,}\n")


# -------------------------------------------------------------
# 2. Remove expired patients
# -------------------------------------------------------------
# discharge_disposition_id is a code (look at IDS_mapping.csv for the
# full list). These codes mean the patient died or entered hospice:
#   11 = Expired
#   13 = Hospice / home
#   14 = Hospice / medical facility
#   19 = Expired at home (Medicare/Medicaid)
#   20 = Expired in medical facility
#   21 = Expired, place unknown
# A dead patient CANNOT be readmitted. Their readmitted=NO label is
# correct technically but misleading for our model.
expired_codes = [11, 13, 14, 19, 20, 21]
before = len(df)
df = df[~df['discharge_disposition_id'].isin(expired_codes)]
print(f"Removed {before - len(df):,} expired/hospice patients "
      f"(can't be readmitted by definition)")


# -------------------------------------------------------------
# 3. Deduplicate to first encounter per patient
# -------------------------------------------------------------
# A single patient can appear MANY times (some 5+, some 30+).
# If we train on encounter #1 and test on encounter #3 of the SAME
# patient, the model just memorizes the patient instead of learning
# real risk patterns. This is called 'data leakage' and is the #1
# mistake in healthcare ML.
#
# Solution: keep only the EARLIEST encounter per patient_nbr.
before = len(df)
df = df.sort_values('encounter_id').drop_duplicates('patient_nbr', keep='first')
print(f"Removed {before - len(df):,} duplicate patient encounters "
      f"(kept first encounter only to prevent leakage)")
print(f"  Remaining: {len(df):,} unique patients\n")


# -------------------------------------------------------------
# 4. Drop sparse / unusable columns
# -------------------------------------------------------------
# weight: 97% missing - useless
# payer_code: 40% missing and high cardinality
# medical_specialty: 49% missing and high cardinality
# These three columns can't be salvaged. Drop them.
cols_to_drop = ['weight', 'payer_code', 'medical_specialty']
df = df.drop(columns=cols_to_drop)
print(f"Dropped sparse columns: {cols_to_drop}\n")


# -------------------------------------------------------------
# 5. Map ICD-9 diagnosis codes to clinical categories
# -------------------------------------------------------------
# diag_1 / diag_2 / diag_3 are 5-character ICD-9 codes (250, 401.1,
# E812, V57, etc.) - far too granular for a model to generalize from.
# We bucket them into the standard 9 clinical categories used in
# health services research.
def icd9_bucket(code):
    """Map an ICD-9 code to a broad clinical category."""
    if pd.isna(code):
        return 'Unknown'
    try:
        c = float(code)
    except (ValueError, TypeError):
        # Codes starting with E (external causes) or V (supplementary)
        return 'Other'
    if 390 <= c <= 459 or c == 785: return 'Circulatory'
    if 460 <= c <= 519 or c == 786: return 'Respiratory'
    if 520 <= c <= 579 or c == 787: return 'Digestive'
    if 250 <= c < 251:              return 'Diabetes'
    if 800 <= c <= 999:             return 'Injury'
    if 710 <= c <= 739:             return 'Musculoskeletal'
    if 580 <= c <= 629 or c == 788: return 'Genitourinary'
    if 140 <= c <= 239:             return 'Neoplasms'
    return 'Other'

df['diag1_bucket'] = df['diag_1'].apply(icd9_bucket)
df['diag2_bucket'] = df['diag_2'].apply(icd9_bucket)
df['diag3_bucket'] = df['diag_3'].apply(icd9_bucket)

print("Diagnosis category breakdown (primary diagnosis):")
print(df['diag1_bucket'].value_counts())
print()


# -------------------------------------------------------------
# 6. Convert age bucket to numeric midpoint
# -------------------------------------------------------------
# The 'age' column has buckets like '[60-70)'. For modeling we want
# a numeric version. We map each bucket to its midpoint.
age_midpoints = {
    '[0-10)':   5,   '[10-20)': 15,  '[20-30)': 25,  '[30-40)': 35,
    '[40-50)': 45,   '[50-60)': 55,  '[60-70)': 65,  '[70-80)': 75,
    '[80-90)': 85,   '[90-100)': 95,
}
df['age_num'] = df['age'].map(age_midpoints)


# -------------------------------------------------------------
# 7. Final sanity check
# -------------------------------------------------------------
final_rate = df['readmit_30'].mean()
print(f"=" * 60)
print(f"PHASE 1 COMPLETE")
print(f"=" * 60)
print(f"Final dataset shape:           {df.shape}")
print(f"Final 30-day readmission rate: {final_rate:.2%}")
print(f"  (Expected around 11% - typical for this dataset)")
print()


# -------------------------------------------------------------
# 8. Save
# -------------------------------------------------------------
df.to_csv(OUTPUT_FILE, index=False)
print(f"✓ Saved cleaned dataset to: {OUTPUT_FILE}")
print(f"  Size: {OUTPUT_FILE.stat().st_size / 1e6:.1f} MB")