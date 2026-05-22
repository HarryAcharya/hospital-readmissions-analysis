"""
Phase 2 Export: save segment tables for the Tableau / Power BI dashboard.

Reads:  data/processed/diabetic_clean.csv
Writes: data/processed/seg_*.csv (one file per segment dimension)
"""
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE   = PROJECT_ROOT / "data" / "processed" / "diabetic_clean.csv"
OUTPUT_DIR   = PROJECT_ROOT / "data" / "processed"

df = pd.read_csv(INPUT_FILE)
print(f"Loaded {len(df):,} rows\n")

book_rate = df['readmit_30'].mean()


# Helper: segment table builder
def segment_table(df, col, type_label):
    seg = df.groupby(col, observed=True).agg(
        encounters   = ('readmit_30', 'count'),
        readmissions = ('readmit_30', 'sum'),
        readmit_rate = ('readmit_30', 'mean'),
    ).reset_index()
    seg.rename(columns={col: 'segment_value'}, inplace=True)
    seg['segment_type'] = type_label
    seg['readmit_rate_pct'] = (seg['readmit_rate'] * 100).round(2)
    seg['lift_vs_book']     = (seg['readmit_rate'] / book_rate).round(2)
    return seg


# 1. Age
age_seg = segment_table(df, 'age', 'Age')

# 2. Diagnosis
diag_seg = segment_table(df, 'diag1_bucket', 'Primary Diagnosis')

# 3. Prior inpatient (we need to recreate the bucket because the saved
#    CSV doesn't have it - it was created inline in the notebook)
df['prior_inpatient_bucket'] = pd.cut(
    df['number_inpatient'],
    bins=[-0.5, 0.5, 1.5, 3.5, 100],
    labels=['0 prior', '1 prior', '2-3 prior', '4+ prior']
)
prior_seg = segment_table(df, 'prior_inpatient_bucket', 'Prior Inpatient Stays')

# 4. Discharge disposition (using the top 8)
top_dispositions = df['discharge_disposition_id'].value_counts().head(8).index.tolist()
disp_df = df[df['discharge_disposition_id'].isin(top_dispositions)].copy()
disposition_names = {
    1:'1: Home (self-care)', 2:'2: Another hospital', 3:'3: Skilled nursing (SNF)',
    4:'4: Intermediate care', 5:'5: Other inpatient', 6:'6: Home w/ home health',
    7:'7: AMA (left against advice)', 8:'8: Home w/ IV provider',
    9:'9: Inpatient — admitted', 18:'18: Disposition unknown',
    22:'22: Discharged to rehab', 25:'25: Not mapped',
}
disp_df['disp_name'] = disp_df['discharge_disposition_id'].map(disposition_names).fillna('Other')
disp_seg = segment_table(disp_df, 'disp_name', 'Discharge Disposition')

# 5. Length of stay
df['los_bucket'] = pd.cut(
    df['time_in_hospital'],
    bins=[-0.5, 1.5, 3.5, 6.5, 9.5, 100],
    labels=['1 day', '2-3 days', '4-6 days', '7-9 days', '10+ days']
)
los_seg = segment_table(df, 'los_bucket', 'Length of Stay')

# Combine into one tall table for Tableau / Power BI
all_segs = pd.concat([age_seg, diag_seg, prior_seg, disp_seg, los_seg], ignore_index=True)
all_segs['segment_value'] = all_segs['segment_value'].astype(str)

# Reorder columns
all_segs = all_segs[['segment_type', 'segment_value', 'encounters',
                     'readmissions', 'readmit_rate_pct', 'lift_vs_book']]

print("All segments combined:")
print(all_segs.to_string(index=False))

# Save
out_path = OUTPUT_DIR / "segments_for_dashboard.csv"
all_segs.to_csv(out_path, index=False)
print(f"\n✓ Saved to: {out_path}")

# Also save book-level KPIs as separate small file
total_encounters  = len(df)
total_readmits    = int(df['readmit_30'].sum())
book_lift_factor  = 1.0
kpis = pd.DataFrame([
    {'metric': '1. Total Encounters',     'value_text': f"{total_encounters:,}"},
    {'metric': '2. 30-Day Readmit Rate',  'value_text': f"{book_rate:.2%}"},
    {'metric': '3. Readmissions',         'value_text': f"{total_readmits:,}"},
    {'metric': '4. Regional Benchmark',   'value_text': "11.0%"},  # the brief states this
    {'metric': '5. Excess Readmits/Yr',   'value_text': f"~{int((book_rate - 0.11) * total_encounters):,}" if book_rate > 0.11 else "None vs. benchmark"},
])
print("\nKPIs:")
print(kpis.to_string(index=False))
kpis.to_csv(OUTPUT_DIR / "kpis_for_dashboard.csv", index=False)
print(f"✓ Saved KPIs to: {OUTPUT_DIR / 'kpis_for_dashboard.csv'}")