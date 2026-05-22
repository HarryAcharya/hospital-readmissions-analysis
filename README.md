# Hospital 30-Day Readmissions — Targeting High-Risk Discharges

**Predictive analytics project for a hospital care management team.** Identifies the 500 patients per month most likely to be readmitted within 30 days, sized to a real intervention budget. Projects $2.35M in net annual savings at 3.4x ROI, robust to pessimistic stress-test assumptions.

[Case Study Memo](memo/case_study.pdf) | [Python Code](scripts/) | [Power BI Dashboard](dashboard/hospital_readmissions_dashboard.pbix)

---

## Headline Result

| Metric | Value |
| --- | --- |
| Patients analyzed | 69,990 unique encounters |
| Book readmission rate | 8.98% (better than 11% regional benchmark) |
| Model AUC-ROC | 0.65 (logistic regression on 79 features) |
| Top-500 precision | 29.8% (3.3x the book average) |
| Projected net annual savings | **$2,352,500** |
| Stress-tested worst case | $490,000 (still positive) |

The single strongest predictor of readmission is prior 12-month inpatient utilization. Patients with 4+ prior hospitalizations readmit at 29.3%, which is 3.6x the book average. Discharge to inpatient rehab (26.4%) and skilled nursing (13.4%) are the next strongest signals. These three variables — prior utilization, discharge disposition, and length of stay — drive most of the model.

## Business Question

Care management capacity is limited. With budget for 500 transitional care enrollments per month, which 500 patients should the team prioritize to maximize avoided readmissions and protect against CMS readmission penalties?

## Approach

1. **Clean the UCI Diabetes 130-Hospitals dataset** (101,766 encounters down to 69,990 unique patients) by removing expired patients (cannot be readmitted), deduplicating to first encounter per patient (prevents data leakage), and bucketing ICD-9 diagnosis codes into clinical categories.
2. **Explore readmission drivers** across age, diagnosis, prior utilization, discharge disposition, and length of stay. Identify the dominant signal (prior inpatient utilization).
3. **Train and compare two models** (logistic regression and XGBoost) on 79 engineered features. Deploy logistic regression after XGBoost provides no meaningful lift.
4. **Interpret the model with SHAP** to give clinicians per-patient explanations of risk scores.
5. **Translate model output into a business case**, with stress-tested ROI across 9 effectiveness and cost scenarios.

## Key Findings

**Finding 1.** Prior 12-month inpatient utilization is the dominant predictor. Patients with 0 prior stays readmit at 8.1%; patients with 4+ prior stays readmit at **29.3%**.

**Finding 2.** Discharge disposition tracks clinical complexity. Discharge to inpatient rehab is associated with **26.4%** readmission, versus 7.0% for routine home discharge.

**Finding 3.** The model concentrates risk effectively. The top decile of model-scored patients shows a 21.1% readmission rate vs 3.6% in the bottom decile. This 5.8x risk gradient is sufficient for operational targeting.

## Recommendation

Enroll the top 500 monthly model-scored patients in a transitional care management program (48-hour post-discharge call, 7-day primary care follow-up, pharmacist medication reconciliation, patient education). Use a simple operational fallback rule for periods when the model is offline: enroll any patient with 2+ prior inpatient stays in the past 12 months, or any patient discharged to inpatient rehab, SNF, or another acute facility.

Stress-tested across 3 effectiveness levels (20%, 30%, 40%) and 3 readmission cost assumptions ($10K, $15K, $20K). Every scenario produces positive net savings.

## Repository Structure


## Reproducing the Analysis

1. Download the UCI Diabetes 130-Hospitals dataset and place `diabetic_data.csv` and `IDS_mapping.csv` in `data/raw/`. Source: https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
2. Install dependencies: `pip install pandas numpy scikit-learn xgboost shap seaborn matplotlib`
3. Run scripts in order: `python scripts/01_clean_data.py` then `02_export_segments.py` then `03_train_model.py` then `04_train_xgboost.py` then `05_shap_interpretability.py` then `06_intervention_roi.py`
4. Open `dashboard/hospital_readmissions_dashboard.pbix` in Power BI Desktop.

## What I Learned

- **Healthcare prediction is genuinely harder than financial prediction.** AUC 0.65 is the published ceiling on this dataset; real lift comes from concentrating intervention dollars on the top decile, not from chasing more model accuracy.
- **Simple beats fancy when interpretability matters.** XGBoost improved AUC by 0.002 over logistic regression. Not meaningfully better, but cost the per-patient SHAP explanations that clinicians need to trust a model. Logistic regression won on operational grounds.
- **Two cleaning decisions changed the project.** Removing expired patients and deduplicating to first-encounter-per-patient dropped the dataset by 31% but produced a model that would actually work in production. Without those steps, model AUC would be inflated by data leakage.
- **The strongest signal was operational, not clinical.** Discharge disposition (where the patient went after the hospital) is a proxy for clinical complexity. Targeting can be done from the EMR without needing a model. This is a useful fallback that increases stakeholder trust.

## Author

**Hari Acharya**
