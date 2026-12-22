# Machine Failure Early Warning System (Project 26)


[![ML & App CI](https://github.com/joseph-akram/machine-failure-early-warning/actions/workflows/ci.yml/badge.svg)](https://github.com/joseph-akram/machine-failure-early-warning/actions/workflows/ci.yml)
End-to-end, explainable, and deployable Machine Learning system for predicting imminent industrial milling machine failures from sensor telemetry.

## 1. Problem Definition & Dataset Provenance
- **Real-World Problem:** Unplanned equipment breakdowns cause costly downtime and equipment damage. Early failure risk scoring enables factory operators and maintenance engineers to inspect high-risk machines before failure.
- **Task Type:** Supervised Binary Classification (`Machine failure`: `0` = Normal, `1` = Failure).
- **Success Criteria:** Prioritize Recall (>= 0.80), F1 (>= 0.80), PR-AUC, ROC-AUC (>= 0.95), and calibrated probabilities (low Brier Score / ECE) rather than raw accuracy alone.
- **Dataset Provenance:** UCI AI4I 2020 Predictive Maintenance Dataset (Matzka, 2020), License: **CC BY 4.0** (10,000 rows, ~3.39% failures).
  - Official UCI CSV: https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv
  - Automatically detects any `.csv` placed inside `data/` and supports both official UCI columns (`Machine failure`, `TWF..RNF`) and Kaggle variants (`Target`, `Failure Type`).
- **Leakage & ID Handling:** Excluded ID columns (`UDI`, `Product ID`) and all post-outcome failure mode indicators (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`, `Failure Type`) from model inputs `X`; failure modes are reserved strictly for post-hoc error diagnostics. No personal identifiers exist.
- **Limitations:** Synthetic dataset simulating a milling process. The application is an operator **decision-support prototype** and must not replace physical safety interlocks without site-specific calibration.

## 2. Cleaning, EDA & Feature Engineering
- Audited missing values, exact duplicates, data types, physical sensor constraints (`Process Temp >= Air Temp`, `RPM > 0`, `Torque > 0`, `Tool Wear >= 0`), and IQR/Z-score outliers (`outputs/reports/data_cleaning_report.csv`, `outlier_analysis.csv`).
- Retained extreme torque/speed outliers after confirming their failure rate far exceeds the 3.39% baseline.
- Conducted Univariate (histograms, boxplots, count plots, skewness/kurtosis), Bivariate (correlation heatmap, scatter, target boxplots, GroupBy), and Multivariate (VIF, PCA 2D) analyses (`outputs/figures/`).
- Engineered 3 physics-grounded features strictly inside `sklearn.Pipeline`:
  1. `temp_diff_k = process_temp_k - air_temp_k` (heat dissipation)
  2. `power_w = torque_nm * (rotational_speed_rpm * 2 * pi / 60)` (mechanical power)
  3. `overstrain_proxy = torque_nm * tool_wear_min` (mechanical overstrain)
- Validated performance with vs. without engineered features (`outputs/reports/feature_engineering_comparison.csv`).

## 3. Modeling, Evaluation, Calibration & XAI
- Compared 3 distinct algorithm families via 5-Fold Stratified CV: **Logistic Regression** (Linear), **Random Forest** (Bagging), and **XGBoost** (Gradient Boosting) — Default Baseline vs. RandomizedSearchCV Tuned with runtime and complexity tracking (`outputs/reports/model_comparison.csv`).
- Handled class imbalance inside training folds only (`class_weight` / `scale_pos_weight`).
- Checked probability reliability via Platt calibration (`CalibratedClassifierCV`), Brier Score, ECE, and Calibration Curves (`06_evaluation_and_calibration.png`).
- Evaluated once on an untouched 20% stratified test split and logged all False Negatives / False Positives (`outputs/reports/error_analysis_cases.csv`).
- Applied **SHAP** for global importance and local per-machine explanations (`07_shap_*.png`), plus auto-generated full written workflow summary (`outputs/reports/project_summary_report.md`).

## 4. Reproducible Local Launch Instructions (VS Code)
1. Place your downloaded CSV file (`ai4i2020.csv` or any `.csv` name) inside the `data/` folder.
2. Open the `machine-failure-early-warning` folder in VS Code (`File -> Open Folder`) and open Terminal (`Terminal -> New Terminal`).
3. Create and activate a virtual environment:
   - **Windows:**
     ```bash
     python -m venv .venv
     .venv\Scripts\activate
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Run the complete training, EDA, evaluation, calibration, SHAP, and report pipeline:
   ```bash
   python train_pipeline.py
   ```
6. Launch the Streamlit Operator Risk & Alert Panel:
   ```bash
   streamlit run app.py
   ```
