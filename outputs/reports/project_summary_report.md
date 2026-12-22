# Machine Failure Early Warning — End-to-End Report

## 01. Problem Definition & Data Understanding
- **Source File:** `ai4i2020.csv` (UCI AI4I 2020 Predictive Maintenance, Matzka 2020, CC BY 4.0, Synthetic).
- **Shape:** 10,000 rows x 14 columns | **Task:** Binary Classification (`machine_failure`).
- **Users & Objective:** Factory operators & maintenance teams; flag high-risk machines early (Success Criteria: Recall >= 0.80, F1 >= 0.80, ROC-AUC >= 0.95, calibrated probabilities).
- **Excluded Columns:** IDs (`['udi', 'product_id']`), Post-Outcome Leakage (`['twf', 'hdf', 'pwf', 'osf', 'rnf']`). No personal identifiers exist.
- **Limitation:** Dataset is synthetic; prototype is for operator decision support only, not autonomous safety shutdown.

## 02. Data Cleaning & Outlier Audit
| check | before | after | action |
| --- | --- | --- | --- |
| Rows | 10000 | 10000 | Removed exact duplicates and physically impossible rows if any |
| Columns | 14 | 7 | Dropped IDs ['udi', 'product_id'] and leakage ['twf', 'hdf', 'pwf', 'osf', 'rnf'] |
| Missing | 0 | 0 | Median/mode imputers kept inside pipeline |
| Duplicates | 0 | 0 | Product ID dupes: 0 |
| Physical Errors | 0 | 0 | Verified process_temp >= air_temp, rpm > 0, torque > 0, wear >= 0 |
| Label Audit | RNF:18/NoMode:9 | Kept | Preserved official UCI target |
| IQR Outliers | 487 | Kept | Elevated failure rate signal |

| feature | iqr | iqr_pct | z_gt3 | fail_pct_in_iqr | decision |
| --- | --- | --- | --- | --- | --- |
| air_temp_k | 0 | 0.0 | 0 | 0.0 | KEEP |
| process_temp_k | 0 | 0.0 | 0 | 0.0 | KEEP |
| rotational_speed_rpm | 418 | 4.18 | 164 | 8.37 | KEEP |
| torque_nm | 69 | 0.69 | 25 | 89.86 | KEEP |
| tool_wear_min | 0 | 0.0 | 0 | 0.0 | KEEP |

## 03. Exploratory Data Analysis (EDA)
### Multicollinearity (VIF)
| feature | VIF |
| --- | --- |
| air_temp_k | 4.3 |
| process_temp_k | 4.3 |
| rotational_speed_rpm | 4.27 |
| torque_nm | 4.27 |
| tool_wear_min | 1.0 |

### Evidence-Based Insights
- Class imbalance: 3.39% failures (339 rows); track Recall, F1, PR-AUC, ROC-AUC.
- Failures exhibit higher torque (50.2 vs 39.6 Nm) and tool wear (143.8 vs 106.7 min).
- Strong correlation in temperature pair (r=0.88) and speed/torque (r=-0.88); justifies temp_diff_k, power_w, and overstrain_proxy.
- Type L shows higher failure rate (3.92%) than Type H (2.09%); smallest tier Type H still has 1003 records.
- Extreme torque and speed outliers exhibit elevated failure rates and were retained as failure signal.

## 04. Feature Engineering Comparison (5-Fold Stratified CV)
| model | features | f1 | recall | pr_auc | roc_auc |
| --- | --- | --- | --- | --- | --- |
| LogisticRegression | Raw(6) | 0.2346 | 0.8044 | 0.4409 | 0.8965 |
| LogisticRegression | Engineered(9) | 0.2713 | 0.8415 | 0.4586 | 0.9233 |
| RandomForest | Raw(6) | 0.5296 | 0.3766 | 0.7401 | 0.9619 |
| RandomForest | Engineered(9) | 0.8477 | 0.749 | 0.8836 | 0.9694 |
| XGBoost | Raw(6) | 0.7278 | 0.7306 | 0.7795 | 0.9687 |
| XGBoost | Engineered(9) | 0.8259 | 0.8153 | 0.8728 | 0.9733 |

## 05. Model Comparison (Default Baselines vs Tuned)
| model | stage | acc | prec | rec | f1 | roc_auc | pr_auc | sec | complexity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | Baseline | 0.8466 | 0.1618 | 0.8415 | 0.2713 | 0.9233 | 0.4586 | 0.71 | Linear (11 weights) |
| LogisticRegression | Tuned | 0.9616 | 0.4459 | 0.5092 | 0.4738 | 0.9099 | 0.4951 | 8.2 | Linear C=0.1 |
| RandomForest | Baseline | 0.991 | 0.9797 | 0.749 | 0.8477 | 0.9694 | 0.8836 | 10.26 | 100 trees (default) |
| RandomForest | Tuned | 0.992 | 0.9229 | 0.8339 | 0.8756 | 0.9818 | 0.8995 | 406.38 | 250 trees, depth=6 |
| XGBoost | Baseline | 0.9884 | 0.8375 | 0.8153 | 0.8259 | 0.9733 | 0.8728 | 1.88 | 100 boosted trees (default) |
| XGBoost | Tuned | 0.991 | 0.9104 | 0.8154 | 0.86 | 0.9789 | 0.8768 | 66.51 | 250 boosted trees, depth=8, lr=0.05 |

- **Selected Champion:** `RandomForest` | Best Params: `{'clf__n_estimators': 250, 'clf__min_samples_split': 2, 'clf__min_samples_leaf': 2, 'clf__max_depth': 6, 'clf__class_weight': {0: 1, 1: 8}}`

## 06. Untouched Test Evaluation, Calibration & Error Analysis
- **accuracy:** `0.9925`
- **precision:** `0.9206`
- **recall:** `0.8529`
- **f1:** `0.8855`
- **roc_auc:** `0.9735`
- **pr_auc:** `0.8878`
- **brier_raw:** `0.01221`
- **brier_final:** `0.00722`
- **ece:** `0.00373`
- **threshold:** `0.35`
- **calibrated:** `True`
- **False Negatives (Missed Failures):** 10 | **False Positives (False Alarms):** 5
- **Missed Failures Breakdown:** `{'TWF': 8, 'HDF': 0, 'PWF': 0, 'OSF': 0, 'RNF': 0}`

## 07. Global Explainable AI (SHAP Ranking & Domain Check)
| feature | mean_abs_shap |
| --- | --- |
| rotational_speed_rpm | 0.059 |
| tool_wear_min | 0.0394 |
| temp_diff_k | 0.0362 |
| overstrain_proxy | 0.0357 |
| power_w | 0.0348 |
| torque_nm | 0.0341 |
| air_temp_k | 0.0188 |
| process_temp_k | 0.0062 |
| type_L | 0.0037 |
| type_M | 0.0019 |
| type_H | 0.0003 |

- **Domain Check & Limitations:** Top SHAP drivers align with physical failure laws (heat dissipation delta-T, mechanical power, overstrain torque x wear). Purely random failures (RNF) cannot be predicted from sensors alone, and synthetic thresholds require site recalibration before factory deployment.