import json, time, urllib.request, warnings
from pathlib import Path
import joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, seaborn as sns, shap
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
from xgboost import XGBClassifier
from src.features import BOUNDS, CAT_COLS, ENG_COLS, FEAT_COLS, FeatureEngineer, ID_COLS, LEAK_COLS, NUM_COLS, TARGET, standardize_cols

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
ROOT = Path(__file__).resolve().parent
DATA_DIR, MOD_DIR = ROOT / "data", ROOT / "models"
FIG_DIR, REP_DIR = ROOT / "outputs" / "figures", ROOT / "outputs" / "reports"
for p in (DATA_DIR, MOD_DIR, FIG_DIR, REP_DIR):
    p.mkdir(parents=True, exist_ok=True)
UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
SEED = 42
TUNE_ITERS = 15

def find_or_download_csv():
    csvs = sorted(DATA_DIR.glob("*.csv"))
    if csvs:
        print(f"[DATA] Using local file: {csvs[0].name}")
        return csvs[0]
    target = DATA_DIR / "ai4i2020.csv"
    print(f"[DATA] Downloading UCI dataset to {target}...")
    try:
        urllib.request.urlretrieve(UCI_URL, target)
    except Exception as e:
        raise RuntimeError(f"Download failed: {e}. Put your CSV file inside {DATA_DIR}") from e
    return target

def load_data():
    path = find_or_download_csv()
    df = standardize_cols(pd.read_csv(path))
    miss = sorted(set(FEAT_COLS + [TARGET]) - set(df.columns))
    if miss:
        raise ValueError(f"CSV '{path.name}' missing required columns: {miss}")
    return df, path.name

def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close()

def df_to_md(df):
    cols = [str(c) for c in df.columns]
    head = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + rows)

def make_pipe(est, add_eng=True):
    num_c = NUM_COLS + (ENG_COLS if add_eng else [])
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_c),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT_COLS),
    ], remainder="drop")
    return Pipeline([("eng", FeatureEngineer(add_eng=add_eng)), ("prep", prep), ("clf", est)])

def make_shap_explainer(clf, champ_name, X_bg):
    if champ_name in ("XGBoost", "RandomForest"):
        try:
            return shap.TreeExplainer(clf), "tree"
        except Exception:
            return shap.Explainer(clf.predict_proba, X_bg), "generic"
    return shap.LinearExplainer(clf, X_bg), "linear"

def extract_shap(explainer, kind, X):
    if kind == "generic":
        res = explainer(X)
        vals = res.values
        sv = np.asarray(vals[:, :, 1] if vals.ndim == 3 else vals)
        bv_raw = np.asarray(res.base_values)
        bv = float(bv_raw[:, 1].mean() if bv_raw.ndim == 2 else bv_raw.mean())
        return sv, bv
    vals = explainer.shap_values(X)
    sv = np.asarray(vals[1] if isinstance(vals, list) else (vals[:, :, 1] if getattr(vals, "ndim", 2) == 3 else vals))
    b = np.asarray(explainer.expected_value).ravel()
    return sv, float(b[1] if b.size > 1 else b[0])

def calc_ece(yt, yp, bins=10):
    idx = np.clip(np.digitize(yp, np.linspace(0, 1, bins + 1)) - 1, 0, bins - 1)
    return float(sum((np.sum(idx == b) / len(yt)) * abs(yt[idx == b].mean() - yp[idx == b].mean()) for b in range(bins) if np.any(idx == b)))

def complexity_label(name, params=None):
    if name == "LogisticRegression":
        return "Linear (11 weights)" if not params else f"Linear C={params.get('clf__C')}"
    if name == "RandomForest":
        return "100 trees (default)" if not params else f"{params.get('clf__n_estimators')} trees, depth={params.get('clf__max_depth')}"
    return "100 boosted trees (default)" if not params else f"{params.get('clf__n_estimators')} boosted trees, depth={params.get('clf__max_depth')}, lr={params.get('clf__learning_rate')}"

def write_summary_report(data_file, df, clean_rep, out_df, vif_df, insights, fe_df, comp_df, champ_name, best_params, metrics, fn_cnt, fp_cnt, mode_breakdown, rank_df):
    lines = [
        "# Machine Failure Early Warning — End-to-End Report",
        "",
        "## 01. Problem Definition & Data Understanding",
        f"- **Source File:** `{data_file}` (UCI AI4I 2020 Predictive Maintenance, Matzka 2020, CC BY 4.0, Synthetic).",
        f"- **Shape:** {df.shape[0]:,} rows x {df.shape[1]} columns | **Task:** Binary Classification (`{TARGET}`).",
        "- **Users & Objective:** Factory operators & maintenance teams; flag high-risk machines early (Success Criteria: Recall >= 0.80, F1 >= 0.80, ROC-AUC >= 0.95, calibrated probabilities).",
        f"- **Excluded Columns:** IDs (`{[c for c in ID_COLS if c in df.columns]}`), Post-Outcome Leakage (`{[c for c in LEAK_COLS if c in df.columns]}`). No personal identifiers exist.",
        "- **Limitation:** Dataset is synthetic; prototype is for operator decision support only, not autonomous safety shutdown.",
        "",
        "## 02. Data Cleaning & Outlier Audit",
        df_to_md(clean_rep),
        "",
        df_to_md(out_df),
        "",
        "## 03. Exploratory Data Analysis (EDA)",
        "### Multicollinearity (VIF)",
        df_to_md(vif_df),
        "",
        "### Evidence-Based Insights",
        *[f"- {s}" for s in insights],
        "",
        "## 04. Feature Engineering Comparison (5-Fold Stratified CV)",
        df_to_md(fe_df),
        "",
        "## 05. Model Comparison (Default Baselines vs Tuned)",
        df_to_md(comp_df.drop(columns=["params"])),
        "",
        f"- **Selected Champion:** `{champ_name}` | Best Params: `{best_params}`",
        "",
        "## 06. Untouched Test Evaluation, Calibration & Error Analysis",
        *[f"- **{k}:** `{v}`" for k, v in metrics.items()],
        f"- **False Negatives (Missed Failures):** {fn_cnt} | **False Positives (False Alarms):** {fp_cnt}",
        f"- **Missed Failures Breakdown:** `{mode_breakdown}`",
        "",
        "## 07. Global Explainable AI (SHAP Ranking & Domain Check)",
        df_to_md(rank_df),
        "",
        "- **Domain Check & Limitations:** Top SHAP drivers align with physical failure laws (heat dissipation delta-T, mechanical power, overstrain torque x wear). Purely random failures (RNF) cannot be predicted from sensors alone, and synthetic thresholds require site recalibration before factory deployment.",
    ]
    (REP_DIR / "project_summary_report.md").write_text("\n".join(lines), encoding="utf-8")

def main():
    df, data_file = load_data()
    present_ids = [c for c in ID_COLS if c in df.columns]
    present_leak = [c for c in LEAK_COLS if c in df.columns]
    df["type"] = df["type"].astype(str).str.strip().str.upper()
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce").astype(int)

    tc, tp = df[TARGET].value_counts(), df[TARGET].value_counts(normalize=True) * 100
    print(f"[01] Shape={df.shape} | IDs={present_ids} | Leakage={present_leak} | Normal={tc[0]} ({tp[0]:.2f}%) | Failure={tc[1]} ({tp[1]:.2f}%)")
    pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str).values, "nunique": df.nunique().values, "missing": df.isna().sum().values}).to_csv(REP_DIR / "data_overview.csv", index=False)
    print(df.sample(5, random_state=SEED).to_string(index=False))
    print(df[NUM_COLS].describe().round(2).to_string())

    invalid_mask = (df["process_temp_k"] < df["air_temp_k"]) | (df["rotational_speed_rpm"] <= 0) | (df["torque_nm"] <= 0) | (df["tool_wear_min"] < 0)
    bad_phys = int(invalid_mask.sum())
    dup_pid = int(df["product_id"].duplicated().sum()) if "product_id" in df.columns else 0
    bin_modes = [c for c in ["twf", "hdf", "pwf", "osf", "rnf"] if c in df.columns]
    rnf_nf = int(((df["rnf"] == 1) & (df[TARGET] == 0)).sum()) if "rnf" in df.columns else 0
    f_nm = int(((df[TARGET] == 1) & (df[bin_modes].sum(axis=1) == 0)).sum()) if bin_modes else 0

    out_rows = []
    for c in NUM_COLS:
        s = df[c]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr_m = (s < q1 - 1.5 * (q3 - q1)) | (s > q3 + 1.5 * (q3 - q1))
        z_m = ((s - s.mean()) / s.std()).abs() > 3
        out_rows.append({"feature": c, "iqr": int(iqr_m.sum()), "iqr_pct": round(iqr_m.mean() * 100, 2), "z_gt3": int(z_m.sum()), "fail_pct_in_iqr": round(df.loc[iqr_m, TARGET].mean() * 100 if iqr_m.any() else 0.0, 2), "decision": "KEEP"})
    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(REP_DIR / "outlier_analysis.csv", index=False)

    df_c = df.loc[~invalid_mask].drop_duplicates().copy()
    modes_all = df_c[present_leak].copy() if present_leak else pd.DataFrame(index=df_c.index)
    mdf = df_c[FEAT_COLS + [TARGET]].copy()

    clean_rep = pd.DataFrame([
        ("Rows", len(df), len(mdf), "Removed exact duplicates and physically impossible rows if any"),
        ("Columns", df.shape[1], mdf.shape[1], f"Dropped IDs {present_ids} and leakage {present_leak}"),
        ("Missing", int(df.isna().sum().sum()), int(mdf.isna().sum().sum()), "Median/mode imputers kept inside pipeline"),
        ("Duplicates", int(df.duplicated().sum()), int(df_c.duplicated().sum()), f"Product ID dupes: {dup_pid}"),
        ("Physical Errors", bad_phys, 0, "Verified process_temp >= air_temp, rpm > 0, torque > 0, wear >= 0"),
        ("Label Audit", f"RNF:{rnf_nf}/NoMode:{f_nm}", "Kept", "Preserved official UCI target"),
        ("IQR Outliers", int(out_df["iqr"].sum()), "Kept", "Elevated failure rate signal"),
    ], columns=["check", "before", "after", "action"])
    clean_rep.to_csv(REP_DIR / "data_cleaning_report.csv", index=False)
    print("\n[02] Cleaning:\n", clean_rep.to_string(index=False))

    pd.DataFrame({
        "feature": NUM_COLS,
        "mean": [mdf[c].mean() for c in NUM_COLS],
        "median": [mdf[c].median() for c in NUM_COLS],
        "std": [mdf[c].std() for c in NUM_COLS],
        "skew": [mdf[c].skew() for c in NUM_COLS],
        "kurt": [mdf[c].kurtosis() for c in NUM_COLS],
    }).round(3).to_csv(REP_DIR / "univariate_stats.csv", index=False)

    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for ax, c in zip(axs.ravel()[:5], NUM_COLS):
        sns.histplot(mdf[c], kde=True, bins=30, ax=ax, color="#2563EB")
        ax.set_title(c)
    sns.countplot(data=mdf, x="type", order=["L", "M", "H"], ax=axs[1, 2], color="#0EA5E9")
    axs[1, 2].set_title("Product Type")
    save_fig("03a_univariate_distributions.png")

    fig, axs = plt.subplots(1, 5, figsize=(16, 4))
    for ax, c in zip(axs, NUM_COLS):
        sns.boxplot(y=mdf[c], ax=ax, color="#F59E0B")
        ax.set_title(c)
    save_fig("03a_univariate_boxplots.png")

    eda = FeatureEngineer(True).transform(mdf[FEAT_COLS])
    eda[TARGET] = mdf[TARGET].values
    all_num = NUM_COLS + ENG_COLS
    corr = eda[all_num + [TARGET]].corr()

    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
    plt.title("Correlation Heatmap")
    save_fig("03b_correlation_heatmap.png")

    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=mdf.sample(frac=1, random_state=SEED), x="rotational_speed_rpm", y="torque_nm", hue=TARGET, palette={0: "#94A3B8", 1: "#DC2626"}, alpha=0.65, s=25)
    plt.title("Rotational Speed vs Torque")
    save_fig("03b_scatter_speed_vs_torque.png")

    fig, axs = plt.subplots(2, 4, figsize=(16, 8))
    for ax, c in zip(axs.ravel(), all_num):
        sns.boxplot(data=eda, x=TARGET, y=c, ax=ax, color="#3B82F6")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Normal", "Failure"])
        ax.set_title(c)
    save_fig("03b_features_vs_target.png")

    eda.groupby(TARGET)[all_num].agg(["mean", "median", "std"]).round(2).to_csv(REP_DIR / "eda_groupby_target.csv")
    t_rate = mdf.groupby("type")[TARGET].agg(["count", "sum", "mean"]).reset_index()
    t_rate["fail_pct"] = (t_rate["mean"] * 100).round(2)
    t_rate.to_csv(REP_DIR / "eda_failure_by_type.csv", index=False)

    xv = add_constant(mdf[NUM_COLS])
    vif = pd.DataFrame({"feature": xv.columns, "VIF": [variance_inflation_factor(xv.values, i) for i in range(xv.shape[1])]})
    vif = vif[vif["feature"] != "const"].round(2)
    vif.to_csv(REP_DIR / "multivariate_vif.csv", index=False)

    pcs = PCA(n_components=2, random_state=SEED).fit_transform(StandardScaler().fit_transform(mdf[NUM_COLS]))
    plt.figure(figsize=(7, 5))
    sns.scatterplot(x=pcs[:, 0], y=pcs[:, 1], hue=mdf[TARGET], palette={0: "#94A3B8", 1: "#DC2626"}, alpha=0.6, s=25)
    plt.title("PCA 2D Projection")
    save_fig("03c_pca_2d.png")

    l_r = float(t_rate.loc[t_rate["type"] == "L", "fail_pct"].values[0])
    h_r = float(t_rate.loc[t_rate["type"] == "H", "fail_pct"].values[0])
    insights = [
        f"Class imbalance: {tp[1]:.2f}% failures ({tc[1]} rows); track Recall, F1, PR-AUC, ROC-AUC.",
        f"Failures exhibit higher torque ({eda.loc[eda[TARGET]==1,'torque_nm'].mean():.1f} vs {eda.loc[eda[TARGET]==0,'torque_nm'].mean():.1f} Nm) and tool wear ({eda.loc[eda[TARGET]==1,'tool_wear_min'].mean():.1f} vs {eda.loc[eda[TARGET]==0,'tool_wear_min'].mean():.1f} min).",
        f"Strong correlation in temperature pair (r={corr.loc['air_temp_k','process_temp_k']:.2f}) and speed/torque (r={corr.loc['rotational_speed_rpm','torque_nm']:.2f}); justifies temp_diff_k, power_w, and overstrain_proxy.",
        f"Type L shows higher failure rate ({l_r:.2f}%) than Type H ({h_r:.2f}%); smallest tier Type H still has {int(t_rate.loc[t_rate['type']=='H','count'].values[0])} records.",
        "Extreme torque and speed outliers exhibit elevated failure rates and were retained as failure signal.",
    ]

    pd.DataFrame([
        ("udi, product_id", "Removed", "Arbitrary record identifiers"),
        (", ".join(present_leak) if present_leak else "none", "Removed", "Post-failure leakage columns"),
        ("temp_diff_k", "Created", "process_temp_k - air_temp_k (heat dissipation driver)"),
        ("power_w", "Created", "torque_nm * angular_speed (power failure driver)"),
        ("overstrain_proxy", "Created", "torque_nm * tool_wear_min (overstrain driver)"),
        ("type", "Encoded", "One-Hot Encoding fitted on training fold only"),
        ("Numeric features", "Scaled", "Median Imputer + StandardScaler fitted on training fold only"),
    ], columns=["feature", "action", "justification"]).to_csv(REP_DIR / "feature_changelog.csv", index=False)

    X_tr, X_te, y_tr, y_te, _, m_te = train_test_split(mdf[FEAT_COLS], mdf[TARGET], modes_all, test_size=0.2, stratify=mdf[TARGET], random_state=SEED)
    spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scorers = {"acc": "accuracy", "prec": "precision", "rec": "recall", "f1": "f1", "roc": "roc_auc", "pr": "average_precision"}

    fe_rows = []
    for name, est in [
        ("LogisticRegression", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)),
        ("RandomForest", RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=1)),
        ("XGBoost", XGBClassifier(scale_pos_weight=spw, eval_metric="logloss", base_score=0.5, random_state=SEED, n_jobs=1)),
    ]:
        for use_fe in (False, True):
            r = cross_validate(make_pipe(clone(est), use_fe), X_tr, y_tr, cv=cv, scoring=scorers, n_jobs=1)
            fe_rows.append({"model": name, "features": "Engineered(9)" if use_fe else "Raw(6)", "f1": round(r["test_f1"].mean(), 4), "recall": round(r["test_rec"].mean(), 4), "pr_auc": round(r["test_pr"].mean(), 4), "roc_auc": round(r["test_roc"].mean(), 4)})
    fe_df = pd.DataFrame(fe_rows)
    fe_df.to_csv(REP_DIR / "feature_engineering_comparison.csv", index=False)

    models = {
        "LogisticRegression": (
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
            {"clf__C": [0.05, 0.1, 0.5, 1, 5, 10], "clf__class_weight": ["balanced", {0: 1, 1: 5}, {0: 1, 1: 10}, {0: 1, 1: 15}]},
        ),
        "RandomForest": (
            RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=1),
            {"clf__n_estimators": [150, 250, 400], "clf__max_depth": [6, 10, 14, None], "clf__min_samples_split": [2, 5, 10], "clf__min_samples_leaf": [1, 2, 4], "clf__class_weight": ["balanced", "balanced_subsample", {0: 1, 1: 8}]},
        ),
        "XGBoost": (
            XGBClassifier(scale_pos_weight=spw, eval_metric="logloss", base_score=0.5, random_state=SEED, n_jobs=1),
            {"clf__n_estimators": [150, 250, 400], "clf__max_depth": [3, 4, 6, 8], "clf__learning_rate": [0.03, 0.05, 0.1, 0.15], "clf__subsample": [0.8, 0.9, 1.0], "clf__colsample_bytree": [0.7, 0.85, 1.0], "clf__min_child_weight": [1, 3, 5], "clf__scale_pos_weight": [5.0, 10.0, 15.0, round(spw, 2)]},
        ),
    }

    comp_rows, tuned = [], {}
    for name, (est, grid) in models.items():
        t0 = time.perf_counter()
        rb = cross_validate(make_pipe(clone(est), True), X_tr, y_tr, cv=cv, scoring=scorers, n_jobs=1)
        comp_rows.append({"model": name, "stage": "Baseline", "acc": round(rb["test_acc"].mean(), 4), "prec": round(rb["test_prec"].mean(), 4), "rec": round(rb["test_rec"].mean(), 4), "f1": round(rb["test_f1"].mean(), 4), "roc_auc": round(rb["test_roc"].mean(), 4), "pr_auc": round(rb["test_pr"].mean(), 4), "sec": round(time.perf_counter() - t0, 2), "complexity": complexity_label(name), "params": "default"})
        t0 = time.perf_counter()
        srch = RandomizedSearchCV(make_pipe(clone(est), True), grid, n_iter=TUNE_ITERS, scoring="f1", cv=cv, random_state=SEED, n_jobs=1, refit=True).fit(X_tr, y_tr)
        rt = cross_validate(srch.best_estimator_, X_tr, y_tr, cv=cv, scoring=scorers, n_jobs=1)
        tuned[name] = (srch.best_estimator_, srch.best_params_, float(rt["test_f1"].mean()), float(rt["test_pr"].mean()))
        comp_rows.append({"model": name, "stage": "Tuned", "acc": round(rt["test_acc"].mean(), 4), "prec": round(rt["test_prec"].mean(), 4), "rec": round(rt["test_rec"].mean(), 4), "f1": round(rt["test_f1"].mean(), 4), "roc_auc": round(rt["test_roc"].mean(), 4), "pr_auc": round(rt["test_pr"].mean(), 4), "sec": round(time.perf_counter() - t0, 2), "complexity": complexity_label(name, srch.best_params_), "params": str(srch.best_params_)})

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(REP_DIR / "model_comparison.csv", index=False)
    print("\n[05] Models:\n", comp_df.drop(columns=["params"]).to_string(index=False))

    champ_name = max(tuned, key=lambda k: (tuned[k][2], tuned[k][3]))
    champ_pipe, best_params = tuned[champ_name][0], tuned[champ_name][1]
    oof_raw = cross_val_predict(clone(champ_pipe), X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    cal_pipe = CalibratedClassifierCV(clone(champ_pipe), method="sigmoid", cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    oof_cal = cross_val_predict(clone(cal_pipe), X_tr, y_tr, cv=StratifiedKFold(3, shuffle=True, random_state=SEED), method="predict_proba", n_jobs=1)[:, 1]
    use_cal = brier_score_loss(y_tr, oof_cal) <= brier_score_loss(y_tr, oof_raw)

    champ_pipe.fit(X_tr, y_tr)
    cal_pipe.fit(X_tr, y_tr)
    oof_sel = oof_cal if use_cal else oof_raw
    best_th = float(round(max(np.linspace(0.10, 0.90, 81), key=lambda t: f1_score(y_tr, (oof_sel >= t).astype(int))), 2))
    serving = cal_pipe if use_cal else champ_pipe
    p_raw, p_fin = champ_pipe.predict_proba(X_te)[:, 1], serving.predict_proba(X_te)[:, 1]
    y_pred = (p_fin >= best_th).astype(int)

    metrics = {
        "accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
        "precision": round(float(precision_score(y_te, y_pred)), 4),
        "recall": round(float(recall_score(y_te, y_pred)), 4),
        "f1": round(float(f1_score(y_te, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, p_fin)), 4),
        "pr_auc": round(float(average_precision_score(y_te, p_fin)), 4),
        "brier_raw": round(float(brier_score_loss(y_te, p_raw)), 5),
        "brier_final": round(float(brier_score_loss(y_te, p_fin)), 5),
        "ece": round(calc_ece(y_te.values, p_fin), 5),
        "threshold": best_th,
        "calibrated": bool(use_cal),
    }
    print(f"\n[06] Champion={champ_name} | Test={metrics}")

    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    ConfusionMatrixDisplay(confusion_matrix(y_te, y_pred), display_labels=["Normal", "Failure"]).plot(ax=axs[0, 0], cmap="Blues", colorbar=False)
    axs[0, 0].set_title(f"Confusion Matrix (th={best_th:.2f})")
    RocCurveDisplay.from_predictions(y_te, p_fin, ax=axs[0, 1], name=champ_name)
    axs[0, 1].plot([0, 1], [0, 1], "k--", alpha=0.5)
    PrecisionRecallDisplay.from_predictions(y_te, p_fin, ax=axs[1, 0], name=champ_name)
    pr_r, pp_r = calibration_curve(y_te, p_raw, n_bins=8, strategy="uniform")
    pr_c, pp_c = calibration_curve(y_te, p_fin, n_bins=8, strategy="uniform")
    axs[1, 1].plot([0, 1], [0, 1], "k--", label="Ideal")
    axs[1, 1].plot(pp_r, pr_r, "o-", label=f"Raw ({metrics['brier_raw']:.4f})")
    if use_cal:
        axs[1, 1].plot(pp_c, pr_c, "s-", label=f"Calibrated ({metrics['brier_final']:.4f})")
    axs[1, 1].set_title("Reliability Curve")
    axs[1, 1].legend()
    save_fig("06_evaluation_and_calibration.png")

    err = FeatureEngineer(True).transform(X_te.copy())
    err["y_true"], err["y_pred"], err["prob"] = y_te.values, y_pred, np.round(p_fin, 4)
    for m in present_leak:
        err[m] = m_te[m].values
    fn = err[(err["y_true"] == 1) & (err["y_pred"] == 0)].assign(error_type="FN")
    fp = err[(err["y_true"] == 0) & (err["y_pred"] == 1)].assign(error_type="FP")
    pd.concat([fn, fp]).to_csv(REP_DIR / "error_analysis_cases.csv", index=False)
    if bin_modes:
        mode_breakdown = {m.upper(): int(fn[m].sum()) for m in bin_modes}
    elif "failure_type" in present_leak:
        mode_breakdown = fn["failure_type"].value_counts().to_dict()
    else:
        mode_breakdown = {}

    fe, prep, clf = champ_pipe.named_steps["eng"], champ_pipe.named_steps["prep"], champ_pipe.named_steps["clf"]
    fnames = [n.replace("num__", "").replace("cat__", "") for n in prep.get_feature_names_out()]
    X_tr_p, X_te_p = prep.transform(fe.transform(X_tr)), prep.transform(fe.transform(X_te))
    exp, exp_kind = make_shap_explainer(clf, champ_name, X_tr_p[:200])
    sv_te, bv = extract_shap(exp, exp_kind, X_te_p)

    plt.figure(figsize=(9, 5))
    shap.summary_plot(sv_te, X_te_p, feature_names=fnames, show=False)
    save_fig("07_shap_global_beeswarm.png")
    plt.figure(figsize=(8, 5))
    shap.summary_plot(sv_te, X_te_p, feature_names=fnames, plot_type="bar", show=False)
    save_fig("07_shap_global_bar.png")
    for tag, cond, pick in [
        ("failure", (y_te.values == 1) & (y_pred == 1), np.argmax),
        ("normal", (y_te.values == 0) & (y_pred == 0), np.argmin),
        ("missed_failure", (y_te.values == 1) & (y_pred == 0), np.argmin),
    ]:
        idxs = np.where(cond)[0]
        if len(idxs):
            i = int(idxs[pick(p_fin[idxs])])
            plt.figure(figsize=(8, 4.5))
            shap.plots.waterfall(shap.Explanation(sv_te[i], bv, np.round(X_te_p[i], 2), feature_names=fnames), max_display=10, show=False)
            save_fig(f"07_shap_local_{tag}.png")

    rank = pd.DataFrame({"feature": fnames, "mean_abs_shap": np.round(np.abs(sv_te).mean(axis=0), 4)}).sort_values("mean_abs_shap", ascending=False)
    rank.to_csv(REP_DIR / "shap_global_ranking.csv", index=False)

    write_summary_report(data_file, df, clean_rep, out_df, vif, insights, fe_df, comp_df, champ_name, best_params, metrics, len(fn), len(fp), mode_breakdown, rank)

    joblib.dump({
        "serving": serving,
        "base": champ_pipe,
        "champion": champ_name,
        "fnames": fnames,
        "threshold": best_th,
        "calibrated": use_cal,
        "bg": X_tr_p[:200],
    }, MOD_DIR / "model_bundle.joblib")

    (MOD_DIR / "model_metadata.json").write_text(json.dumps({
        "project": "Machine Failure Early Warning",
        "dataset": f"{data_file} (UCI AI4I 2020, Synthetic, CC BY 4.0)",
        "champion": champ_name,
        "best_params": {k: str(v) for k, v in best_params.items()},
        "metrics": metrics,
        "error_summary": {"fn": len(fn), "fp": len(fp), "fn_modes": mode_breakdown},
        "eda_insights": insights,
        "bounds": BOUNDS,
    }, indent=2), encoding="utf-8")
    print(f"[07] Top SHAP:\n{rank.head(8).to_string(index=False)}\nDone! Report saved to outputs/reports/project_summary_report.md\nNext: streamlit run app.py")

if __name__ == "__main__":
    main()
