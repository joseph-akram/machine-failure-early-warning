import json
from pathlib import Path
import joblib, matplotlib.pyplot as plt, numpy as np, pandas as pd, shap, streamlit as st
from src.features import LABELS, VALID_TYPES, validate_df

ROOT = Path(__file__).resolve().parent
MOD_DIR, FIG_DIR, REP_DIR = ROOT / "models", ROOT / "outputs" / "figures", ROOT / "outputs" / "reports"
st.set_page_config(page_title="Machine Failure Early Warning", page_icon="⚙️", layout="wide")

@st.cache_resource
def load_all():
    bp, mp = MOD_DIR / "model_bundle.joblib", MOD_DIR / "model_metadata.json"
    if not bp.exists() or not mp.exists():
        return None, None, None, None
    b, m = joblib.load(bp), json.loads(mp.read_text(encoding="utf-8"))
    clf = b["base"].named_steps["clf"]
    if b["champion"] in ("XGBoost", "RandomForest"):
        try:
            return b, m, shap.TreeExplainer(clf), "tree"
        except Exception:
            return b, m, shap.Explainer(clf.predict_proba, b["bg"]), "generic"
    return b, m, shap.LinearExplainer(clf, b["bg"]), "linear"

def fmt_name(n):
    return f"Type = {n.split('_')[1]}" if n.startswith("type_") else LABELS.get(n, n)

def local_shap(b, exp, kind, df):
    pipe = b["base"]
    eng = pipe.named_steps["eng"].transform(df)
    xp = pipe.named_steps["prep"].transform(eng)
    if kind == "generic":
        vals = exp(xp).values
        sv = np.asarray(vals[:, :, 1] if vals.ndim == 3 else vals)[0]
    else:
        vals = exp.shap_values(xp)
        sv = np.asarray(vals[1] if isinstance(vals, list) else (vals[:, :, 1] if getattr(vals, "ndim", 2) == 3 else vals))[0]
    return pd.DataFrame({"feature": b["fnames"], "shap": sv}).sort_values("shap", key=np.abs, ascending=False), eng.iloc[0]

def shap_chart(sdf):
    top = sdf.head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.barh([fmt_name(f) for f in top["feature"]], top["shap"], color=["#DC2626" if v > 0 else "#2563EB" for v in top["shap"]])
    ax.axvline(0, color="#334155", lw=1)
    ax.set_xlabel("SHAP Contribution (Red=Higher Risk, Blue=Lower Risk)")
    ax.grid(axis="x", ls="--", alpha=0.4)
    plt.tight_layout()
    return fig

bundle, meta, explainer, exp_kind = load_all()
if bundle is None:
    st.error("Model files missing. Run `python train_pipeline.py` first.")
    st.stop()
met, th = meta["metrics"], bundle["threshold"]

with st.sidebar:
    st.title("⚙️ Early Warning")
    st.write(f"**Model:** `{bundle['champion']}` | **Threshold:** `{th:.2f}`")
    st.write(f"**Output:** `{'Calibrated Probability' if bundle['calibrated'] else 'Risk Score'}`")
    st.divider()
    c1, c2 = st.columns(2)
    c1.metric("Recall", f"{met['recall']:.1%}")
    c2.metric("Precision", f"{met['precision']:.1%}")
    c1.metric("F1", f"{met['f1']:.3f}")
    c2.metric("PR-AUC", f"{met['pr_auc']:.3f}")
    st.divider()
    st.warning("Synthetic UCI AI4I 2020 dataset. Operator decision-support prototype only — not an autonomous safety shutdown controller.")

st.title("⚙️ Machine Failure Early Warning — Operator Risk & Alert Panel")
t_live, t_batch, t_info = st.tabs(["Live Panel", "Batch CSV Queue", "Reliability & Global XAI"])

with t_live:
    presets = {
        "Normal": dict(type="M", air=298.5, proc=308.8, rpm=1520.0, torque=40.0, wear=65.0),
        "Heat Risk": dict(type="L", air=303.2, proc=310.8, rpm=1310.0, torque=52.0, wear=110.0),
        "Overstrain": dict(type="L", air=300.0, proc=310.2, rpm=1340.0, torque=62.5, wear=225.0),
        "Power Risk": dict(type="H", air=299.0, proc=309.5, rpm=2650.0, torque=42.0, wear=90.0),
    }
    st.session_state.setdefault("preset_name", "Normal")
    for col, pname in zip(st.columns(4), presets):
        if col.button(pname, use_container_width=True):
            st.session_state.preset_name = pname
    pn = st.session_state.preset_name
    pv = presets[pn]

    with st.form("form_live"):
        c1, c2, c3 = st.columns(3)
        pt = c1.selectbox("Product Type", list(VALID_TYPES), index=list(VALID_TYPES).index(pv["type"]), key=f"t_{pn}")
        air = c1.number_input("Air Temp [K]", 200.0, 400.0, pv["air"], 0.1, key=f"a_{pn}")
        proc = c2.number_input("Process Temp [K]", 200.0, 420.0, pv["proc"], 0.1, key=f"p_{pn}")
        rpm = c2.number_input("Speed [rpm]", 0.0, 12000.0, pv["rpm"], 10.0, key=f"r_{pn}")
        trq = c3.number_input("Torque [Nm]", 0.0, 250.0, pv["torque"], 0.5, key=f"q_{pn}")
        wear = c3.number_input("Tool Wear [min]", 0.0, 600.0, pv["wear"], 1.0, key=f"w_{pn}")
        go = st.form_submit_button("Assess Failure Risk", type="primary", use_container_width=True)

    if go:
        ok, errs, warns, clean = validate_df(pd.DataFrame([{"type": pt, "air_temp_k": air, "process_temp_k": proc, "rotational_speed_rpm": rpm, "torque_nm": trq, "tool_wear_min": wear}]))
        if not ok:
            for e in errs:
                st.error(e)
        else:
            for w in warns:
                st.warning(w)
            prob = float(bundle["serving"].predict_proba(clean)[0, 1])
            sdf, er = local_shap(bundle, explainer, exp_kind, clean)
            hi = prob >= max(th, 0.5)
            md = prob >= th * 0.5
            (st.error if hi else (st.warning if md else st.success))(f"### {'HIGH' if hi else ('MODERATE' if md else 'LOW')} RISK — {prob:.1%}")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Calibrated Prob" if bundle["calibrated"] else "Risk Score", f"{prob:.1%}")
            m2.metric("Temp Diff", f"{er['temp_diff_k']:.2f} K")
            m3.metric("Power", f"{er['power_w']:,.0f} W")
            m4.metric("Overstrain", f"{er['overstrain_proxy']:,.0f}")
            st.progress(min(max(prob, 0.0), 1.0))
            lc, rc = st.columns([1.4, 1])
            fig = shap_chart(sdf)
            lc.pyplot(fig)
            plt.close(fig)
            with rc:
                st.markdown("**Factors Increasing Risk**")
                for _, r in sdf[sdf["shap"] > 0].head(3).iterrows():
                    st.write(f"- {fmt_name(r['feature'])} (`+{r['shap']:.3f}`)")
                st.markdown("**Factors Lowering Risk**")
                for _, r in sdf[sdf["shap"] < 0].head(2).iterrows():
                    st.write(f"- {fmt_name(r['feature'])} (`{r['shap']:.3f}`)")

with t_batch:
    tpl = pd.DataFrame([
        {"type": "M", "air_temp_k": 298.5, "process_temp_k": 308.8, "rotational_speed_rpm": 1520, "torque_nm": 40.0, "tool_wear_min": 65},
        {"type": "L", "air_temp_k": 303.2, "process_temp_k": 310.8, "rotational_speed_rpm": 1310, "torque_nm": 52.0, "tool_wear_min": 110},
        {"type": "L", "air_temp_k": 300.0, "process_temp_k": 310.2, "rotational_speed_rpm": 1340, "torque_nm": 62.5, "tool_wear_min": 225},
    ])
    st.download_button("Download CSV Template", tpl.to_csv(index=False).encode(), "template.csv", "text/csv")
    up = st.file_uploader("Upload Telemetry CSV", type=["csv"])
    if up:
        try:
            bdf = pd.read_csv(up)
        except Exception as e:
            st.error(f"Invalid CSV: {e}")
            st.stop()
        ok, errs, warns, clean = validate_df(bdf)
        if not ok:
            for e in errs:
                st.error(e)
        else:
            for w in warns:
                st.warning(w)
            probs = bundle["serving"].predict_proba(clean)[:, 1]
            out = clean.assign(failure_prob=np.round(probs, 4), alert=np.where(probs >= th, "HIGH RISK", "NORMAL")).sort_values("failure_prob", ascending=False)
            st.dataframe(out, use_container_width=True)
            st.download_button("Download Scored CSV", out.to_csv(index=False).encode(), "scored_alerts.csv", "text/csv")

with t_info:
    if (REP_DIR / "model_comparison.csv").exists():
        st.subheader("Model Comparison (5-Fold Stratified CV)")
        st.dataframe(pd.read_csv(REP_DIR / "model_comparison.csv"), use_container_width=True)
    if (REP_DIR / "feature_engineering_comparison.csv").exists():
        st.subheader("Feature Engineering Validation Impact")
        st.dataframe(pd.read_csv(REP_DIR / "feature_engineering_comparison.csv"), use_container_width=True)
    if (FIG_DIR / "06_evaluation_and_calibration.png").exists():
        st.subheader("Evaluation & Calibration (Untouched Test Set)")
        st.image(str(FIG_DIR / "06_evaluation_and_calibration.png"), use_container_width=True)
    c1, c2 = st.columns(2)
    for col, fn in [(c1, "07_shap_global_beeswarm.png"), (c2, "07_shap_global_bar.png")]:
        if (FIG_DIR / fn).exists():
            col.image(str(FIG_DIR / fn), use_container_width=True)
    st.subheader("Evidence-Based EDA Insights")
    for s in meta.get("eda_insights", []):
        st.write(f"- {s}")
