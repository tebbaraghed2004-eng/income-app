"""
Income estimator for ACS PUMS 2022 California -- Streamlit interface (bonus of the project).

Run:   streamlit run app.py
Files: artifacts/final_model.pkl and artifacts/feature_schema.json (produced by Step 28 of the notebook)
       artifacts/*.csv and figures/*.png are shown in the "Results" tab when they exist.

Security note: final_model.pkl is a pickle file. Only open bundles that you produced yourself.
"""
import json
import os

import cloudpickle
import numpy as np
import pandas as pd
import streamlit as st

ART = os.environ.get("ART_DIR", "artifacts")
FIG = os.environ.get("FIG_DIR", "figures")

# variables asked in the form (they must exist in the schema; anything missing is skipped)
WORK_FIELDS = ["ESR", "COW", "OCCP", "INDP"]
PROFILE_FIELDS = ["SCHL", "MAR", "NATIVITY"]
SENSITIVE_FIELDS = ["SEX", "HISP", "RAC1P"]
FIELD_TITLES = {
    "ESR": "Employment status", "COW": "Class of worker", "OCCP": "Occupation code", "INDP": "Industry code",
    "SCHL": "Educational attainment", "MAR": "Marital status", "NATIVITY": "Nativity", "SEX": "Sex", "HISP": "Hispanic origin", "RAC1P": "Race (recoded)",
}


@st.cache_resource
def load_bundle(path=None):
    path = path or os.path.join(ART, "final_model.pkl")
    with open(path, "rb") as fh:
        return cloudpickle.load(fh)


def option_label(item):
    return f"{item['code']} - {item['label']}" if item.get("label") else str(item["code"])


def build_row(bundle, inputs):
    """One-row DataFrame with every column the preprocessor expects; unknown values stay missing (NaN)."""
    schema = bundle["schema"]["columns"]
    row = {c: np.nan for c in bundle["columns"]}
    row.update({k: v for k, v in inputs.items() if k in row})
    df = pd.DataFrame([row], columns=bundle["columns"])
    for c in df.columns:
        info = schema.get(c)
        if info and info["type"] == "nominal":
            df[c] = df[c].astype(object)
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df


def predict(bundle, df):
    A = bundle["prep"].transform(df)
    point = float(bundle["model"].predict(A)[0])
    lo, hi = float(bundle["q10"].predict(A)[0]), float(bundle["q90"].predict(A)[0])
    lo, hi = min(lo, hi), max(lo, hi)
    return max(point, 0.0), max(lo, 0.0), max(hi, 0.0)


def select_field(label, info, key):
    """Selectbox for a nominal field, with an explicit 'not specified' choice."""
    options = [None] + list(info["values"])
    choice = st.selectbox(label, options, format_func=lambda o: "not specified" if o is None else option_label(o), key=key)
    return np.nan if choice is None else choice["code"]


def show_table(path, title):
    if os.path.exists(path):
        st.subheader(title)
        st.dataframe(pd.read_csv(path), use_container_width=True)


def main():
    st.set_page_config(page_title="Income estimator - ACS PUMS 2022 California", layout="wide")
    st.title("Income estimator - ACS PUMS 2022 California")
    st.caption("Master's Data Science mini-project: AI-assisted preprocessing and comparative machine-learning modelling.")

    try:
        bundle = load_bundle()
    except FileNotFoundError:
        st.error(f"Model file not found in '{ART}/'. Run the notebook up to Step 28, then start this app from the folder that contains 'artifacts/'.")
        st.stop()
    schema = bundle["schema"]["columns"]
    tm = bundle["test_metrics"]

    tab_pred, tab_res, tab_about = st.tabs(["Estimate", "Results of the project", "About and limits"])

    with tab_pred:
        st.write("Describe a profile. Fields left as *not specified* are treated as unknown by the model. The output is the **expected income of people with this profile**, not the income of a particular person.")
        c1, c2, c3 = st.columns(3)
        inputs = {}
        with c1:
            st.markdown("**Person**")
            lo_a, hi_a = (int(schema["AGEP"]["min"]), int(schema["AGEP"]["max"])) if "AGEP" in schema else (15, 95)
            inputs["AGEP"] = st.slider("Age", max(lo_a, 15), hi_a, 40)
            for f in PROFILE_FIELDS:
                if f in schema and schema[f]["type"] == "ordinal":
                    opts = schema[f]["values"]
                    pick = st.selectbox(FIELD_TITLES[f], [None] + opts, format_func=lambda o: "not specified" if o is None else option_label(o), key=f)
                    inputs[f] = np.nan if pick is None else float(pick["code"])
                elif f in schema:
                    inputs[f] = select_field(FIELD_TITLES[f], schema[f], f)
        with c2:
            st.markdown("**Work**")
            works = st.checkbox("Worked in the last week / has a job", value=True)
            if works:
                inputs["WKHP"] = st.slider("Usual hours worked per week", 1, 99, 40)
                inputs["WKWN"] = st.slider("Weeks worked in the past 12 months", 1, 52, 50)
            for f in WORK_FIELDS:
                if f in schema:
                    inputs[f] = select_field(FIELD_TITLES[f], schema[f], f)
            st.caption("OCCP and INDP list the 60 most frequent codes of the training data; labels come from the Census data dictionary when available.")
        with c3:
            with st.expander("Demographic attributes (optional, sensitive)"):
                st.caption("The model was trained with these attributes. Using them to estimate individuals can be unfair; leave them unspecified unless you analyse group differences.")
                for f in SENSITIVE_FIELDS:
                    if f in schema:
                        inputs[f] = select_field(FIELD_TITLES[f], schema[f], f)

        if st.button("Estimate income", type="primary"):
            df = build_row(bundle, inputs)
            point, lo, hi = predict(bundle, df)
            m1, m2, m3 = st.columns(3)
            m1.metric("Expected income (USD / year)", f"{point:,.0f}")
            m2.metric("80 % interval, low", f"{lo:,.0f}")
            m3.metric("80 % interval, high", f"{hi:,.0f}")
            st.info(f"On the independent test set the typical absolute error of this model was {tm['MAE']:,.0f} USD (R2 = {tm['R2']:.2f}); "
                    f"the 80 % interval contained the true income for {bundle['interval_coverage'] * 100:.0f}% of test people. Incomes are inflation-adjusted to 2022 dollars.")
            with st.expander("Row sent to the model"):
                st.dataframe(df.T.dropna(), use_container_width=True)

    with tab_res:
        st.write(f"Final system: **{bundle['chosen_pipeline']}** preprocessing + HistGradientBoosting. "
                 f"Test MAE {tm['MAE']:,.0f} USD, RMSE {tm['RMSE']:,.0f} USD, R2 {tm['R2']:.3f}.")
        show_table(os.path.join(ART, "stage5_test_summary.csv"), "Test results by algorithm and preprocessing pipeline (mean +/- std over training subsamples)")
        show_table(os.path.join(ART, "stage6_paired_differences.csv"), "Conventional versus AI-assisted preprocessing: differences with 95 % bootstrap intervals")
        show_table(os.path.join(ART, "stage5_error_by_band.csv"), "Where the model fails: error by true-income band")
        for fn, cap in [("stage5_residuals.png", "Calibration and error by income band"), ("stage5_importance.png", "Grouped permutation importance"), ("stage4_comparison.png", "Validation comparison of the pipelines")]:
            for d in (FIG, ART):
                p = os.path.join(d, fn)
                if os.path.exists(p):
                    st.image(p, caption=cap)
                    break

    with tab_about:
        st.markdown(
            """
**Data.** American Community Survey 2022, California person records (PUMS), people aged 15 or more; target `PINCP` adjusted with `ADJINC`.

**What the number means.** An expected value for a profile. The model explains part of the variance only; it underestimates very high incomes and overestimates people with no income (see the Results tab).

**Not for decisions about individuals** (credit, hiring, pricing, benefits). Sensitive attributes are part of the training data; removing them was tested in the notebook (Steps 18 and 19).

**Intervals.** The 10 % and 90 % quantile models give an 80 % interval; its coverage is measured on the test set and differs by income band.
"""
        )


if __name__ == "__main__":
    main()
