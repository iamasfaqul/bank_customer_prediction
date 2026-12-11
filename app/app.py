"""
Term Deposit Subscription Predictor - Streamlit app
CSE431 Group 09 | Bank Marketing (UCI)

Run from the project folder:
    streamlit run app/app.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent.parent          # project folder
JOB_MODE, EDU_MODE = "blue-collar", "secondary"          # 'unknown' replacements learned from the training set (Notebook 02)
CAT_COLS = ["job", "marital", "education", "contact", "month", "poutcome", "age_group"]
NUM_COLS = ["age", "day", "pdays", "balance_log", "campaign_log", "previous_log"]
RAW_COLS = ["age", "job", "marital", "education", "default", "balance", "housing", "loan",
            "contact", "day", "month", "campaign", "pdays", "previous", "poutcome"]

JOBS = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
        "self-employed", "services", "student", "technician", "unemployed"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def prepare(raw, scaler, columns):
    """Apply exactly the same preprocessing as Notebook 02 to new customer data."""
    d = raw.drop(columns=[c for c in ["duration", "y"] if c in raw.columns]).copy()
    for col in ["default", "housing", "loan"]:
        d[col] = d[col].map({"yes": 1, "no": 0})
    d["prev_contacted"] = (d["pdays"] != -1).astype(int)
    d["pdays"] = d["pdays"].replace(-1, 0)
    d["balance_log"] = np.sign(d["balance"]) * np.log1p(d["balance"].abs())
    d["campaign_log"] = np.log1p(d["campaign"])
    d["previous_log"] = np.log1p(d["previous"])
    d["age_group"] = pd.cut(d["age"], [0, 29, 39, 49, 59, 120],
                            labels=["<30", "30-39", "40-49", "50-59", "60+"]).astype(str)
    d = d.drop(["balance", "campaign", "previous"], axis=1)
    d["job"] = d["job"].replace("unknown", JOB_MODE)
    d["education"] = d["education"].replace("unknown", EDU_MODE)
    d = pd.get_dummies(d, columns=CAT_COLS, dtype=int)
    d = d.reindex(columns=columns, fill_value=0)
    d[NUM_COLS] = scaler.transform(d[NUM_COLS])
    return d


def priority(p):
    if p >= 0.6:
        return "High"
    if p >= 0.5:
        return "Medium"
    return "Low"


# ---------------------------------------------------------------- UI
if __name__ == "__main__":
    st.set_page_config(page_title="Term Deposit Predictor", layout="wide")

    @st.cache_resource
    def load_artifacts():
        model = joblib.load(BASE / "models" / "final_model.pkl")
        scaler = joblib.load(BASE / "models" / "scaler.pkl")
        columns = joblib.load(BASE / "models" / "columns.pkl")
        return model, scaler, columns

    model, scaler, columns = load_artifacts()

    st.title("Term Deposit Subscription Predictor")
    st.write("Helps a bank's call-centre team decide **which clients to call first** in a term-deposit "
             "campaign. Model: tuned Random Forest (test F1 = 0.464, ROC-AUC = 0.803).")

    tab_single, tab_batch = st.tabs(["Single client", "Call list (CSV upload)"])

    # ---------- Single client
    with tab_single:
        with st.form("client_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.subheader("Client profile")
                age = st.number_input("Age", 18, 95, 35)
                job = st.selectbox("Job", JOBS, index=JOBS.index("management"))
                marital = st.selectbox("Marital status", ["married", "single", "divorced"])
                education = st.selectbox("Education", ["secondary", "tertiary", "primary"])
            with c2:
                st.subheader("Finance")
                balance = st.number_input("Average yearly balance (euros)", -10000, 110000, 1000, step=100)
                default = st.radio("Credit in default?", ["no", "yes"], horizontal=True)
                housing = st.radio("Housing loan?", ["no", "yes"], horizontal=True)
                loan = st.radio("Personal loan?", ["no", "yes"], horizontal=True)
            with c3:
                st.subheader("Campaign")
                contact = st.selectbox("Contact channel", ["cellular", "telephone", "unknown"])
                month = st.selectbox("Month of contact", MONTHS, index=MONTHS.index("may"))
                day = st.slider("Day of month", 1, 31, 15)
                campaign = st.number_input("Calls in this campaign (incl. this one)", 1, 63, 1)
                contacted_before = st.radio("Contacted in a previous campaign?", ["no", "yes"], horizontal=True)
                pdays = st.number_input("Days since last contact (if contacted before)", 1, 871, 90)
                previous = st.number_input("Contacts before this campaign (if contacted before)", 1, 275, 1)
                poutcome = st.selectbox("Previous campaign outcome (if contacted before)", ["failure", "success", "other"])
            submitted = st.form_submit_button("Predict", type="primary")

        if submitted:
            if contacted_before == "no":
                pdays, previous, poutcome = -1, 0, "unknown"
            client = pd.DataFrame([{
                "age": age, "job": job, "marital": marital, "education": education,
                "default": default, "balance": balance, "housing": housing, "loan": loan,
                "contact": contact, "day": day, "month": month, "campaign": campaign,
                "pdays": pdays, "previous": previous, "poutcome": poutcome,
            }])
            p = model.predict_proba(prepare(client, scaler, columns))[0, 1]
            level = priority(p)

            m1, m2 = st.columns(2)
            m1.metric("Subscription probability", f"{p:.0%}")
            m2.metric("Call priority", level)
            st.progress(float(p))
            if level == "High":
                st.success("Recommended: call this client early in the campaign.")
            elif level == "Medium":
                st.info("Worth calling after the high-priority clients.")
            else:
                st.warning("Low chance of subscribing: keep for later or skip to save call-centre time.")

    # ---------- Batch call list
    with tab_batch:
        st.write("Upload a CSV with the same client columns as the UCI file "
                 f"({', '.join(RAW_COLS)}). The app ranks clients by subscription probability.")
        file = st.file_uploader("Client list (CSV)", type="csv")
        if file is not None:
            raw = pd.read_csv(file, sep=None, engine="python")
            missing = [c for c in RAW_COLS if c not in raw.columns]
            if missing:
                st.error(f"Missing columns: {', '.join(missing)}")
            else:
                result = raw.copy()
                result["probability"] = model.predict_proba(prepare(raw, scaler, columns))[:, 1].round(3)
                result["priority"] = result["probability"].apply(priority)
                result = result.sort_values("probability", ascending=False).reset_index(drop=True)
                st.write(f"**{(result['priority'] == 'High').sum()}** of {len(result)} clients are high priority.")
                st.dataframe(result)
                st.download_button("Download ranked call list", result.to_csv(index=False),
                                   "ranked_call_list.csv", "text/csv")
