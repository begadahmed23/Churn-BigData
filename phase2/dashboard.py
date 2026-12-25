import os
from pathlib import Path
import json
import pandas as pd
import streamlit as st
from pymongo import MongoClient

st.set_page_config(page_title="Loyalty Intelligence", layout="wide")
st.title("Loyalty Intelligence")
st.caption("Customer retention research • Synthetic data only • Kafka / Spark / XGBoost / MongoDB")
ROOT = Path("/models")

@st.cache_resource
def connect():
    return MongoClient(os.getenv("MONGO_URI", "mongodb://mongo:27017"), serverSelectionTimeoutMS=3000).loyalty

def artifact(name):
    path = ROOT / name
    if path.is_file():
        return pd.read_csv(path)
    return pd.DataFrame()

def image(name):
    path = ROOT / name
    if path.is_file():
        st.image(str(path), use_container_width=True)

@st.fragment(run_every="5s")
def overview():
    try:
        db = connect()
        current = db.state.find_one({"_id": "current"})
        if not current:
            st.info("Waiting for the first scored snapshot.")
            return
        history = pd.DataFrame(list(db.history.find({}, {"_id": 0}).sort("asOfDate", 1)))
        day = current["asOfDate"]
        df = pd.DataFrame(list(db.predictions.find({"asOfDate": day}, {"_id": 0})))
    except Exception as exc:
        st.error(f"Database unavailable: {exc}")
        return
    st.caption(f"Snapshot {day} • {current['model']} • Batch {current['batchId']} • UTC {current['processedAt']}")
    if st.button("Refresh latest snapshot", key="refresh"):
        st.rerun(scope="fragment")
    for col, label, key in zip(st.columns(4), ["Events processed", "Eligible members", "High risk", "Elevated risk"], ["eventsReceived", "eligibleCustomers", "highRisk", "elevatedRisk"]):
        col.metric(label, f"{current[key]:,}")
    if df.empty:
        st.warning("No eligible members in this snapshot.")
        return
    left, right = st.columns(2)
    with left:
        st.subheader("Churn probability distribution")
        bins = pd.cut(df.churnProbability, bins=[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1], include_lowest=True)
        counts = bins.value_counts(sort=False)
        counts.index = [f"{i*10}–{(i+1)*10}%" for i in range(10)]
        st.bar_chart(counts.rename("Members"))
    with right:
        st.subheader("Average score by sector")
        st.bar_chart(df.groupby("businessType").churnProbability.mean())
    if not history.empty:
        st.subheader("Risk over simulated time")
        st.line_chart(history.set_index("asOfDate")[["highRisk", "elevatedRisk"]])
    st.subheader("Customer intelligence")
    a,b,c = st.columns(3)
    sector = a.selectbox("Business type", ["All"] + sorted(df.businessType.unique().tolist()))
    minimum = b.slider("Minimum score", 0.0, 1.0, 0.0, .05)
    limit = c.selectbox("Show customers", [20, 50, 100, "All"])
    subset = df[df.churnProbability >= minimum]
    if sector != "All":
        subset = subset[subset.businessType == sector]
    subset = subset.sort_values("churnProbability", ascending=False)
    columns = ["cafeId","customerId","businessType","churnHorizonDays","recencyDays","visits30","churnProbability","risk","action"]
    shown = subset if limit == "All" else subset.head(limit)
    st.caption(f"{len(subset):,} matching customers; ranked by model score.")
    st.dataframe(shown[columns], hide_index=True, use_container_width=True, column_config={"churnProbability": st.column_config.ProgressColumn("Churn score", min_value=0, max_value=1, format="%.3f")})
    st.download_button("Export filtered customers (CSV)", subset[columns].to_csv(index=False), "customer_scores.csv", "text/csv")
    st.subheader("Retention campaign planner")
    st.caption("Local what-if planning only. No messages are sent and no predictions are modified.")
    budget = st.number_input("Maximum customers to contact", min_value=1, max_value=1000, value=20)
    if st.button("Generate retention plan", type="primary"):
        plan = subset.head(int(budget))[columns].copy()
        plan["proposedAction"] = plan.businessType.map({"CAFE":"Consider a return-visit drink reward","BARBERSHOP":"Consider an appointment reminder","RESTAURANT":"Consider a return-visit offer"}).fillna("Review engagement")
        st.session_state["plan_csv"] = plan.to_csv(index=False)
        st.session_state["plan_rows"] = plan
        st.session_state["plan_day"] = day
    if "plan_rows" in st.session_state:
        st.caption(f"Generated from snapshot {st.session_state['plan_day']}; {len(st.session_state['plan_rows'])} candidates. Ranking is not a validated intervention threshold.")
        st.dataframe(st.session_state["plan_rows"][["customerId","businessType","churnProbability","proposedAction"]], hide_index=True)
        st.download_button("Download retention plan", st.session_state["plan_csv"], "retention_plan.csv", "text/csv")
    st.caption("High ≥ 0.70; elevated ≥ 0.50. Scores predict absence of recorded purchase, not proven customer loss.")

tab1, tab2, tab3 = st.tabs(["Live intelligence", "Model laboratory", "Big Data engineering"])
with tab1:
    overview()
with tab2:
    st.header("Phase 1 • Model evaluation")
    for name, label in [("validation_metrics.csv","Validation metrics"),("test_metrics.csv","Held-out test metrics"),("sector_metrics.csv","Sector metrics")]:
        st.subheader(label)
        data = artifact(name)
        if not data.empty:
            st.dataframe(data, hide_index=True, use_container_width=True)
        else:
            st.info("Artifact not available.")
    image("model_comparison.png")
    st.subheader("Explainable AI")
    a,b = st.columns(2)
    with a: image("shap_global.png")
    with b: image("shap_local.png")
    st.caption("SHAP explains XGBoost model output, not causal effects.")
    with st.expander("Confusion matrices"):
        for model in ["LogisticRegression","RandomForest","XGBoost"]:
            image(f"confusion_{model}.png")
with tab3:
    st.header("Phase 1 • Data and processing")
    manifest = ROOT / "dataset_manifest.json"
    if manifest.is_file():
        st.json(json.loads(manifest.read_text()))
    st.subheader("Spark optimization")
    st.dataframe(artifact("spark_benchmarks.csv"), hide_index=True, use_container_width=True)
    image("spark_benchmark.png")
    st.subheader("CPU / GPU benchmark")
    st.dataframe(artifact("cpu_gpu_benchmark.csv"), hide_index=True, use_container_width=True)
    image("cpu_gpu.png")
    st.subheader("Phase 2 • Architecture")
    st.code("Synthetic events → Kafka → Spark Structured Streaming → trained pipeline → MongoDB → Streamlit", language=None)
    st.caption("Local synthetic replay; not a production-scale streaming benchmark.")
