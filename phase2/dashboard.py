import os
import json
from pathlib import Path
from datetime import date, timedelta
import pandas as pd
import streamlit as st
from pymongo import MongoClient

ROOT = Path("/models")
st.set_page_config(page_title="Loyalty Intelligence", layout="wide")
st.markdown("""<style>
.stApp {background:#f5f5f7;color:#1d1d1f}
[data-testid="stHeader"] {background:transparent}
.block-container {max-width:1100px;padding-top:3rem}
[data-testid="stMetric"] {background:white;border:1px solid #e5e5ea;border-radius:20px;padding:20px}
[data-testid="stMetricLabel"],[data-testid="stMetricValue"] {color:#1d1d1f}
h1,h2,h3 {letter-spacing:-.04em;color:#1d1d1f}
</style>""", unsafe_allow_html=True)
st.title("Loyalty Intelligence")
st.caption("Understand your customers. Predict inactivity. Plan retention. • Synthetic research data")

@st.cache_resource
def connect():
    return MongoClient(os.getenv("MONGO_URI","mongodb://mongo:27017"),serverSelectionTimeoutMS=3000).loyalty

@st.cache_resource
def engine():
    from pyspark.sql import SparkSession
    from pyspark.ml import PipelineModel
    import xgboost.spark
    contract = json.loads((ROOT/"feature_contract.json").read_text())
    spark = SparkSession.builder.master("local[2]").appName("LoyaltyWhatIf").config("spark.driver.memory","1g").config("spark.sql.shuffle.partitions","2").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark, PipelineModel.load(str(ROOT/f"pipeline_{contract['winner']}"))

def simulate(db, row, day, days):
    from features import build_features, EVENT_SCHEMA, CUSTOMER_SCHEMA, BUSINESS_SCHEMA
    from pyspark.ml.functions import vector_to_array
    spark, model = engine()
    key = {"cafeId":int(row.cafeId),"customerId":int(row.customerId)}
    def frame(collection, query, schema, dated=False):
        rows = list(collection.find(query,{"_id":0}))
        if dated:
            for r in rows: r["createdAt"] = date.fromisoformat(r["createdAt"])
        return spark.createDataFrame(rows,schema=schema)
    events = frame(db.events,{**key,"createdAt":{"$gte":(day-timedelta(days=89)).isoformat(),"$lte":day.isoformat()}},EVENT_SCHEMA,True)
    customers = frame(db.customers,key,CUSTOMER_SCHEMA,True)
    businesses = frame(db.businesses,{"cafeId":key["cafeId"]},BUSINESS_SCHEMA)
    def score(at):
        f = build_features(events,customers,businesses,at.isoformat())
        rows = model.transform(f).select(vector_to_array("probability")[1].alias("score"),"recencyDays","visits30").collect()
        return rows[0].asDict() if rows else None
    return score(day), score(day+timedelta(days=days))

def table(name):
    p=ROOT/name
    if p.is_file(): st.dataframe(pd.read_csv(p),hide_index=True,use_container_width=True)

def image(name):
    p=ROOT/name
    if p.is_file(): st.image(str(p),use_container_width=True)

page=st.segmented_control("Navigation",["Overview","AI Prediction","Technical Results"],default="Overview",label_visibility="collapsed") or "Overview"
if page=="Technical Results":
    st.header("Research results")
    with st.expander("Model evaluation",expanded=True):
        table("test_metrics.csv")
        image("model_comparison.png")
        st.caption("Accuracy alone is insufficient; inspect recall and PR-AUC.")
    with st.expander("Explainable AI"):
        image("shap_global.png")
        image("shap_local.png")
        st.caption("SHAP describes model output, not causation.")
    with st.expander("Big Data and Spark"):
        p=ROOT/"dataset_manifest.json"
        if p.is_file(): st.json(json.loads(p.read_text()))
        table("spark_benchmarks.csv")
        image("spark_benchmark.png")
        table("cpu_gpu_benchmark.csv")
    st.caption("Synthetic events → Kafka → Spark → trained model → MongoDB → dashboard")
    st.stop()

try:
    db=connect()
    current=db.state.find_one({"_id":"current"})
    if not current:
        st.info("Waiting for the first streaming snapshot.")
        st.stop()
    day=date.fromisoformat(current["asOfDate"])
    df=pd.DataFrame(list(db.predictions.find({"asOfDate":day.isoformat()},{"_id":0})))
except Exception as exc:
    st.error(f"Database unavailable: {exc}")
    st.stop()
st.caption(f"Snapshot {day} • {current['model']} • Batch {current['batchId']}")
if st.button("Refresh data"): st.rerun()
if df.empty:
    st.info("No eligible customers.")
    st.stop()
df=df.sort_values("churnProbability",ascending=False).reset_index(drop=True)
if page=="Overview":
    st.header("Your customers at a glance")
    for col,label,key in zip(st.columns(4),["Customers analyzed","Events processed","Elevated risk","High risk"],["eligibleCustomers","eventsReceived","elevatedRisk","highRisk"]):
        col.metric(label,f"{current[key]:,}")
    st.subheader("Customers to review")
    st.caption("Highest model scores, even when below the illustrative risk thresholds.")
    st.dataframe(df.head(10)[["customerId","businessType","recencyDays","churnProbability","risk"]],hide_index=True,use_container_width=True,column_config={"churnProbability":st.column_config.ProgressColumn("Churn score",min_value=0,max_value=1,format="%.3f")})
    st.info("Open AI Prediction to select a customer and test what happens if they stop visiting.")
else:
    st.header("Will this customer come back?")
    st.write("Choose a customer to see their activity and estimate how their risk changes if they do not return.")
    sector=st.selectbox("Business type",["All"]+sorted(df.businessType.unique().tolist()))
    choices=df if sector=="All" else df[df.businessType==sector]
    idx=st.selectbox("Select customer",choices.index.tolist(),format_func=lambda i:f"Customer {df.loc[i,'customerId']} · Business {df.loc[i,'cafeId']} · {df.loc[i,'businessType']}")
    row=df.loc[idx]
    a,b,c=st.columns(3)
    a.metric("Current churn score",f"{row.churnProbability:.1%}")
    b.metric("Days since last visit",int(row.recencyDays))
    c.metric("Visits in last 30 days",int(row.visits30))
    st.caption(f"Prediction horizon: {row.churnHorizonDays} days. Scores are not calibrated guarantees.")
    st.subheader("Test a future scenario")
    days=st.slider("Additional days without activity",0,60,14)
    st.caption("Imagine the customer makes no visits for this many more days.")
    if st.button("Predict future risk",type="primary",use_container_width=True):
        try:
            with st.spinner("Rebuilding customer history and running the trained model…"):
                before,after=simulate(db,row,day,days)
            if before is None or abs(before["score"]-float(row.churnProbability))>1e-5:
                st.error("Baseline does not match the stored prediction. Simulation withheld.")
            elif after is None:
                st.warning("No purchase remains in the 90-day window. This customer is outside the model's eligible population; no score is reported.")
            else:
                a,b=st.columns(2)
                a.metric("Original score",f"{before['score']:.1%}")
                b.metric("Simulated score",f"{after['score']:.1%}",f"{(after['score']-before['score'])*100:+.1f} percentage points",delta_color="inverse")
                st.write(f"After {days} days: {after['recencyDays']} days since last visit; {after['visits30']} recent visits.")
                st.success("Suggested action: "+({"CAFE":"Consider a return-visit drink reward.","BARBERSHOP":"Consider an appointment reminder.","RESTAURANT":"Consider a return-visit offer."}.get(row.businessType,"Review customer engagement.")))
                st.caption("This is a simulated scenario. The score estimates inactivity, not a guaranteed outcome.")
        except Exception as exc:
            st.error(f"Simulation could not complete: {exc}")
