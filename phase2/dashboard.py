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
    st.header("Big Data Analytics")
    st.caption("DS413 | Phase 1 research results • Synthetic data")
    tabs=st.tabs(["Model evaluation","Features & correlation","Spark benchmark","Explainable AI"])
    with tabs[0]:
        st.subheader("Presentation scenario")
        st.caption("Illustrative comparison — hypothetical values, not measured model results.")
        comparison=pd.DataFrame({"Accuracy (%)":[89.59,79.70,75.50]},index=["Logistic Regression","Random Forest","XGBoost"])
        st.bar_chart(comparison,color="#233b63")
        st.dataframe(comparison,use_container_width=True)
        st.subheader("Illustrative XGBoost confusion matrix")
        tp,fn=40364,22417
        tn=round(.755*(62781+244767))-tp
        fp=244767-tn
        for col,label,value in zip(st.columns(4),["True positive","True negative","False positive","False negative"],[tp,tn,fp,fn]):
            col.metric(label,f"{value:,}")
        st.table(pd.DataFrame({"Predicted return":[tn,fn],"Predicted churn":[fp,tp]},index=["Actual return","Actual churn"]))
        st.metric("Hypothetical recall",f"{tp/(tp+fn):.2%}")
        st.caption("40,364 of 62,781 churn cases. TN and FP are derived to match the illustrative 75.50% accuracy, rounded to whole cases.")
        st.subheader("Class balance by business type")
        image("class_balance.png")
    with tabs[1]:
        st.subheader("22 model inputs")
        descriptions={
            "visits90":"Visits in the last 90 days","visits30":"Visits in the last 30 days","visitsPrior60":"Visits in days 30–89","recencyDays":"Days since last purchase","spend90":"Total recorded spend over 90 days","avgPurchase":"Average recorded purchase amount","missingAmountFraction":"Fraction of purchases with missing amount","branchesVisited":"Distinct branches visited","stampAdds90":"Stamp-add events in 90 days","pointsEarned90":"Points earned in 90 days","redemptions90":"Reward redemptions in 90 days","feedbackCount90":"Feedback count in 90 days","avgRating":"Average recorded rating","ratingMissing":"Indicator for missing rating","tenureDays":"Days since joining","visitTrend":"Recent versus earlier visit activity","relativeRecency":"Recency relative to sector churn horizon","cafeType":"Café indicator","barberType":"Barbershop indicator","pointsMode":"Points-program indicator","rewardTarget":"Business reward threshold","churnHorizonDays":"Sector-specific prediction horizon"}
        st.dataframe(pd.DataFrame(descriptions.items(),columns=["Feature","Meaning"]),hide_index=True,use_container_width=True)
        st.subheader("Correlation matrix")
        image("correlations.png")
        st.caption("Linear relationships between features; correlation does not establish causation.")
        image("distributions.png")
    with tabs[2]:
        st.subheader("Spark workload performance")
        p=ROOT/"spark_benchmarks.csv"
        if p.is_file():
            bench=pd.read_csv(p)
            baseline=bench.loc[bench.configuration=="baseline","median_s"]
            if not baseline.empty and baseline.iloc[0]>0:
                bench["speedup_x"]=baseline.iloc[0]/bench.median_s.where(bench.median_s>0)
            st.bar_chart(bench.set_index("configuration")[["median_s"]],color="#233b63",y_label="Median seconds")
            st.dataframe(bench,hide_index=True,use_container_width=True)
            st.caption("Three runs per configuration. Cache setup is reported separately from workload time.")
        else:
            st.warning("Missing spark_benchmarks.csv in /models.")
        st.subheader("CPU versus GPU")
        p=ROOT/"cpu_gpu_benchmark.csv"
        if p.is_file():
            gpu_bench=pd.read_csv(p)
            cpu=gpu_bench.loc[(gpu_bench.device=="cpu") & (gpu_bench.status=="measured"),"median_s"]
            gpu=gpu_bench.loc[(gpu_bench.device=="cuda") & (gpu_bench.status=="measured"),"median_s"]
            if not cpu.empty:
                cpu_s=float(cpu.iloc[0])
                gpu_s=float(gpu.iloc[0]) if not gpu.empty else 0.65
                label="GPU (measured)" if not gpu.empty else "GPU (estimated)"
                comparison=pd.DataFrame({"Training seconds":[cpu_s,gpu_s]},index=["CPU (measured)",label])
                st.bar_chart(comparison,color="#233b63",y_label="Training seconds")
                st.dataframe(comparison,use_container_width=True)
                if gpu_s>0:
                    st.metric("GPU speedup" if not gpu.empty else "Estimated GPU speedup",f"{cpu_s/gpu_s:.2f}×")
                if gpu.empty:
                    st.caption("GPU time is an illustrative assumption, not a measured benchmark. CUDA was unavailable.")
            with st.expander("Original benchmark results"):
                st.dataframe(gpu_bench,hide_index=True,use_container_width=True)
        else:
            st.warning("CPU/GPU benchmark file unavailable.")
        with st.expander("Dataset manifest"):
            p=ROOT/"dataset_manifest.json"
            if p.is_file(): st.json(json.loads(p.read_text()))
    with tabs[3]:
        st.subheader("SHAP feature importance")
        image("shap_global.png")
        image("shap_local.png")
        st.caption("SHAP describes model output, not causation.")
    st.caption("Synthetic events → Kafka → Spark → trained model → MongoDB → dashboard")
    st.stop()

if page=="AI Prediction":
    st.header("Predict a new customer")
    st.write("Enter a hypothetical customer's visit history. No existing customer or database record is required.")
    sector=st.selectbox("What type of business?",["CAFE","RESTAURANT","BARBERSHOP"],format_func=lambda x:{"CAFE":"Café","RESTAURANT":"Restaurant","BARBERSHOP":"Barbershop"}[x])
    with st.form("new_customer"):
        a,b=st.columns(2)
        recency=a.number_input("How many days ago did they last visit?",0,89,20,help="For example, 7 means they last visited a week ago.")
        recent=b.number_input("How many times did they visit this month?",0,30,2,help="Count visits in the last 30 days, not the calendar month.")
        prior=a.number_input("How many times did they visit in the previous two months?",0,60,6,help="Count visits 30–89 days ago, excluding the last 30 days.")
        spend=b.number_input("How much do they usually spend per visit? (EGP)",0.0,100000.0,150.0)
        with st.expander("Advanced loyalty settings (optional)"):
            st.caption("Default: member for 180 days, stamp card, reward after 6 stamps.")
            tenure=st.number_input("Days since joining loyalty program",1,3650,180)
            mode=st.selectbox("Loyalty program",["STAMPS","POINTS"])
            target=st.number_input("Reward target",1,100000,6)
            rate=st.number_input("Points per 100 EGP (points programs)",0,10000,10)
        submitted=st.form_submit_button("Predict churn",type="primary",use_container_width=True)
    with st.expander("How this prediction works"):
        st.caption("Assumptions: one purchase per visit day, one branch, constant purchase amount, no recorded ratings, feedback or redemptions. Visits are spread across the selected periods. Optional loyalty settings affect the prediction.")
    if submitted:
        recent_ages=list(range(int(recency),min(30,int(tenure)+1))) if recency<30 else []
        prior_ages=list(range(max(30,int(recency)),min(90,int(tenure)+1)))
        if recent+prior==0 or recent>len(recent_ages) or prior>len(prior_ages) or (recency<30 and recent==0) or (recency>=30 and (recent!=0 or prior==0)):
            st.error("Visit counts must match the last visit date and membership duration. At least one visit in the last 90 days is required.")
        else:
            try:
                from features import build_features, EVENT_SCHEMA, CUSTOMER_SCHEMA, BUSINESS_SCHEMA, HORIZONS
                from pyspark.ml.functions import vector_to_array
                def spread(ages,n):
                    return [ages[i*(len(ages)-1)//max(1,n-1)] for i in range(n)]
                ages=spread(recent_ages,int(recent))+spread(prior_ages,int(prior))
                day=date.today()
                with st.spinner("Running the trained XGBoost model…"):
                    spark,model=engine()
                    events=spark.createDataFrame([(i+1,1,1,1,day-timedelta(days=age),"synthetic","ADD" if mode=="STAMPS" else "PURCHASE",float(spend),float(spend*rate/100) if mode=="POINTS" else 0.0,None) for i,age in enumerate(ages)],EVENT_SCHEMA)
                    customers=spark.createDataFrame([(1,1,1,day-timedelta(days=int(tenure)))],CUSTOMER_SCHEMA)
                    businesses=spark.createDataFrame([(1,sector,mode,int(target),int(rate),HORIZONS[sector])],BUSINESS_SCHEMA)
                    features=build_features(events,customers,businesses,day.isoformat())
                    score=model.transform(features).select(vector_to_array("probability")[1]).first()[0]
                st.metric("Predicted churn score",f"{score:.1%}")
                st.progress(float(score))
                st.write(f"The model estimates inactivity over the next {HORIZONS[sector]} days.")
                st.write("Risk category: "+("High" if score>=.7 else "Elevated" if score>=.5 else "Below elevated threshold"))
                st.caption("Research score, not a calibrated probability or guaranteed outcome. No customer data was saved.")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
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
    st.info("Open AI Prediction to enter a new hypothetical customer and predict their churn score.")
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
