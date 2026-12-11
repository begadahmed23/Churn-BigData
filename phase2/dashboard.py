import os
import pandas as pd
import streamlit as st
from pymongo import MongoClient

st.set_page_config(page_title='Loyalty Intelligence',page_icon='📊',layout='wide')
st.title('Loyalty Intelligence')
st.caption('Phase Two • Kafka → Spark ML → MongoDB • Synthetic data only')
@st.cache_resource
def connect():
    return MongoClient(os.getenv('MONGO_URI','mongodb://mongo:27017'),serverSelectionTimeoutMS=3000).loyalty

@st.fragment(run_every='2s')
def live():
    db=connect()
    try:
        current=db.state.find_one({'_id':'current'})
        if not current:
            st.info('Waiting for Spark to score the first Kafka snapshot. Check Docker logs if this persists.')
            return
        day=current['asOfDate']
        df=pd.DataFrame(list(db.predictions.find({'asOfDate':day},{'_id':0})))
        history=pd.DataFrame(list(db.history.find({},{'_id':0}).sort('asOfDate',1)))
    except Exception as exc:
        st.error(f'Database unavailable: {exc}')
        return
    st.caption(f"Simulated date: {day} | Model: {current['model']} | Spark batch: {current['batchId']} | Last processed UTC: {current['processedAt']}")
    a,b,c,d=st.columns(4)
    a.metric('Eligible members',current['eligibleCustomers'])
    b.metric('High risk',current['highRisk'])
    c.metric('Elevated risk',current['elevatedRisk'])
    d.metric('Events processed',current['eventsReceived'])
    if not history.empty:
        st.subheader('Risk over simulated time')
        st.line_chart(history.set_index('asOfDate')[['highRisk','elevatedRisk']])
    if df.empty:
        st.warning('No members with a recorded purchase in the last 90 days.')
        return
    st.subheader('Risk by business type')
    df['highRisk']=(df.risk=='High').astype(int)
    df['elevatedRisk']=(df.risk=='Elevated').astype(int)
    summary=df.groupby('businessType').agg(members=('customerId','size'),highRisk=('highRisk','sum'),elevatedRisk=('elevatedRisk','sum'),meanProbability=('churnProbability','mean'))
    summary['highRiskPercent']=100*summary.highRisk/summary.members
    left,right=st.columns(2)
    left.bar_chart(summary[['highRiskPercent']])
    right.dataframe(summary.round(3),use_container_width=True)
    st.subheader('Customer-level corrective actions')
    sector=st.selectbox('Business type',['All','CAFE','BARBERSHOP','RESTAURANT'])
    minimum=st.slider('Minimum churn probability',0.,1.,.5,.05)
    subset=df[df.churnProbability>=minimum]
    if sector!='All': subset=subset[subset.businessType==sector]
    subset=subset.sort_values('churnProbability',ascending=False)
    columns=['cafeId','customerId','businessType','churnHorizonDays','recencyDays','visits30','churnProbability','risk','action']
    st.dataframe(subset[columns],use_container_width=True,hide_index=True,column_config={'churnProbability':st.column_config.ProgressColumn('Churn probability',min_value=0,max_value=1,format='%.2f')})
    st.download_button('Export suggested actions',subset[columns].to_csv(index=False),'suggested_actions.csv','text/csv')
    st.caption('Risk bands are illustrative (≥0.70 high, ≥0.50 elevated), not validated intervention thresholds. Recommendations are suggestions only; no messages are sent. Model scores predict absence of a recorded purchase, not proven customer loss.')
live()
