"""Kafka -> Spark Structured Streaming -> saved Phase One pipeline -> MongoDB."""
import json
import os
from pathlib import Path
from datetime import date, timedelta, datetime, timezone
from pymongo import MongoClient, ReplaceOne
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
# Import registers the XGBoost Spark stage for PipelineModel.load.
import xgboost.spark
from features import build_features, features, HORIZONS, EVENT_SCHEMA, CUSTOMER_SCHEMA, BUSINESS_SCHEMA

BROKER=os.getenv('KAFKA_BOOTSTRAP','kafka:9092')
TOPIC=os.getenv('KAFKA_TOPIC','loyalty-events')
ROOT=Path(os.getenv('MODEL_DIR','/models'))
LIMIT=200000
contract_path=ROOT/'feature_contract.json'
if not contract_path.is_file():
    raise SystemExit('Missing /models/feature_contract.json. Extract your completed Phase One results ZIP into models/ first.')
contract=json.loads(contract_path.read_text())
if contract.get('features')!=features or contract.get('window_days')!=90 or contract.get('churn_horizons')!=HORIZONS:
    raise SystemExit('Incompatible Phase One feature contract')
winner=contract['winner']
if winner not in {'LogisticRegression','RandomForest','XGBoost'}:
    raise SystemExit('Unsupported model winner')
model_path=ROOT/f'pipeline_{winner}'
if not model_path.is_dir():
    raise SystemExit(f'Missing trained pipeline: {model_path}')
spark=SparkSession.builder.appName('LoyaltyChurnPhase2').master('local[2]').config('spark.sql.shuffle.partitions','8').config('spark.sql.adaptive.enabled','false').getOrCreate()
spark.sparkContext.setLogLevel('WARN')
pipeline=PipelineModel.load(str(model_path))
if list(pipeline.stages[0].getInputCols())!=features or list(pipeline.stages[1].getInputCols())!=[c+'_imp' for c in features]:
    raise SystemExit('Saved pipeline feature order does not match contract')
db=MongoClient(os.getenv('MONGO_URI','mongodb://mongo:27017'),serverSelectionTimeoutMS=10000).loyalty
db.events.create_index([('createdAt',1)])
db.predictions.create_index([('asOfDate',1),('businessType',1)])
print('Loaded Phase One winner:',winner,flush=True)

def put(collection, records):
    if records:
        collection.bulk_write([ReplaceOne({'_id':r['_id']},r,upsert=True) for r in records.values()],ordered=False)

def bounded(collection, query, schema, date_field=None):
    rows=list(collection.find(query,{'_id':0}).limit(LIMIT+1))
    if len(rows)>LIMIT:
        raise RuntimeError('Demo safety limit exceeded; use distributed MongoDB connector for a larger cohort')
    if date_field:
        for r in rows: r[date_field]=date.fromisoformat(r[date_field])
    return spark.createDataFrame(rows,schema=schema)

def action(row,p):
    if p<.5: return 'Maintain normal loyalty engagement'
    if row['businessType']=='BARBERSHOP': return 'Suggest appointment reminder at usual haircut interval'
    if row['businessType']=='CAFE': return 'Consider a comeback drink reward'
    return 'Consider a personalized return-visit offer'

def process(batch,batch_id):
    groups={'business':{},'customer':{},'event':{}}
    ticks=[]
    # Kafka has one partition: offsets order historical events before the clock.
    for row in batch.orderBy('offset').toLocalIterator():
        r=json.loads(row.value)
        kind=r.pop('type')
        if kind=='tick':
            ticks.append(date.fromisoformat(r['asOfDate']))
            continue
        key=str(r['cafeId']) if kind=='business' else (f"{r['cafeId']}:{r['customerId']}" if kind=='customer' else str(r['id']))
        groups[kind][key]={'_id':key,**r}
    put(db.businesses,groups['business'])
    put(db.customers,groups['customer'])
    put(db.events,groups['event'])
    if not ticks: return
    day=max(ticks)
    iso=day.isoformat()
    previous=db.state.find_one({'_id':'current'})
    if previous and previous['asOfDate']>=iso:
        return
    customers=bounded(db.customers,{'createdAt':{'$lte':iso}},CUSTOMER_SCHEMA,'createdAt')
    businesses=bounded(db.businesses,{},BUSINESS_SCHEMA)
    events=bounded(db.events,{'createdAt':{'$gte':(day-timedelta(days=89)).isoformat(),'$lte':iso}},EVENT_SCHEMA,'createdAt')
    frame=build_features(events,customers,businesses,iso)
    scored=pipeline.transform(frame).withColumn('churnProbability',vector_to_array('probability')[1]).select('cafeId','customerId','businessType','churnHorizonDays','recencyDays','visits30','visits90','visitTrend','churnProbability','prediction')
    docs={}
    for row in scored.toLocalIterator():
        r=row.asDict()
        p=float(r['churnProbability'])
        if not 0<=p<=1: raise ValueError('Invalid model probability')
        key=f"{iso}:{r['cafeId']}:{r['customerId']}"
        docs[key]={'_id':key,**r,'asOfDate':iso,'model':winner,'risk':'High' if p>=.7 else ('Elevated' if p>=.5 else 'Low'),'action':action(r,p)}
    # Publish immutable dated snapshot first, then move the dashboard pointer.
    put(db.predictions,docs)
    total=len(docs); high=sum(r['risk']=='High' for r in docs.values())
    elevated=sum(r['risk']=='Elevated' for r in docs.values())
    state={'_id':'current','asOfDate':iso,'eligibleCustomers':total,'highRisk':high,'elevatedRisk':elevated,
           'eventsReceived':db.events.count_documents({'createdAt':{'$lte':iso}}),
           'model':winner,'batchId':int(batch_id),'processedAt':datetime.now(timezone.utc).isoformat()}
    db.history.replace_one({'_id':iso},{**state,'_id':iso},upsert=True)
    db.state.replace_one({'_id':'current'},state,upsert=True)
    print(f"Batch {batch_id} | as of {iso} | {total} eligible | {high} high risk",flush=True)

query=(spark.readStream.format('kafka').option('kafka.bootstrap.servers',BROKER).option('subscribe',TOPIC)
       .option('startingOffsets','earliest').option('maxOffsetsPerTrigger',5000).option('failOnDataLoss','true').load()
       .selectExpr('CAST(value AS STRING) AS value','offset')
       .writeStream.foreachBatch(process).option('checkpointLocation','/checkpoints/loyalty')
       .trigger(processingTime='3 seconds').start())
query.awaitTermination()
