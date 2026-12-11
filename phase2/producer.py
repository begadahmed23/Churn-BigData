"""Replay the Phase One synthetic generator into Kafka, one logical day at a time."""
import csv
import json
import os
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path
from collections import defaultdict
from confluent_kafka import Producer
from confluent_kafka.admin import AdminClient, NewTopic
from generator import generate

BROKER=os.getenv('KAFKA_BOOTSTRAP','kafka:9092')
TOPIC=os.getenv('KAFKA_TOPIC','loyalty-events')
DELAY=float(os.getenv('DEMO_DAY_SECONDS','12'))
N=int(os.getenv('DEMO_CUSTOMERS','1000'))
DAYS=int(os.getenv('DEMO_DAYS','60'))
if not 1 <= N <= 3000 or not 1 <= DAYS <= 60 or DELAY < 1:
    raise ValueError('Demo requires 1–3000 customers, 1–60 days and delay >= 1 second')
admin=AdminClient({'bootstrap.servers':BROKER})
for attempt in range(60):
    try:
        metadata=admin.list_topics(timeout=5)
        if TOPIC not in metadata.topics:
            admin.create_topics([NewTopic(TOPIC,num_partitions=1,replication_factor=1)])[TOPIC].result()
        metadata=admin.list_topics(topic=TOPIC,timeout=5)
        if len(metadata.topics[TOPIC].partitions)!=1:
            raise RuntimeError('Demo requires one Kafka partition for ordered clock ticks')
        break
    except Exception:
        if attempt==59: raise
        time.sleep(2)

producer=Producer({'bootstrap.servers':BROKER,'enable.idempotence':True,'acks':'all'})
errors=[]
def delivered(err,msg):
    if err: errors.append(str(err))
def emit(record):
    while True:
        try:
            producer.produce(TOPIC,partition=0,value=json.dumps(record,allow_nan=False).encode(),on_delivery=delivered)
            producer.poll(0)
            return
        except BufferError:
            producer.poll(1)
def flush():
    if producer.flush(60) or errors:
        raise RuntimeError(f'Kafka delivery failed: {errors[:3]}')
def tick(day):
    flush()
    emit({'type':'tick','asOfDate':day.isoformat()})
    flush()
    print('Published clock:',day,flush=True)
def rows(path):
    with open(path,newline='') as f:
        yield from csv.DictReader(f)
def integers(r, keys):
    for k in keys: r[k]=int(r[k])
    return r

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    # One reproducible cohort; use a distinct seed from Phase One.
    manifest=generate(root,target_bytes=1,batch=N,seed=2027)
    cutoff=date.fromisoformat(manifest['cutoff'])
    for r in rows(root/'businesses.csv'):
        emit({'type':'business',**integers(r,['cafeId','rewardTarget','pointsPerHundred','churnHorizonDays'])})
    for path in sorted((root/'customers').glob('*.csv')):
        for r in rows(path):
            emit({'type':'customer',**integers(r,['customerId','cafeId','joinLocationId'])})
    future=defaultdict(list)
    for path in sorted((root/'events').glob('*.csv')):
        for r in rows(path):
            integers(r,['id','customerId','cafeId','locationId'])
            for k in ['purchaseAmount','pointsDelta','rating']:
                r[k]=float(r[k]) if r[k] else None
            record={'type':'event',**r}
            day=date.fromisoformat(r['createdAt'])
            if day<=cutoff: emit(record)
            else: future[day].append(record)
    tick(cutoff)
    for step in range(1,DAYS+1):
        time.sleep(DELAY)
        day=cutoff+timedelta(days=step)
        for r in future[day]: emit(r)
        tick(day)
    print('Replay complete. Dashboard remains available.',flush=True)
