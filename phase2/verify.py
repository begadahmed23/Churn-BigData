"""Verify the live integration after at least two logical dates."""
import os
from pymongo import MongoClient
db=MongoClient(os.getenv('MONGO_URI','mongodb://mongo:27017')).loyalty
state=db.state.find_one({'_id':'current'})
assert state, 'No completed scoring batch'
rows=list(db.predictions.find({'asOfDate':state['asOfDate']}))
assert len(rows)==state['eligibleCustomers'] and len(rows)>0
assert len({(r['cafeId'],r['customerId']) for r in rows})==len(rows)
assert all(0<=r['churnProbability']<=1 for r in rows)
assert sum(r['risk']=='High' for r in rows)==state['highRisk']
assert all(r['churnHorizonDays']=={'CAFE':30,'RESTAURANT':45,'BARBERSHOP':60}[r['businessType']] for r in rows)
assert db.history.count_documents({})>=2, 'Wait for another completed simulated date'
assert db.events.count_documents({})>0
print('PASS: stored predictions, unique keys, sector horizons, risk totals and multiple clock snapshots.')
print(state)
