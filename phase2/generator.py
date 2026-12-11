"""Synthetic, BeLoyal-inspired loyalty event export. No external data access."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

CUTOFF = pd.Timestamp('2026-09-30')
BUSINESS_TYPES = np.array(['CAFE','BARBERSHOP','RESTAURANT'])
HORIZONS = {'CAFE':30, 'BARBERSHOP':60, 'RESTAURANT':45}
# Mean visits per 30 days; illustrative assumptions, not measured BeLoyal data.
RATES = {'CAFE':5.0, 'BARBERSHOP':1.4, 'RESTAURANT':2.7}
AMOUNTS = {'CAFE':135., 'BARBERSHOP':260., 'RESTAURANT':360.}
EVENT_COLUMNS = ['id','customerId','cafeId','locationId','createdAt','source','kind','purchaseAmount','pointsDelta','rating']

def generate(root, target_bytes=3_200_000_000, batch=30000, seed=42):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    events=root/'events'; customers=root/'customers'
    if events.exists() or customers.exists():
        raise FileExistsError('Use a new data directory or explicitly remove the prior synthetic run.')
    events.mkdir(); customers.mkdir(); rng=np.random.default_rng(seed)
    n_business=240
    btypes=np.resize(BUSINESS_TYPES,n_business); rng.shuffle(btypes)
    businesses=pd.DataFrame({'cafeId':np.arange(n_business),'businessType':btypes,
        'loyaltyMode':np.where(rng.random(n_business)<.35,'POINTS','STAMPS'),
        'rewardTarget':rng.integers(5,11,n_business), 'pointsPerHundred':10,
        'churnHorizonDays':[HORIZONS[x] for x in btypes]})
    businesses.to_csv(root/'businesses.csv',index=False)
    pd.DataFrame({'locationId':np.arange(n_business*2), 'cafeId':np.repeat(np.arange(n_business),2)}).to_csv(root/'locations.csv',index=False)
    total=0; rows=0; member_count=0; part=0; next_event=0
    while total < target_bytes:
        n=batch; ids=np.arange(member_count,member_count+n); cafe=rng.integers(0,n_business,n)
        bt=btypes[cafe]; mode=businesses.loyaltyMode.to_numpy()[cafe]
        join_days=rng.integers(90,730,n); home=cafe*2+rng.integers(0,2,n)
        member=pd.DataFrame({'customerId':ids,'cafeId':cafe,'joinLocationId':home,
            'createdAt':(CUTOFF-pd.to_timedelta(join_days,unit='D')).strftime('%Y-%m-%d')})
        member.to_csv(customers/f'part-{part:05}.csv',index=False)
        baseline=np.array([RATES[x] for x in bt])*rng.lognormal(0,.65,n)
        # Latent loyalty changes affect observed history and later activity, with noise.
        trend=rng.normal(-.12,.62,n); quality=rng.normal(0,1,n)
        future_shock=rng.normal(0,.65,n) - (rng.random(n)<.13)*2.8
        frames=[]
        for start,width,multiplier in [(-89,60,np.ones(n)*2),(-29,30,np.exp(trend)),(1,60,2*np.exp(.85*trend+.20*quality+future_shock))]:
            counts=rng.poisson(np.clip(baseline*multiplier,0,100))
            local=np.repeat(np.arange(n),counts)
            days=rng.integers(start,start+width,len(local))
            frames.append(pd.DataFrame({'local':local,'day':days}))
        v=pd.concat(frames,ignore_index=True).sort_values(['local','day'],kind='stable').reset_index(drop=True)
        local=v.local.to_numpy(); days=v.day.to_numpy(); m=len(v)
        base=np.array([AMOUNTS[x] for x in bt])[local]
        true_amt=np.clip(base*rng.lognormal(0,.48,m),15,1000).round(2)
        point_mode=mode[local]=='POINTS'; points=(true_amt/10).round(2)
        dates=(CUTOFF+pd.to_timedelta(days,unit='D')).strftime('%Y-%m-%d')
        loc=np.where(rng.random(m)<.85,home[local],cafe[local]*2+(1-home[local]%2))
        recorded=true_amt.copy(); recorded[rng.random(m)<.055]=np.nan
        purchase=pd.DataFrame({'customerId':ids[local],'cafeId':cafe[local],'locationId':loc,'createdAt':dates,
            'source':np.where(point_mode,'PointsTransaction','StampTransaction'), 'kind':np.where(point_mode,'PURCHASE','ADD'),
            'purchaseAmount':recorded,'pointsDelta':np.where(point_mode,points,np.nan),'rating':np.nan})
        seq=v.groupby('local',sort=False).cumcount().to_numpy()+1
        cumulative=pd.Series(points).groupby(local,sort=False).cumsum().to_numpy()
        cross=np.floor(cumulative/100)>np.floor((cumulative-points+1e-8)/100)
        reward=np.where(point_mode,cross,seq%businesses.rewardTarget.to_numpy()[cafe[local]]==0)
        red=purchase.loc[reward].copy(); red['kind']=np.where(point_mode[reward],'REDEMPTION','REDEEM'); red['purchaseAmount']=np.nan
        red['pointsDelta']=np.where(point_mode[reward],-100.,np.nan)
        # Reviews: one per customer, at a historical visit, and optional feedback event.
        historical=np.flatnonzero(days<=0); historical=historical[~pd.Series(local[historical]).duplicated().to_numpy()]
        review_idx=historical[rng.random(len(historical))<.25]
        rev=purchase.iloc[review_idx].copy(); rev['source']='CustomerReview'; rev['kind']='REVIEW'; rev['purchaseAmount']=np.nan; rev['pointsDelta']=np.nan
        rev['rating']=np.clip(np.rint(4+quality[local[review_idx]]+rng.normal(0,.8,len(review_idx))),1,5)
        feedback_idx=historical[rng.random(len(historical))<.17]
        fb=purchase.iloc[feedback_idx].copy(); fb['source']='CustomerFeedback'; fb['kind']='FEEDBACK'; fb['purchaseAmount']=np.nan; fb['pointsDelta']=np.nan
        all_events=pd.concat([purchase,red,rev,fb],ignore_index=True)
        all_events['id']=np.arange(next_event,next_event+len(all_events)); next_event+=len(all_events)
        out=events/f'part-{part:05}.csv'; all_events[EVENT_COLUMNS].to_csv(out,index=False,float_format='%.2f')
        total+=out.stat().st_size; rows+=len(all_events); member_count+=n; part+=1
        if part%5==0 or total>=target_bytes: print(f'{total/1e9:.3f} GB | {rows:,} events | {member_count:,} customers',flush=True)
    manifest={'event_csv_bytes':total,'event_rows':rows,'customers':member_count,'businesses':n_business,'cutoff':str(CUTOFF.date()),'horizons':HORIZONS,'seed':seed,'synthetic':True,'schema_note':'Flattened export of selected BeLoyal entities; identifiers are synthetic integers; no personal data.'}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)); return manifest
