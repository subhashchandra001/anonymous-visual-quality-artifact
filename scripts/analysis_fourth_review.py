#!/usr/bin/env python3
"""Event weighting, one-to-one alarm matching, and remaining reviewer diagnostics."""
from pathlib import Path
import hashlib, sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import analysis_reviewer_revision as core
OUT=HERE/'generated_revision'; RNG=np.random.default_rng(2027)
source=pd.read_csv(core.SOURCE); data,events=core.make_data(source,2,core.DEFINITIONS['sensitive'])

def fit_weighted(x,y,w,l2=1.0):
    mean=np.average(x,axis=0,weights=w); std=np.sqrt(np.average((x-mean)**2,axis=0,weights=w));std[std==0]=1
    z=(x-mean)/std; w=w/w.mean()
    def obj(beta):
        p=expit(z@beta[:-1]+beta[-1]);eps=1e-12
        loss=-np.mean(w*(y*np.log(p+eps)+(1-y)*np.log(1-p+eps)))+.5*l2*np.sum(beta[:-1]**2)/len(y)
        d=w*(p-y)/len(y)
        return loss,np.r_[z.T@d+l2*beta[:-1]/len(y),d.sum()]
    ans=minimize(obj,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B')
    return mean,std,ans.x

def event_weights(d,e):
    w=np.ones(len(d)); ids=np.full(len(d),-1); eid=0
    for run,gidx in d.groupby('run_name').groups.items():
        et=np.sort(e[e.run_name==run].event_time.to_numpy())
        for idx in gidx:
            if not d.loc[idx,'label_onset']:continue
            t=d.loc[idx,'t_sec']; future=et[(et>t)&(et<=t+2)]
            if len(future): ids[idx]=eid+np.where(et==future[0])[0][0]
        eid+=len(et)
    valid=ids>=0; counts=pd.Series(ids[valid]).value_counts(); target=counts.mean()
    for k,n in counts.items():w[ids==k]=target/n
    return w

def weighted_cv(d,e,features):
    p=np.full(len(d),np.nan); coefs=[]
    for run in sorted(d.run_name.unique()):
        test=d.run_name==run;train=~test; tr=d.loc[train].reset_index(drop=True)
        et=e[e.run_name!=run];w=event_weights(tr,et);y=tr.label_onset.to_numpy(int)
        m=fit_weighted(tr[features].to_numpy(float),y,w);p[test]=core.predict(d.loc[test,features].to_numpy(float),m)
        coefs.append(dict(held_out_run=run,**{f:m[2][i] for i,f in enumerate(features)}))
    return p,pd.DataFrame(coefs)

# Event-balanced versus ordinary training.
bal=[]
for name in ['visual_context','visual_context_disturbance']:
    fs=core.FEATURES[name]; p,coef=weighted_cv(data,events,fs);coef.to_csv(OUT/f'coefficients_{name}.csv',index=False)
    bal.append(dict(model=name,weighting='event_balanced',**core.scores(data.label_onset,p)))
    po=core.grouped_predictions(data,fs);bal.append(dict(model=name,weighting='sample_equal',**core.scores(data.label_onset,po)))
pd.DataFrame(bal).to_csv(OUT/'event_balanced_results.csv',index=False)

# Within each nominal speed, leave one run out.
speed=[]
for v in sorted(data.speed_mps.unique()):
    d=data[data.speed_mps==v].reset_index(drop=True)
    for name in ['visual_context','visual_context_disturbance']:
        p=core.grouped_predictions(d,core.FEATURES[name]);speed.append(dict(speed_mps=v,model=name,runs=d.run_name.nunique(),**core.scores(d.label_onset,p)))
pd.DataFrame(speed).to_csv(OUT/'within_speed_results.csv',index=False)

def alarm_episodes(times,merge):
    if not len(times):return np.array([])
    out=[times[0]]; previous=times[0]
    for t in times[1:]:
        if t-previous>merge:out.append(t)
        previous=t
    return np.asarray(out)

def one_to_one(model_name,q,merge):
    fs=core.FEATURES[model_name]; rows=[]
    for run in sorted(data.run_name.unique()):
        test=data.run_name==run;train=~test;y=data.loc[train,'label_onset'].to_numpy(int)
        m=core.fit_logistic(data.loc[train,fs].to_numpy(float),y);pt=core.predict(data.loc[train,fs].to_numpy(float),m);th=np.quantile(pt[y==0],q)
        d=data.loc[test].sort_values('t_sec').copy();d['p']=core.predict(d[fs].to_numpy(float),m)
        alarms=alarm_episodes(d.loc[d.p>=th,'t_sec'].to_numpy(),merge); ev=np.sort(events[events.run_name==run].event_time.to_numpy()); used=np.zeros(len(ev),bool);hits=0;leads=[];false=0
        for a in alarms:
            possible=np.where((~used)&(ev>a)&(ev<=a+2))[0]
            if len(possible):
                j=possible[0];used[j]=1;hits+=1;leads.append(ev[j]-a)
            else:false+=1
        rows.append(dict(model=model_name,quantile=q,merge_s=merge,run_name=run,events=len(ev),hits=hits,false_alarms=false,alarms=len(alarms),lead_values=';'.join(map(str,leads))))
    return pd.DataFrame(rows)

ops=[]
for merge in [.5,1.0,2.0]:
 for name in ['visual_context','visual_context_disturbance']:
  for q in [.95,.99]:ops.append(one_to_one(name,q,merge))
ops=pd.concat(ops,ignore_index=True);ops.to_csv(OUT/'one_to_one_alarm_per_run.csv',index=False)
summ=[]
for key,g in ops.groupby(['model','quantile','merge_s']):
    hits=g.hits.sum();false=g.false_alarms.sum();summ.append(dict(model=key[0],quantile=key[1],merge_s=key[2],events=g.events.sum(),hits=hits,false_alarms=false,event_recall=hits/g.events.sum(),alarm_precision=hits/(hits+false),false_per_detected=false/max(hits,1)))
pd.DataFrame(summ).to_csv(OUT/'one_to_one_alarm_summary.csv',index=False)

# Paired run-bootstrap CI for fused-minus-baseline operational differences at q=.95, merge=1 s.
a=ops[np.isclose(ops['quantile'].astype(float),.95)&np.isclose(ops['merge_s'].astype(float),1.0)].copy();b=a[a.model=='visual_context'].set_index('run_name');f=a[a.model=='visual_context_disturbance'].set_index('run_name');names=b.index.to_numpy();vals=[]
for _ in range(20000):
    ix=RNG.integers(0,len(names),len(names)); bb=b.iloc[ix][['events','hits','false_alarms']].sum();ff=f.iloc[ix][['events','hits','false_alarms']].sum()
    vals.append((ff['hits']/ff['events']-bb['hits']/bb['events'],ff['hits']/(ff['hits']+ff['false_alarms'])-bb['hits']/(bb['hits']+bb['false_alarms'])))
pd.DataFrame({'metric':['event_recall_delta','alarm_precision_delta'],'lo':np.quantile(vals,.025,axis=0),'hi':np.quantile(vals,.975,axis=0)}).to_csv(OUT/'paired_operational_ci.csv',index=False)

print(pd.DataFrame(bal).to_string(index=False));print(pd.DataFrame(speed).to_string(index=False));print(pd.DataFrame(summ).to_string(index=False));print(pd.read_csv(OUT/'paired_operational_ci.csv').to_string(index=False))
