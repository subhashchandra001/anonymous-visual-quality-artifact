#!/usr/bin/env python3
"""Timing, refractory, run-balanced, and matching diagnostics."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import analysis_reviewer_revision as core
OUT=HERE/'generated_revision'; source=pd.read_csv(core.SOURCE)
data,events=core.make_data(source,2,core.DEFINITIONS['sensitive'])

# Sampling interval distribution and close-event counts.
dts=np.concatenate([np.diff(np.sort(g.t_sec.to_numpy())) for _,g in source.groupby('run_name')])
pd.DataFrame({'quantile':[0,.01,.05,.25,.5,.75,.95,.99,1],
              'interval_s':np.quantile(dts,[0,.01,.05,.25,.5,.75,.95,.99,1])}).to_csv(OUT/'sampling_interval_quantiles.csv',index=False)
gaps=[]
for _,g in events.groupby('run_name'):
    gaps.extend(np.diff(np.sort(g.event_time.to_numpy())))
gaps=np.asarray(gaps)
pd.DataFrame({'threshold_s':[.5,1,2], 'event_pairs_closer_than':[int((gaps<x).sum()) for x in [.5,1,2]],
              'fraction_of_consecutive_pairs':[float((gaps<x).mean()) for x in [.5,1,2]]}).to_csv(OUT/'close_event_pairs.csv',index=False)

def relabel_refractory(d,e,refractory):
    keep=[]
    for _,g in e.groupby('run_name'):
        last=-np.inf
        for row in g.sort_values('event_time').itertuples():
            if row.event_time-last>=refractory:keep.append((row.run_name,row.event_time));last=row.event_time
    k=pd.DataFrame(keep,columns=['run_name','event_time']); q=d.copy();y=np.zeros(len(q),int)
    for run,idx in q.groupby('run_name').groups.items():
        et=np.sort(k[k.run_name==run].event_time.to_numpy());t=q.loc[idx,'t_sec'].to_numpy()
        y[np.asarray(list(idx))]=[int(((et>x)&(et<=x+2)).any()) for x in t]
    q['label_onset']=y
    return q,k

refr=[]
for r in [0,.5,1,2]:
    d,e=relabel_refractory(data,events,r)
    for name in ['visual_context','visual_context_disturbance']:
        p=core.grouped_predictions(d,core.FEATURES[name]);refr.append(dict(refractory_s=r,events=len(e),model=name,positive_rate=d.label_onset.mean(),**core.scores(d.label_onset,p)))
pd.DataFrame(refr).to_csv(OUT/'refractory_sensitivity.csv',index=False)

def fit_weighted(x,y,w,l2=1.0):
    mean=np.average(x,axis=0,weights=w);std=np.sqrt(np.average((x-mean)**2,axis=0,weights=w));std[std==0]=1;z=(x-mean)/std;w=w/w.mean()
    def obj(b):
        p=expit(z@b[:-1]+b[-1]);eps=1e-12;d=w*(p-y)/len(y)
        return -np.mean(w*(y*np.log(p+eps)+(1-y)*np.log(1-p+eps)))+.5*l2*np.sum(b[:-1]**2)/len(y),np.r_[z.T@d+l2*b[:-1]/len(y),d.sum()]
    ans=minimize(obj,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B');return mean,std,ans.x

def run_balanced_cv(d,fs):
    p=np.full(len(d),np.nan)
    for run in sorted(d.run_name.unique()):
        test=d.run_name==run;tr=d.loc[~test].copy();counts=tr.run_name.value_counts();w=tr.run_name.map(lambda x:1/counts[x]).to_numpy();w*=len(w)/w.sum();y=tr.label_onset.to_numpy(int)
        m=fit_weighted(tr[fs].to_numpy(float),y,w);p[test]=core.predict(d.loc[test,fs].to_numpy(float),m)
    return p
rb=[]
for name in ['visual_context','visual_context_disturbance']:
    p=run_balanced_cv(data,core.FEATURES[name]);rb.append(dict(model=name,**core.scores(data.label_onset,p)))
pd.DataFrame(rb).to_csv(OUT/'run_balanced_results.csv',index=False)

# Reconstruct risk traces for simple disturbance-only and compare greedy with maximum matching.
def episodes(times,merge=1):
    if not len(times):return np.array([])
    out=[times[0]];prev=times[0]
    for t in times[1:]:
        if t-prev>merge:out.append(t)
        prev=t
    return np.asarray(out)
match=[]
for name in ['disturbance_only','visual_context','visual_context_disturbance']:
  fs=core.FEATURES[name]
  for qtile in [.95,.99]:
    for run in sorted(data.run_name.unique()):
      test=data.run_name==run;train=~test;y=data.loc[train,'label_onset'].to_numpy(int);m=core.fit_logistic(data.loc[train,fs].to_numpy(float),y);ptr=core.predict(data.loc[train,fs].to_numpy(float),m);th=np.quantile(ptr[y==0],qtile)
      d=data.loc[test].sort_values('t_sec');a=episodes(d.loc[core.predict(d[fs].to_numpy(float),m)>=th,'t_sec'].to_numpy());e=np.sort(events[events.run_name==run].event_time.to_numpy())
      used=np.zeros(len(e),bool);greedy=0
      for x in a:
        ix=np.where((~used)&(e>x)&(e<=x+2))[0]
        if len(ix):used[ix[0]]=1;greedy+=1
      graph=csr_matrix((e[None,:]>a[:,None])&(e[None,:]<=a[:,None]+2)) if len(a) and len(e) else csr_matrix((len(a),len(e)))
      optimal=int((maximum_bipartite_matching(graph,perm_type='column')>=0).sum()) if graph.shape[0] and graph.shape[1] else 0
      match.append(dict(model=name,quantile=qtile,run_name=run,alarms=len(a),events=len(e),greedy_hits=greedy,optimal_hits=optimal))
pd.DataFrame(match).to_csv(OUT/'matching_and_simple_baseline.csv',index=False)

print(pd.read_csv(OUT/'sampling_interval_quantiles.csv').to_string(index=False))
print(pd.read_csv(OUT/'close_event_pairs.csv').to_string(index=False))
print(pd.DataFrame(refr).to_string(index=False))
print(pd.DataFrame(rb).to_string(index=False))
print(pd.DataFrame(match).groupby(['model','quantile'])[['alarms','events','greedy_hits','optimal_hits']].sum().to_string())
