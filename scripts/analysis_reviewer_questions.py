#!/usr/bin/env python3
"""Additional analyses requested by the second reviewer report."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import analysis_reviewer_revision as core
OUT=HERE/"generated_revision"; RNG=np.random.default_rng(2027)

def state_param(run, limits, window, fraction):
    eta,feat,sharp=limits; t=run.t_sec.to_numpy()
    raw=((run.inlier_ratio.to_numpy()<eta)|(run.feature_count.to_numpy()<feat)|
         (run.sharpness.to_numpy()<sharp)|(run.tracking_state.to_numpy()<.5))
    s=np.zeros(len(run),bool)
    for i in range(len(run)):
        j=np.searchsorted(t,t[i]-window)
        s[i]=(t[i]-t[j]>=.8*window and raw[j:i+1].mean()>=fraction)
    return s

def make_param(source,horizon,window=.25,fraction=.70,history=.50):
    pieces=[];events=[]
    for name,run in source.groupby('run_name',sort=True):
        run=run.sort_values('t_sec').reset_index(drop=True).copy();t=run.t_sec.to_numpy()
        run['elapsed_fraction']=(t-t[0])/max(t[-1]-t[0],1e-9)
        state=state_param(run,core.DEFINITIONS['sensitive'],window,fraction)
        onset=state & ~np.r_[False,state[:-1]]; valid=np.zeros(len(run),bool)
        for i in np.flatnonzero(onset):
            j=np.searchsorted(t,t[i]-history)
            if t[i]-t[j]>=.8*history and not state[j:i].any(): valid[i]=1
        for i in np.flatnonzero(valid):
            events.append(dict(run_name=name,event_time=t[i],condition=run.condition.iloc[0],speed_mps=run.speed_mps.iloc[0]))
        rows=[]
        for i in range(len(run)):
            j=np.searchsorted(t,t[i]-history)
            if t[i]-t[j]<.8*history or state[j:i+1].any():continue
            k=np.searchsorted(t,t[i]+horizon,side='right')
            if k<=i+1 or t[k-1]<t[i]+.8*horizon:continue
            r=run.iloc[i].copy();r['label_onset']=int(valid[i+1:k].any());rows.append(r)
        if rows:pieces.append(pd.DataFrame(rows))
    return pd.concat(pieces,ignore_index=True),pd.DataFrame(events)

def alarm_evaluation(data,events,model_name,negative_quantile):
    fs=core.FEATURES[model_name]; runrows=[]; eventrows=[]
    for run in sorted(data.run_name.unique()):
        test=data.run_name==run;train=~test;y=data.loc[train,'label_onset'].to_numpy(int)
        model=core.fit_logistic(data.loc[train,fs].to_numpy(float),y)
        ptr=core.predict(data.loc[train,fs].to_numpy(float),model)
        threshold=np.quantile(ptr[y==0],negative_quantile)
        q=data.loc[test].sort_values('t_sec').copy();q['risk']=core.predict(q[fs].to_numpy(float),model)
        q['alarm']=q.risk>=threshold
        false_times=q.loc[q.alarm & q.label_onset.eq(0),'t_sec'].to_numpy()
        false_episodes=sum(i==0 or false_times[i]-false_times[i-1]>1 for i in range(len(false_times)))
        dt=np.median(np.diff(q.t_sec)); neg_min=q.label_onset.eq(0).sum()*dt/60
        er=events[events.run_name==run];hits=0;leads=[]
        for et in er.event_time:
            w=q[(q.t_sec>=et-2)&(q.t_sec<et)&q.alarm]
            hit=len(w)>0; hits+=hit
            lead=float(et-w.t_sec.min()) if hit else np.nan
            if hit:leads.append(lead)
            eventrows.append(dict(model=model_name,quantile=negative_quantile,run_name=run,
                                  event_time=et,hit=int(hit),lead_s=lead))
        runrows.append(dict(model=model_name,quantile=negative_quantile,run_name=run,
                            events=len(er),hits=hits,false_episodes=false_episodes,
                            negative_minutes=neg_min,median_lead_s=np.median(leads) if leads else np.nan))
    return pd.DataFrame(runrows),pd.DataFrame(eventrows)

def bootstrap_operational(runs,events,B=20000):
    names=runs.run_name.to_numpy(); vals=[]
    stat=runs.set_index('run_name')[['events','hits','false_episodes','negative_minutes']]
    leads={x:events.loc[(events.run_name==x)&events.hit.eq(1),'lead_s'].to_numpy() for x in names}
    for _ in range(B):
        chosen=RNG.choice(names,len(names),replace=True)
        rr=stat.loc[chosen].sum(); ll=np.concatenate([leads[x] for x in chosen])
        vals.append((rr.hits/rr.events,rr.false_episodes/rr.negative_minutes,np.median(ll)))
    return np.quantile(vals,[.025,.975],axis=0)

def main():
    source=pd.read_csv(core.SOURCE);primary,events=core.make_data(source,2,core.DEFINITIONS['sensitive'])
    counts=events.groupby(['condition','speed_mps']).size().rename('events').reset_index()
    counts.to_csv(OUT/'event_counts_by_condition_speed.csv',index=False)
    sens=[]
    for window in [.20,.25,.35]:
      for fraction in [.60,.70,.80]:
       for history in [.40,.50,.75]:
        d,e=make_param(source,2,window,fraction,history)
        p0=core.grouped_predictions(d,core.FEATURES['visual_context']);p1=core.grouped_predictions(d,core.FEATURES['visual_context_disturbance'])
        sens.append(dict(window_s=window,fraction=fraction,history_s=history,events=len(e),n=len(d),positive_rate=d.label_onset.mean(),
                         baseline_auc=core.auc(d.label_onset,p0),fused_auc=core.auc(d.label_onset,p1),auc_gain=core.auc(d.label_onset,p1)-core.auc(d.label_onset,p0)))
    pd.DataFrame(sens).to_csv(OUT/'persistence_sensitivity.csv',index=False)
    curves=[];cis=[]
    for model in ['visual_context','visual_context_disturbance']:
      for q in [.90,.95,.975,.99]:
        rr,ee=alarm_evaluation(primary,events,model,q); curves.append(rr);ci=bootstrap_operational(rr,ee)
        cis.append(dict(model=model,negative_quantile=q,recall_lo=ci[0,0],recall_hi=ci[1,0],false_rate_lo=ci[0,1],false_rate_hi=ci[1,1],lead_lo=ci[0,2],lead_hi=ci[1,2]))
    runs=pd.concat(curves);runs.to_csv(OUT/'alarm_curve_per_run.csv',index=False)
    pd.DataFrame(cis).to_csv(OUT/'alarm_curve_ci.csv',index=False)
    summary=runs.groupby(['model','quantile']).agg(events=('events','sum'),hits=('hits','sum'),false_episodes=('false_episodes','sum'),negative_minutes=('negative_minutes','sum')).reset_index()
    summary['event_recall']=summary.hits/summary.events;summary['false_episodes_per_negative_min']=summary.false_episodes/summary.negative_minutes
    summary.to_csv(OUT/'alarm_curve_summary.csv',index=False)
    print(counts.to_string(index=False));print(summary.to_string(index=False));print(pd.DataFrame(sens).groupby(['window_s','fraction']).auc_gain.agg(['min','max']).to_string())

if __name__=='__main__':main()
