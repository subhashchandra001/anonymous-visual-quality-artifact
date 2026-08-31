#!/usr/bin/env python3
"""Reviewer-driven sustained-event analysis using only the frozen Section 17 table."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parent / "generated_revision/section17_causal_past_only.csv"
OUT = Path(__file__).resolve().parent / "generated_revision"
HORIZONS = (0.5, 1.0, 2.0)
DEFINITIONS = {
    "sensitive": (0.985, 250.0, 350.0),
    "moderate": (0.980, 225.0, 300.0),
    "severe": (0.970, 200.0, 250.0),
}
FEATURES = {
    "time_only": ["elapsed_fraction"],
    "disturbance_only": ["predicted_disturbance"],
    "visual_only": ["sharpness", "feature_count", "inlier_ratio", "tracking_state"],
    "visual_context": ["sharpness", "feature_count", "inlier_ratio", "tracking_state",
                       "brightness", "linear_speed", "angular_speed_proxy"],
    "visual_context_disturbance": ["sharpness", "feature_count", "inlier_ratio", "tracking_state",
                                   "brightness", "linear_speed", "angular_speed_proxy",
                                   "predicted_disturbance"],
    "disturbance_time": ["predicted_disturbance", "elapsed_fraction"],
}


def fit_logistic(x, y, l2=1.0):
    mean, std = x.mean(0), x.std(0)
    std[std == 0] = 1
    z = (x - mean) / std
    def obj(beta):
        p = expit(z @ beta[:-1] + beta[-1]); eps = 1e-12
        loss = -np.mean(y*np.log(p+eps)+(1-y)*np.log(1-p+eps)) + .5*l2*np.sum(beta[:-1]**2)/len(y)
        d = (p-y)/len(y)
        return loss, np.r_[z.T@d+l2*beta[:-1]/len(y), d.sum()]
    ans = minimize(obj, np.zeros(x.shape[1]+1), jac=True, method="L-BFGS-B")
    return mean, std, ans.x


def predict(x, model):
    mean, std, beta = model
    return expit(((x-mean)/std)@beta[:-1]+beta[-1])


def auc(y, p):
    y=np.asarray(y,int); p=np.asarray(p,float); np_, nn=y.sum(), len(y)-y.sum()
    if not np_ or not nn: return np.nan
    order=np.argsort(p,kind="mergesort"); sp=p[order]; rank=np.empty(len(p),float); a=0
    while a<len(p):
        b=a+1
        while b<len(p) and sp[b]==sp[a]: b+=1
        rank[order[a:b]]=(a+1+b)/2; a=b
    return (rank[y==1].sum()-np_*(np_+1)/2)/(np_*nn)


def ap(y,p):
    y=np.asarray(y,int); yy=y[np.argsort(-np.asarray(p),kind="mergesort")]; n=yy.sum()
    return np.nan if not n else float((np.cumsum(yy)/np.arange(1,len(yy)+1)*yy).sum()/n)


def scores(y,p):
    y=np.asarray(y,int); p=np.asarray(p,float); e=1e-12
    return dict(roc_auc=auc(y,p), pr_auc=ap(y,p), brier=np.mean((p-y)**2),
                log_loss=-np.mean(y*np.log(p+e)+(1-y)*np.log(1-p+e)))


def sustained_state(run, limits):
    """Trailing 0.25-s window must be >=70% degraded and span >=0.20 s."""
    eta, feat, sharp = limits; t=run.t_sec.to_numpy()
    raw=((run.inlier_ratio.to_numpy()<eta)|(run.feature_count.to_numpy()<feat)|
         (run.sharpness.to_numpy()<sharp)|(run.tracking_state.to_numpy()<.5))
    state=np.zeros(len(run),bool)
    for i in range(len(run)):
        j=np.searchsorted(t,t[i]-.25)
        state[i]=(t[i]-t[j]>=.20 and raw[j:i+1].mean()>=.70)
    return state


def make_data(source, horizon, limits):
    pieces=[]; events=[]
    for name,run in source.groupby("run_name",sort=True):
        run=run.sort_values("t_sec").reset_index(drop=True).copy(); t=run.t_sec.to_numpy()
        run["elapsed_fraction"]=(t-t[0])/max(t[-1]-t[0],1e-9)
        state=sustained_state(run,limits); onset=state & ~np.r_[False,state[:-1]]
        valid_onset=np.zeros(len(run),bool)
        for i in np.flatnonzero(onset):
            j=np.searchsorted(t,t[i]-.5)
            if t[i]-t[j]>=.4 and not state[j:i].any(): valid_onset[i]=True
        for i in np.flatnonzero(valid_onset):
            events.append(dict(run_name=name,event_time=t[i],condition=run.condition.iloc[0],
                               speed_mps=run.speed_mps.iloc[0]))
        keep=[]
        for i in range(len(run)):
            j=np.searchsorted(t,t[i]-.5)
            if t[i]-t[j]<.4 or state[j:i+1].any(): continue
            stop=np.searchsorted(t,t[i]+horizon,side="right")
            if stop<=i+1 or t[stop-1]<t[i]+.8*horizon: continue
            row=run.iloc[i].copy(); row["label_onset"]=int(valid_onset[i+1:stop].any())
            row["horizon_s"]=horizon; keep.append(row)
        if keep: pieces.append(pd.DataFrame(keep))
    return pd.concat(pieces,ignore_index=True),pd.DataFrame(events)


def grouped_predictions(data, features, group_col="run_name"):
    p=np.full(len(data),np.nan)
    for group in sorted(data[group_col].unique()):
        test=data[group_col]==group; train=~test; y=data.loc[train,"label_onset"].to_numpy(int)
        p[test]=predict(data.loc[test,features].to_numpy(float),fit_logistic(data.loc[train,features].to_numpy(float),y))
    return p


def evaluate_scheme(data, group_col, scheme, definition, horizon):
    rows=[]
    for model,features in FEATURES.items():
        p=grouped_predictions(data,features,group_col); m=scores(data.label_onset,p)
        rows.append(dict(definition=definition,horizon_s=horizon,scheme=scheme,model=model,
                         n=len(data),groups=data[group_col].nunique(),positive_rate=data.label_onset.mean(),**m))
    return rows


def paired_bootstrap(data, p0, p1, repetitions=20000):
    runs=sorted(data.run_name.unique()); diffs=[]
    for run in runs:
        q=data.run_name==run; y=data.loc[q,"label_onset"].to_numpy(int)
        diffs.append([auc(y,p1[q])-auc(y,p0[q]), ap(y,p1[q])-ap(y,p0[q]),
                      np.mean((p1[q]-y)**2)-np.mean((p0[q]-y)**2)])
    d=np.asarray(diffs); rng=np.random.default_rng(2027)
    boot=d[rng.integers(0,len(d),(repetitions,len(d)))].mean(1)
    return d, np.quantile(boot,[.025,.975],axis=0)


def main():
    OUT.mkdir(exist_ok=True); source=pd.read_csv(SOURCE); summary=[]; event_rows=[]; primary=None
    for definition,limits in DEFINITIONS.items():
        for horizon in HORIZONS:
            data,events=make_data(source,horizon,limits); data["surface_group"]=data.condition
            data["speed_group"]=data.speed_mps.astype(str)
            summary += evaluate_scheme(data,"run_name","leave_one_run_out",definition,horizon)
            if definition=="sensitive" and horizon==2.0:
                summary += evaluate_scheme(data,"speed_group","leave_one_speed_out",definition,horizon)
                summary += evaluate_scheme(data,"surface_group","leave_one_surface_out",definition,horizon)
                primary=(data,events)
            e=events.copy(); e["definition"]=definition; e["horizon_s"]=horizon; event_rows.append(e)
    result=pd.DataFrame(summary); result.to_csv(OUT/"model_results.csv",index=False)
    pd.concat(event_rows,ignore_index=True).drop_duplicates(["definition","run_name","event_time"]).to_csv(OUT/"event_manifest.csv",index=False)
    data,events=primary
    p0=grouped_predictions(data,FEATURES["visual_context"]); p1=grouped_predictions(data,FEATURES["visual_context_disturbance"])
    perrun,ci=paired_bootstrap(data,p0,p1)
    pd.DataFrame(perrun,columns=["roc_delta","pr_delta","brier_delta"],index=sorted(data.run_name.unique())).to_csv(OUT/"paired_run_deltas.csv")
    payload={"source_rows":len(source),"source_runs":source.run_name.nunique(),"primary_rows":len(data),
             "primary_positive_rate":data.label_onset.mean(),"primary_events":len(events),
             "bootstrap_ci":{"roc":ci[:,0].tolist(),"pr":ci[:,1].tolist(),"brier":ci[:,2].tolist()}}
    (OUT/"analysis_summary.json").write_text(json.dumps(payload,indent=2))
    print(result.to_string(index=False,float_format=lambda x:f"{x:.4f}")); print(json.dumps(payload,indent=2))

if __name__=="__main__": main()
