#!/usr/bin/env python3
"""Targeted diagnostics requested by the third independent review."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import analysis_reviewer_revision as core

OUT=HERE/'generated_revision'; source=pd.read_csv(core.SOURCE)
data,events=core.make_data(source,2.0,core.DEFINITIONS['sensitive'])

sets={
 'visual_no_motion':['sharpness','feature_count','inlier_ratio','tracking_state','brightness'],
 'visual_no_motion_disturbance':['sharpness','feature_count','inlier_ratio','tracking_state','brightness','predicted_disturbance'],
 'visual_context':core.FEATURES['visual_context'],
 'visual_context_disturbance':core.FEATURES['visual_context_disturbance'],
}
rows=[]
for condition in ['all']+sorted(data.condition.unique()):
    d=data if condition=='all' else data[data.condition==condition].reset_index(drop=True)
    for name,fs in sets.items():
        p=core.grouped_predictions(d,fs)
        rows.append(dict(condition=condition,model=name,n=len(d),runs=d.run_name.nunique(),
                         positive_rate=d.label_onset.mean(),**core.scores(d.label_onset,p)))
pd.DataFrame(rows).to_csv(OUT/'within_surface_and_motion_ablation.csv',index=False)

# Location of each event as a fraction of its own run duration.
run_bounds=source.groupby('run_name').t_sec.agg(['min','max'])
loc=[]
for r in events.itertuples():
    b=run_bounds.loc[r.run_name]; f=(r.event_time-b['min'])/(b['max']-b['min'])
    loc.append(dict(run_name=r.run_name,condition=r.condition,speed_mps=r.speed_mps,
                    event_time=r.event_time,elapsed_fraction=f,quartile=min(int(f*4)+1,4)))
loc=pd.DataFrame(loc);loc.to_csv(OUT/'event_route_phase.csv',index=False)
loc.groupby(['condition','quartile']).size().rename('events').reset_index().to_csv(OUT/'event_route_quartiles.csv',index=False)

# Add event-alarm precision and false warnings per detected event to the existing curve.
alarm=pd.read_csv(OUT/'alarm_curve_summary.csv')
alarm['event_alarm_precision']=alarm.hits/(alarm.hits+alarm.false_episodes)
alarm['false_warnings_per_detected_event']=alarm.false_episodes/alarm.hits
alarm.to_csv(OUT/'alarm_curve_summary.csv',index=False)

print(pd.DataFrame(rows).to_string(index=False,float_format=lambda x:f'{x:.4f}'))
print('\nRoute quartiles:')
print(loc.groupby(['condition','quartile']).size().unstack(fill_value=0).to_string())
print('\nAlarm curve:')
print(alarm.to_string(index=False))
