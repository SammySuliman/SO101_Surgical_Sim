"""Measure final-command timing requirements; no hardware or Isaac imports."""
import argparse,csv,json
from collections import defaultdict
import numpy as np

def audit(path,vmax=.25,amax=.5):
    groups=defaultdict(list)
    with open(path,newline='') as f:
        for row in csv.DictReader(f):groups[(row['env'],row['episode'],row['path'])].append(row)
    report=[]
    for key,rows in groups.items():
        t=np.array([float(x['time_s']) for x in rows]);q=np.array([[float(x[f'qcmd{j}']) for j in range(5)] for x in rows])
        if len(t)<3 or not np.isfinite(q).all() or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
            raise ValueError(f'Invalid samples or time order in {key}')
        dt=np.diff(t);v=np.diff(q,axis=0)/dt[:,None]
        acc=np.diff(v,axis=0)/((dt[1:]+dt[:-1])/2)[:,None]
        # Timing-only estimate on the raw model branch; ignores approach and motor wrap boundaries.
        factor=max(1.,float(np.max(np.abs(v))/vmax),float(np.sqrt(np.max(np.abs(acc))/amax)))
        report.append(dict(episode=list(key),samples=len(t),peak_target_rad_s=np.max(np.abs(v),axis=0).tolist(),
                           peak_target_rad_s2=np.max(np.abs(acc),axis=0).tolist(),
                           minimum_uniform_time_factor=factor,original_sample_span_s=float(t[-1]-t[0]),
                           scope='Timing estimate only. Does not resolve wrist encoder seams or validate geometry.'))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('csv');a=p.parse_args()
    print(json.dumps(audit(a.csv),indent=2,allow_nan=False))
