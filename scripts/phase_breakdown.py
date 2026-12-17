"""Regroup and check stored total CPU, with no benchmark rerun."""
from pathlib import Path
import argparse,csv
from statistics import median
a=argparse.ArgumentParser(); a.add_argument('reproduction',type=Path);a.add_argument('out',type=Path); q=a.parse_args()
data=q.reproduction/'data'/'recorded'
def read(f):
    with f.open() as h:return list(csv.DictReader(h))
def write(f, rows):
    with f.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
phase=read(data/'phases.csv');pair=read(data/'paired.csv')
key=lambda x:tuple(x[k] for k in ['kind','n','lamfactor','rep','method'])
P={key(x):x for x in pair}
assert len(phase)==len(P)==200
arms=('Schur','Chord','Block')
cases=[(('Twin','384','1'),'Twin, 39,133, nominal'),(('Single','64','4'),'Single, 36,481, strong')]
runs=[];summary=[]
for selector,name in cases:
 for m in arms:
    sample=sorted([x for x in phase if key(x)[:3]==selector and x['method']==m],key=key)
    assert len(sample)==5
    for x in sample:
        z=P[key(x)]
        assert z['status']=='pass' and float(z['final_relative_B'])<=1e-4
        r=dict(case=name,method=m,repeat=int(x['rep']),
          prep_setup=float(x['prep'])+float(x['setup']),
          nonlinear=float(x['assembly'])+float(x['armijo']),
          linear_certificate=float(x['solve_cert']),other=float(x['remaining_overhead']),total=float(z['total_s']))
        assert abs(sum(r[k] for k in ('prep_setup','nonlinear','linear_certificate','other'))-r['total'])<1e-9
        r.update(outer=int(z['outer']),pcg_total=int(z['pcg_total']))
        runs.append(r)
    rr=runs[-5:]
    summary.append(dict(case=name,method=m,**{k:median(r[k] for r in rr)
         for k in ['prep_setup','nonlinear','linear_certificate','other','total','outer','pcg_total']}))
q.out.mkdir(parents=True,exist_ok=True)
write(q.out/'phase_selected_runs.csv',runs)
write(q.out/'phase_summary.csv',summary)

