"""Compare stopping policies on one common Schur sequence, no adaptive changes to direction."""
import itertools,json,time
import numpy as np
import compare_depths as c
import extended as e
import optimized as o
import run_pilot as fe

LEVELS=(('work',40,1,False),('fineB',160,4,True))
PAIRS=((.75,1.25),(.98,1.),(1.,1.02),(1.,1.))
DEPTH=sorted(set(itertools.chain.from_iterable(PAIRS)))
RTH=(1e-3,1e-6,1e-8)
GTH=5e-3
PAIR_WIDTH=.005
LIMIT=14
REGIONS=('centre','shoulder')
def step_series(d,scale):
    o.REGION='centre'
    s=o.LinearOnly('Schur',d,scale)
    _,n,nv,flip=scale
    v,t=c.section(d,n,nv,flip)[:2]
    observers={reg:e.obs(v,t,s.F,reg) for reg in REGIONS}
    rows=[]
    cumulative_steps=0; direction_s=0.
    for k in range(LIMIT+1):
        tt=time.perf_counter()
        r=s.b-s.mv(s.x)
        rr=float(np.linalg.norm(r)/np.linalg.norm(s.b))
        rt=time.perf_counter()-tt
        tt=time.perf_counter()
        if np.any(r) and rr>3e-12:
            dz,upper,m=s.S.solve(r)
            cumulative_this=m['iterations']
        else:
            S=s.S; za=S.lu_a.solve(r[:S.na]); di=r[S.na:]-S.C.T@za
            upper=S.c0*(r[:S.na]@za+di@S.lu_L.solve(di)); dz=None;cumulative_this=0
        solve_s=time.perf_counter()-tt
        tt=time.perf_counter()
        gB=np.sqrt(max(upper,0)/s.F.qmin)
        q0=s.F.stress_norm(s.x,np.ones(s.F.weights.shape,bool))
        global_relative=float(gB/(q0-gB)) if q0>gB else None
        gt=time.perf_counter()-tt
        row=dict(k=k,global_relative=global_relative,relative_residual=rr,
                 setup_s=s.setup,direction_s=direction_s,residual_check_s=rt,shared_linear_check_s=solve_s,
                 global_output_check_s=gt,pcg_completed=cumulative_steps)
        for region,(norm,area) in observers.items():
            tt=time.perf_counter()
            lo,hi=e.certificate(s.x,r,upper,s.b,s.F,norm,area)
            v=float(c.TORQUE*c.ST*norm(s.x)/(c.SC*(s.b@s.x)))
            assert np.isfinite([lo,hi,v]).all()
            row[region]=[v,lo,hi,time.perf_counter()-tt]
        rows.append(row)
        if dz is None:break
        s.x+=dz
        direction_s+=solve_s+rt
        cumulative_steps+=cumulative_this
    return rows
def replay(a,b,rule,region,truth):
    for i in range(max(len(a),len(b))):
        x,y=a[min(i,len(a)-1)],b[min(i,len(b)-1)]
        qa,la,ha,_=x[region];qb,lb,hb,_=y[region]
        lo,hi=lb-ha,hb-la; d=qb-qa
        assert lo-1e-8<=truth<=hi+1e-8
        if rule=='global':
            ok=all(p['global_relative'] is not None and p['global_relative']<=GTH for p in (x,y))
        elif rule=='local':
            ok=bool(lo>0 or hi<0 or hi-lo<=PAIR_WIDTH)
        else:
            ok=max(x['relative_residual'],y['relative_residual'])<=float(rule)
        if ok:
            return dict(update_round=i,updates=x['k']+y['k'],pcg_completed=x['pcg_completed']+y['pcg_completed'],
                 computed_delta=d,reference_delta=truth,absolute_delta_error=abs(d-truth),lo=lo,hi=hi,
                 raw_sign=('positive' if d>1e-10 else ('negative' if d< -1e-10 else 'zero')),
                 certified_sign=('positive' if lo>0 else ('negative' if hi<0 else 'unresolved')),
                 work_s=x['direction_s']+y['direction_s'],
                 local_check_s=x[region][3]+y[region][3],residual_check_s=x['residual_check_s']+y['residual_check_s'])
    raise RuntimeError('rule not reached')
def main():
    if (fe.OUT/'linear_history.json').exists():raise FileExistsError(fe.OUT)
    traces={}; out=[]
    for sc in LEVELS:
        truth={d:e.baseline(d,c.RATIO,sc) for d in DEPTH}
        history={d:step_series(d,sc) for d in DEPTH}
        traces[sc[0]]=history
        for reg in REGIONS:
            for da,db in PAIRS:
                goal=truth[db][reg+'_MPa']-truth[da][reg+'_MPa']
                for rule in (*RTH,'global','local'):
                    z=replay(history[da],history[db],rule,reg,goal)
                    out.append(dict(mesh=sc[0],dofs=truth[da]['dofs'],region=reg,da=da,db=db,rule=rule,**z))
        print('complete',sc[0],len(out),'comparisons',flush=True)
    (fe.OUT/'linear_history.json').write_text(json.dumps(traces,indent=2))
    fe.save_csv('linear_stop_comparison.csv',out)
if __name__=='__main__':main()
