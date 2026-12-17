"""Crossed compliance-contrast and certified relative output tolerance experiment."""
import json,math,os,platform,sys,hashlib,csv,subprocess,time
from pathlib import Path
from types import SimpleNamespace
from statistics import median
import numpy as np
import scipy
from scipy.sparse.linalg import splu
from kernels import HierarchicalP3FEM,NestedBubbleFEM,armijo
from reproduce_nonlinear import run
root=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
out.mkdir(parents=True,exist_ok=True)
threads=('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS')
assert platform.machine()=='arm64' and all(os.environ.get(k)=='1' for k in threads)
src=root/'data/inputs/twin_192_1.npz'
contrasts=(5,15,50)
epsilons=(1e-3,1e-4)
arms=('Schur','Chord','Block')
reps=5
reference_rtol=2e-11
cfg=dict(contrasts=contrasts,tolerances=epsilons,methods=arms,repeats=reps,ntheta=192,DOFs=19549,lambda_multiplier=1,
         qout_frozen=True,reference_rtol=reference_rtol,preconditioned_inner_tol=.10,coarse_Newton_steps=2,
         coarse_start="zero",armijo_sigma=1e-4,armijo_factor=.5,max_outer=100,max_pcg=600,
         assembly_quadrature="8 x 8 Gauss-Duffy",cpu=subprocess.check_output(['/usr/sbin/sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),macos=platform.mac_ver()[0],
         python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,arch=platform.machine(),
         backend="SciPy splu (SuperLU)",threads={k:os.environ[k] for k in threads},
         source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
         note="Cyclic method order. Phase geometry, outward compliance, observation mask and nominal cubic coefficient unchanged. Reference solves and offline checks untimed.")
with (out/'protocol.json').open('x') as h: json.dump(cfg,h,indent=2)
def save(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
def assemble(chi):
    with np.load(src,allow_pickle=False) as z:
        p=z['p'].copy();p[3]=chi
        tri=z['tri'];idx=z['p3_dofs'][:,:6];v=z['points'];phase=z['phase']
        model=SimpleNamespace(q=p[5]*np.where(phase<0,1.,1./chi),p=p,kappa=.3,xy=v,
             tri=tri,p1=SimpleNamespace(xy=v,tri=tri[:,:3]),index=idx,numfree=int(idx.max()+1))
        F=HierarchicalP3FEM(model,nq=8)
        P=NestedBubbleFEM(model,nq=8,nmodes=0)
        assert F.ndof==19549 and np.array_equal(F.dofs,z['p3_dofs'])
        assert np.isclose(max(F.q)/min(F.q),chi)
        return F,P,z['band'],z['x_reference']
def reference(F,band,chi,x_archive):
    x=np.zeros(F.ndof)
    _,r0,K0=F.evaluate(x,True)
    zero=splu(K0.tocsc()); norm0=np.linalg.norm(r0)
    assert norm0>0
    for k in range(51):
        E,r,K=F.evaluate(x,True)
        residual=float(np.linalg.norm(r)/norm0)
        if residual<=reference_rtol:break
        d=splu(K.tocsc()).solve(r)
        a,_=armijo(F,x,d,E,float(r@d));x=x-a*d
    else:raise RuntimeError('independent reference failed')
    # The zero-state tangent is a global lower Hessian. This dual-norm radius encloses
    # the observation error of the computed reference in the exact discrete model.
    rad=float(math.sqrt(max(float(r@zero.solve(r)),0.0)/F.qmin))
    R=float(F.stress_norm(x,band)); assert R>0 and rad/R<1e-8
    delta=float(F.stress_norm(x_archive-x,band)/R) if chi==15 else None
    if chi==15: assert delta<1e-8
    np.savez_compressed(out/f'reference_chi{chi}.npz',x=x,relative_residual=residual,absolute_radius=rad,
      stress_norm=R,newton_steps=k,contrast=chi)
    info=dict(contrast=chi,newton_steps=k,residual=residual,reference_radius=rad,reference_norm=R,
       relative_radius=rad/R,relative_difference_to_archived_chi15=delta)
    print('REFERENCE',info,flush=True)
    return x,rad,info
rows=[]; reference_rows=[]
with (out/'runs.jsonl').open('x') as h:
    for ic,chi in enumerate(contrasts):
        F,P,band,x_archive=assemble(chi)
        ref,rad,rinfo=reference(F,band,chi,x_archive)
        reference_rows.append(rinfo);save(out/'references.csv',reference_rows)
        RR=rinfo['reference_norm']
        for it,eps in enumerate(epsilons):
            run.__globals__['EPS']=eps
            for j in range(reps):
                rot=(2*ic+it+j)%len(arms)
                for pos,m in enumerate(arms[rot:]+arms[:rot],1):
                    key=dict(contrast=chi,eps=eps,rep=j+1,position=pos,method=m)
                    try:
                        row,trace=run(F,P,band,ref,rad,m)
                        min_margin=min(float(z['B']-z['reference_enclosure_upper']) for z in trace)
                        assert min_margin>=-1e-10
                        upper=(row['final_relative_observed_error']*RR+rad)/(RR-rad)
                        assert upper<=eps and row['final_relative_B']<=eps
                        left=row['total_s']-sum(row[k] for k in ['prep_s','setup_s','residual_s','line_search_s','monitor_and_linear_s'])
                        assert left>=-1e-8
                        terminal_reference_upper=trace[-1]['reference_enclosure_upper']
                        line=dict(**key,status='pass',**row,states=len(trace),audited_relative_error_upper=upper,
                             terminal_effectivity=row['final_relative_B']/(terminal_reference_upper/RR),
                             min_state_margin=min_margin,other_cpu=left)
                    except (AssertionError,RuntimeError,ValueError) as error:
                        line=dict(**key,status='fail',error=repr(error));trace=[]
                    h.write(json.dumps(dict(run=line,trace=trace))+'\n');h.flush();rows.append(line)
                save(out/'runs.csv',rows)
                print('PAIR',chi,eps,j+1,len(rows),[(r['method'],r['status'],round(r.get('total_s',0.),4)) for r in rows[-3:]],flush=True)
groups=[]
for chi in contrasts:
 for eps in epsilons:
    g={m:[x for x in rows if x['contrast']==chi and x['eps']==eps and x['method']==m] for m in arms}
    for m,rr in g.items():
       ok=[x for x in rr if x['status']=='pass']
       record=dict(contrast=chi,eps=eps,method=m,passed=len(ok),scheduled=len(rr))
       if len(ok)==reps:
           for k in ('total_s','outer','pcg_total','terminal_effectivity','final_relative_B','audited_relative_error_upper'):
               record['median_'+k]=median(x[k] for x in ok)
           tt=[x['total_s'] for x in ok]
           record.update(min_cpu=min(tt),max_cpu=max(tt),worst_audited_error=max(x['audited_relative_error_upper'] for x in ok))
           if m!='Schur' and all(x['status']=='pass' for x in g['Schur']):
               vv=[100*(1-x['total_s']/y['total_s']) for x,y in zip(g['Schur'],rr)]
               record.update(schur_saving_pct=median(vv),schur_saving_min=min(vv),schur_saving_max=max(vv),schur_pair_wins=sum(x>0 for x in vv))
       groups.append(record)
save(out/'summary.csv',groups)
print('COMPLETED',len(rows),sum(x['status']=='pass' for x in rows), 'states',sum(x.get('states',0) for x in rows),flush=True)

