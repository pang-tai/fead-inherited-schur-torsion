import os,sys,csv,json,inspect,platform,subprocess,ast
from pathlib import Path
from collections import defaultdict
from statistics import median
import numpy as np,scipy
import comparison_solver as b
from recurrence_solver import RecurrenceSchur
import types
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent.parent
D=Path(os.environ.get('FEAD_OUTPUT',ROOT/'new_results')); D.mkdir(parents=True,exist_ok=True)
SRC=ROOT/'data/inputs'
EPS=1e-4
s=inspect.getsource(b.run)
def sub(a,c):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,c)
s=s.replace("('Schur','Block')","('Schur','SchurOld','Block')")
# second occurrence is in the iteration loop.
s=s.replace("('Schur','Block')","('Schur','SchurOld','Block')")
sub("(CertifiedBlockSchur if method=='Schur' else FullSpacePCG)","({'Schur':RecurrenceSchur,'SchurOld':CertifiedBlockSchur,'Block':FullSpacePCG}[method])")
sub("clk=time.process_time","clk=time.process_time; wall=time.perf_counter(); assembly=0.; ls=0.")
sub("if method!='NewtonCurrent':e,r=F.evaluate(x,False)","if method!='NewtonCurrent':\n            ta=clk();e,r=F.evaluate(x,False);assembly+=clk()-ta")
sub("        tj=clk()\n","        tj=clk();stats={}\n")
sub("hist.append(dict(k=i,B=B,relative_B=cert,pcg=inner))","hist.append(dict(k=i,B=B,relative_B=cert,pcg=inner,residual_norm=float(np.linalg.norm(r)),**{k:stats[k] for k in ('backsolves','explicit_checks','restarts') if k in stats}))")
sub("a,b=armijo(F,x,d,e,float(d@r));","tl=clk();a,b=armijo(F,x,d,e,float(d@r));ls+=clk()-tl;")
sub("fine=clk()-t","fine=clk()-t; wall=time.perf_counter()-wall")
sub("point['relative_observed_error']=error/Sref","point['relative_observed_error']=error/Sref; point['reference_enclosure_upper']=error+ref_bound")
sub("return dict(prep_s=prep,","return dict(wall_s=wall,residual_s=assembly,line_search_s=ls,pcg_total=sum(h['pcg'] for h in hist),prep_s=prep,")
# Count old-code A triangular solves from its fixed per-PCG-loop structure.
sub("        states.append","        if method=='SchurOld':hist[-1]['backsolves']=3*(inner+1) if np.any(r) else 0\n        states.append")
gl={**vars(b),'RecurrenceSchur':RecurrenceSchur}
exec(s,gl); run=gl['run']
from kernels import HierarchicalP3FEM, NestedBubbleFEM
refrows={(int(r['ntheta']),int(r['lamfactor'])):float(r['reference_radius']) for r in csv.DictReader((SRC/'twin_summary.csv').open())}
t=types.SimpleNamespace(**vars(b))
def load(n,factor):
    with np.load(SRC/f"twin_{n}_{factor}.npz") as z:
        p=z['p']; tri=z['tri'];idx=z['p3_dofs'][:,:6];v=z['points']
        M=SimpleNamespace(q=p[5]*np.where(z['phase']<0,1,1/p[3]),p=p,kappa=.3,xy=v,
                tri=tri,p1=SimpleNamespace(xy=v,tri=tri[:,:3]),index=idx,numfree=int(idx.max()+1))
        F=HierarchicalP3FEM(M,nq=8);P=NestedBubbleFEM(M,nq=8,nmodes=0)
        assert np.array_equal(F.dofs,z['p3_dofs'])
        return F,P,z['band'],z['x_reference'],refrows[n,factor]
def domain(n, p):
    grid=np.linspace(-1.,1.,n+1)
    X,Y=np.meshgrid(grid,grid)
    xy=np.c_[X.ravel(),Y.ravel()]
    ll=np.arange((n+1)**2).reshape(n+1,n+1)[:-1,:-1].ravel()
    lr=ll+1; ul=ll+n+1; ur=ul+1
    base=np.vstack([np.c_[ll,lr,ur],np.c_[ll,ur,ul]])
    E=np.stack([base[:,[0,1]],base[:,[1,2]],base[:,[2,0]]],axis=1)
    edges,ii=np.unique(np.sort(E.reshape(-1,2),axis=1),axis=0,return_inverse=True)
    tri=np.c_[base,len(xy)+ii.reshape(-1,3)]
    pts=np.vstack((xy,xy[edges].mean(axis=1)))
    boundary=np.any(np.abs(pts)==1,axis=1)
    ids=np.full(len(pts),-1,dtype=int)
    ids[~boundary]=np.arange(np.count_nonzero(~boundary))
    cx,cy=xy[base].mean(axis=1).T
    # These four edges are grid lines at both n=32,64.
    within=(cx>-.5)&(cx<.125)&(cy>-.25)&(cy<.375)
    q=p[5]*np.where(within,1/p[3],1)
    return SimpleNamespace(q=q,kappa=.3,p=p,xy=pts,tri=tri,index=ids[tri],
                  numfree=int((~boundary).sum()),p1=SimpleNamespace(xy=pts,tri=base))
def load_rect(n, fac):
    refpath=SRC/f'rect_{n}_{fac}.npz'
    if refpath.exists():
        with np.load(refpath) as z:
            M=domain(n,z['p'])
            F=t.HierarchicalP3FEM(M,nq=8)
            P=t.NestedBubbleFEM(M,nq=8,nmodes=0)
            assert F.ndof==int(z['dofs'])
            return F,P,z['band'],z['reference'],float(z['radius'])
    raise FileNotFoundError(refpath)
def save(path,rows):
    with path.open('w',newline='') as f:
        keys=list(dict.fromkeys(k for row in rows for k in row)); w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def main():
    cfg=('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS')
    assert all(os.environ[k]=='1' for k in cfg)
    env=dict(cpu=platform.processor() or platform.machine(),macos=platform.mac_ver()[0],
        python=platform.python_version(), numpy=np.__version__,scipy=scipy.__version__,arch=platform.machine(),
        threads={k:os.environ[k] for k in cfg},sparse_direct='SciPy splu (SuperLU)',eps=EPS,coarse_Newton=2,eta=.1,armijo_sigma=1e-4,backtrack=.5,max_outer=100,max_inner=600)
    (D/'environment.json').write_text(json.dumps(env,indent=2))
    arms=['Schur','Chord','Block','NewtonCurrent','SchurOld']
    cases=[('Twin',192,1),('Twin',192,4),('Twin',384,1),('Twin',384,4),('Single',32,1),('Single',32,4),('Single',64,1),('Single',64,4)]
    if '--smoke-rect' in sys.argv: cases=[cases[4]]; reps=1; stem='smoke_rect'
    elif '--smoke' in sys.argv: cases=[cases[0]]; reps=1; stem='smoke'
    else: reps=5; stem='paired'
    rows=[]; samples=defaultdict(list)
    with (D/f'{stem}.jsonl').open('x') as h:
        for idx,(kind,n,d) in enumerate(cases):
            if kind=='Single': assert (SRC/f'rect_{n}_{d}.npz').is_file()
            F,P,band,ref,rad=(load if kind=='Twin' else load_rect)(n,d)
            for j in range(reps):
                rot=(idx+j)%len(arms)
                for i,m in enumerate(arms[rot:]+arms[:rot]):
                    key=dict(kind=kind,n=n,dofs=F.ndof,lamfactor=d,rep=j+1,position=i+1,method=m)
                    try:
                        out,history=run(F,P,band,ref,rad,m)
                        assert out['final_relative_B']<=EPS and out['final_relative_observed_error']<=EPS
                        assert all(p['B']+1e-10>=p['reference_enclosure_upper'] for p in history)
                        res=dict(**key,status='pass',**out,states=len(history),
                            backsolves=sum(p.get('backsolves',0) for p in history),
                            explicit_checks=sum(p.get('explicit_checks',0) for p in history),
                            restarts=sum(p.get('restarts',0) for p in history))
                    except (AssertionError,RuntimeError) as e:
                        res=dict(**key,status='fail',error=repr(e));history=[]
                    rows.append(res); h.write(json.dumps(dict(run=res,trace=history))+'\n');h.flush()
                save(D/f'{stem}.csv',rows)
                print(kind,n,d,j+1,[(r['method'],r['status'],round(r.get('total_s',0),3)) for r in rows[-len(arms):]],flush=True)
    assert all(x['status']=='pass' for x in rows), 'One or more runs failed; see raw logs'
    assert len(rows)==len(cases)*reps*len(arms)
    for x in rows:samples[x['kind'],x['dofs'],x['lamfactor'],x['method']].append(x)
    summ=[]
    for (kind,n,d,m), group in sorted(samples.items()):
        times=[r['total_s'] for r in group]
        out=dict(kind=kind,dofs=n,lamfactor=d,method=m,repeats=len(group),cpu=median(times),lo=min(times),hi=max(times))
        for k in ('prep_s','setup_s','monitor_and_linear_s','residual_s','line_search_s','outer','pcg_total','backs','full_factors','backsolves','explicit_checks','restarts'):
            out[k]=median([r[k] for r in group])
        out['certificate_max']=max(r['final_relative_B'] for r in group)
        summ.append(out)
    save(D/f'{stem}_summary.csv',summ)
if __name__=='__main__':main()
