"""Frozen sensitivity and paired timing protocol for three certified linear solvers."""
import itertools,math,platform,sys,time,contextlib,io,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import scipy
import compare_depths as c
import run_pilot as fe
from elastic_kernels import *
DEPTH=(.75,.98,1.,1.02,1.25)
CONTRAST=(1.02,c.RATIO,1.08)
REGIONS={'centre':(9.,11.,.65,1.35),'shoulder':(10.7,12.7,.65,1.35)}
SCALES=[('work',40,1,False),('fineA',80,2,False),('fineB',160,4,True)]
# Held fixed for all methods. This is an illustrative numerical tolerance, not a material specification.
WIDTH=.020
# Distinct wide-margin and near-tie comparisons, and identical-depth negative control.
CASES=[(.75,1.25),(.98,1.0),(1.,1.),(1.,1.02)]
METHODS=['Direct','Schur','BlockPCG']
REPEATS=3
T=time.perf_counter
def save(name,rows):fe.save_csv(name,rows)
def obs(v,t,F,region):
    c.ROI=REGIONS[region]
    c.AREA=(c.ROI[1]-c.ROI[0])*(c.ROI[3]-c.ROI[2])/(fe.a*fe.b)
    c.NROI=tuple(p/q-1 for p,q in zip(c.ROI,(fe.b,fe.b,fe.a,fe.a)))
    f=c.qoi_operator(v,t,F)
    ar=c.AREA
    def norm(x):
        # qoi_operator uses shared AREA (clipping is already completed); reset defensively.
        c.AREA=ar
        return f(x)
    return norm,ar
def setup(depth,ratio,n,nv,flip):
    v,t,tag=c.section(depth,n,nv,flip)
    M=fe.mesh(v,t,tag,ratio)
    F=HierarchicalP3FEM(M,nq=4)
    return v,t,M,F
def mass_lower(F,v,t):
    # K >= q_min * pi^2/4 * M using Dirichlet Poincare on Y ∈ [-1,1].
    # M >= lambda_min(Mref) * diag(sum of affine Jacobians per global DOF).
    ref=np.column_stack([shape_p2(F.lam_ref)[0],27*np.array([F.lam_ref[:,i]*F.lam_ref[:,j]*(F.lam_ref[:,i]-F.lam_ref[:,j]) for i,j in ((0,1),(1,2),(2,0))]).T,shape_bubbles(F.lam_ref,1)[0]])
    mu=np.linalg.eigvalsh((ref.T*F.wref)@ref)[0]
    assert mu>0
    v=v[t]; jac=abs(np.linalg.det(np.swapaxes(v[:,1:]-v[:,:1],1,2)))
    g=np.zeros(F.ndof)
    np.add.at(g,F.dofs[F.valid],np.broadcast_to(jac[:,None],F.dofs.shape)[F.valid])
    assert np.min(g)>0
    return g*(.9999*F.qmin*(np.pi/2)**2*mu)
def baseline(d,ratio,scale):
    label,n,nv,flip=scale
    v,t,M,F=setup(d,ratio,n,nv,flip)
    _,r,K=F.evaluate(np.zeros(F.ndof))
    b=-r; x=splu(K.tocsc()).solve(b)
    res=float(np.linalg.norm(K@x-b)/np.linalg.norm(b))
    assert res<1e-8
    k=c.SC*float(b@x)
    return dict(mesh=label,depth_mm=d,contrast=ratio,dofs=F.ndof,stiffness_Nm_rad=k,relres=res,
                **{name+'_MPa':c.TORQUE*c.ST*obs(v,t,F,name)[0](x)/k for name in REGIONS})
def certificate(x,r,rho2,b,F,norm,area):
    l=c.SC*float(b@x+x@r); u=l+c.SC*rho2
    if l<=0 or not np.isfinite(u):return 0.,math.inf
    q=norm(x)
    dq=math.sqrt(max(rho2,0)/(F.qmin*area))
    return c.TORQUE*c.ST*max(q-dq,0)/u,c.TORQUE*c.ST*(q+dq)/l
class Solver:
    def __init__(self,method,d,scale):
        t0=T(); self.prep=0.; self.count=0; self.inner=0; self.hist=[]
        _,n,nv,flip=scale
        v,t,M,F=setup(d,c.RATIO,n,nv,flip)
        self.F=F; self.d=d; self.name=method
        self.norm,self.area=obs(v,t,F,'centre')
        if method=='Direct':
            _,r,K=F.evaluate(np.zeros(F.ndof)); self.b=-r
            self.K=K; self.lower=mass_lower(F,v,t); self.LU=splu(K.tocsc())
            self.x=np.zeros(F.ndof); self.res=self.b.copy()
        else:
            self.b=-F.evaluate(np.zeros(F.ndof),False)[1]
            P=NestedBubbleFEM(M,nq=4,nmodes=0)
            ts=T()
            p2,xb,lu,A,_=coarse_two_steps_retain_factor(P,np.zeros(P.ndof))
            self.prep=T()-ts
            pad=lambda y:np.r_[y,np.zeros(F.ndof-P.ndof)]
            V=SimpleNamespace(dofs=np.c_[P.dofs,np.full((P.ne,4),-1)],ndof=P.ndof)
            self.S=CertifiedBlockSchur(F,V,pad(xb),eta=.1,maxit=600,inherited_lu=lu,inherited_Aaa=A)
            self.x=pad(p2); self.res=self.b-self.mv(self.x)
            self.z0=None
        self.elapsed=T()-t0; self.setup=self.elapsed
    def mv(self,x):
        if self.name=='Direct':return self.K@x
        S=self.S; xa,xi=x[:S.na],x[S.na:]
        return np.r_[S.Aaa@xa+S.C@xi,S.C.T@xa+S.Aii@xi]
    def check(self):
        t0=T()
        # Fresh original-system residual at each candidate. Both block variants use the same inverse bound.
        r=self.b-self.mv(self.x)
        if self.name=='Direct':rho2=float(np.sum(r*r/self.lower))
        else:
            S=self.S; ra,ri=r[:S.na],r[S.na:]; za=S.lu_a.solve(ra); s=ri-S.C.T@za
            rho2=S.c0*float(ra@za+s@S.lu_L.solve(s))
        self.bounds=certificate(self.x,r,rho2,self.b,self.F,self.norm,self.area)
        self.elapsed+=T()-t0
        self.hist.append([self.count,*self.bounds,rho2])
    def step(self):
        t0=T()
        r=self.b-self.mv(self.x)
        if self.name=='Direct':
            self.x=self.LU.solve(self.b)
        elif self.name=='Schur':
            p,_,stats=self.S.solve(r);self.inner+=stats['iterations'];self.x+=p
        else:
            S=self.S
            # ordinary full-space PCG with the inherited block-diagonal A,L factor preconditioner
            z=np.r_[S.lu_a.solve(r[:S.na]),S.lu_L.solve(r[S.na:])]
            zr=float(z@r)
            self.p=z if self.z0 is None else z+(zr/self.z0)*self.p
            self.z0=zr; Kp=self.mv(self.p)
            self.x+=(zr/float(self.p@Kp))*self.p
        self.count+=1;self.elapsed+=T()-t0;self.check()
def pair(method,scale,da,db,rep,truth):
    xa=Solver(method,da,scale);xb=Solver(method,db,scale)
    stop_sign=None
    # Check the inherited P2 state first. All methods use common pairwise output gates.
    xa.check();xb.check()
    for _ in range(160):
        l=xb.bounds[0]-xa.bounds[1]; h=xb.bounds[1]-xa.bounds[0]
        rwidth=h-l
        assert l-5e-8<=truth<=h+5e-8,(method,l,truth,h)
        if np.isfinite(rwidth) and (l>0 or h<0) and stop_sign is None:
            stop_sign=(xa.elapsed+xb.elapsed,xa.count+xb.count)
        # Positive separation is distinct from a narrow interval including zero.
        if rwidth<=WIDTH:break
        if method=='Direct' and xa.count>=1 and xb.count>=1:break
        if (xa.bounds[1]-xa.bounds[0]) >= (xb.bounds[1]-xb.bounds[0]):xa.step()
        else:xb.step()
    assert h-l<=WIDTH+1e-10,(method,scale,da,db,l,h)
    verdict='positive' if l>0 else ('negative' if h<0 else 'unresolved')
    row=dict(mesh=scale[0],dofs=xa.F.ndof,depth_a=da,depth_b=db,method=method,repeat=rep,
             elapsed_s=xa.elapsed+xb.elapsed,setup_s=xa.setup+xb.setup,coarse_s=xa.prep+xb.prep,
             sign_s=None if stop_sign is None else stop_sign[0],sign_updates=None if stop_sign is None else stop_sign[1],
             updates=xa.count+xb.count,schur_inner=xa.inner+xb.inner,delta_lo_MPa=l,delta_hi_MPa=h,
             discrete_reference_MPa=truth,verdict=verdict)
    return row,dict(row=row,a_history=xa.hist,b_history=xb.hist)
def main():
    assert not (fe.OUT/'sensitivity.csv').exists()
    with (fe.OUT/'environment.json').open('w') as f:
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream):np.show_config()
        json.dump(dict(platform=platform.platform(),machine=platform.machine(),cpu=platform.processor(),python=sys.version,
                       numpy=np.__version__,scipy=scipy.__version__,numpy_config=stream.getvalue(),threads=1),f,indent=2)
    sens=[]
    for scale in SCALES:
        for ratio,d in itertools.product(CONTRAST,DEPTH):
            sens.append(baseline(d,ratio,scale))
        save('sensitivity.csv',sens)
        print('mesh sensitivity done',scale[0],len(sens),flush=True)
    dmap={(s['mesh'],s['depth_mm']):s['centre_MPa'] for s in sens if s['contrast']==c.RATIO}
    rows=[]
    with (fe.OUT/'paired_histories.jsonl').open('w') as f:
        for scale in SCALES:
            for ia,(da,db) in enumerate(CASES):
                ref=dmap[scale[0],db]-dmap[scale[0],da]
                for rep in range(REPEATS):
                    offset=(ia+rep)%3
                    for method in METHODS[offset:]+METHODS[:offset]:
                        row,hist=pair(method,scale,da,db,rep,ref)
                        rows.append(row); f.write(json.dumps(hist,allow_nan=True)+'\n');f.flush()
                save('paired_timings.csv',rows)
                print('timing group done',scale[0],da,db,len(rows),flush=True)
if __name__=='__main__':main()
