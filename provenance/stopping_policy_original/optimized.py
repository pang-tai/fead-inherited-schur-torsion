"""Check linear-only reuse and scale-up, with a stronger symmetric block baseline."""
import collections,csv,gc,itertools,json,math,os,platform,statistics,sys
from pathlib import Path
import numpy as np
import scipy
from scipy.sparse import coo_matrix
import extended as e
import compare_depths as c
import run_pilot as fe
from elastic_kernels import *
# Two independently generated mesh-size sequences and a more demanding off-centre ROI.
MESHES=[('fineB',160,4,True),('fineC',320,8,False)]
CASES=[(.75,1.25),(.98,1.)]
REGION='shoulder'
REPEATS=3
LIMIT=0.005 # MPa pairwise width; illustrative numerical target
class LinearOnly(e.Solver):
    def __init__(self,method,d,scale):
        t0=e.T(); self.prep=0.; self.count=self.inner=0; self.hist=[]
        _,n,nv,flip=scale
        v,t,M,F=e.setup(d,c.RATIO,n,nv,flip)
        self.F=F; self.d=d; self.name=method
        self.norm,self.area=e.obs(v,t,F,REGION)
        self.b=-F.evaluate(np.zeros(F.ndof),False)[1]
        if method=='Direct':
            self.K=assemble_linear(F); self.lower=e.mass_lower(F,v,t); self.LU=splu(self.K.tocsc())
            self.x=np.zeros(F.ndof)
        else:
            P=NestedBubbleFEM(M,nq=4,nmodes=0)
            ts=e.T(); bp=-P.evaluate(np.zeros(P.ndof),False)[1]
            A=assemble_linear(P); lu=splu(A.tocsc()); p2=lu.solve(bp)
            self.prep=e.T()-ts
            V=e.SimpleNamespace(dofs=np.c_[P.dofs,np.full((P.ne,4),-1)],ndof=P.ndof)
            self.x=np.r_[p2,np.zeros(F.ndof-P.ndof)]
            self.S=CertifiedBlockSchur(F,V,np.zeros(F.ndof),eta=.1,maxit=600,inherited_lu=lu,inherited_Aaa=A)
            self.z0=None
        self.elapsed=e.T()-t0; self.setup=self.elapsed
    def step(self):
        if self.name!='BlockPCG':return super().step()
        t0=e.T()
        r=self.b-self.mv(self.x)
        S=self.S; na=S.na
        # Symmetric triangular preconditioning: P=[I,0; C^T A^-1,I] diag(A,L) [... ]^T.
        za=S.lu_a.solve(r[:na]); zi=S.lu_L.solve(r[na:]-S.C.T@za)
        z=np.r_[za-S.lu_a.solve(S.C@zi),zi]
        zr=float(z@r)
        self.p=z if self.z0 is None else z+(zr/self.z0)*self.p
        self.z0=zr; Kp=self.mv(self.p)
        self.x+=(zr/float(self.p@Kp))*self.p
        self.count+=1;self.elapsed+=e.T()-t0;self.check()
def assemble_linear(F):
    a=np.einsum('eq,eqia,eqja->eij',F.weights*F.q,F.D,F.D,optimize=True)
    rows=np.broadcast_to(F.dofs[:,:,None],a.shape)
    cols=np.broadcast_to(F.dofs[:,None,:],a.shape)
    m=(rows>=0)&(cols>=0)
    return coo_matrix((a[m],(rows[m],cols[m])),shape=(F.ndof,F.ndof)).tocsr()
def reference(d,scale):
    _,n,nv,flip=scale
    v,t,M,F=e.setup(d,c.RATIO,n,nv,flip); norm,_=e.obs(v,t,F,REGION)
    b=-F.evaluate(np.zeros(F.ndof),False)[1]
    K=assemble_linear(F)
    # Independently verify optimized matrix path against untouched original tangent.
    if n==160:
        _,rr,K0=F.evaluate(np.zeros(F.ndof))
        assert np.array_equal(-rr,b)
        D=K-K0
        assert np.max(np.abs(D.data),initial=0)<=2e-13*np.max(np.abs(K0.data))
        del K0,D
    u=splu(K.tocsc()).solve(b)
    assert np.linalg.norm(b-K@u)/np.linalg.norm(b)<1e-8
    return c.TORQUE*c.ST*norm(u)/(c.SC*(b@u))
def main():
    casecheck=[e.baseline(1.,c.RATIO,('smoke',40,1,False))]
    print('native platform',platform.platform(),np.__version__,scipy.__version__,flush=True)
    print('smoke',casecheck,flush=True)
    e.WIDTH=LIMIT;e.Solver=LinearOnly
    rows=[]
    e.save('smoke.csv',casecheck)
    with (fe.OUT/'holdout_histories.jsonl').open('x') as f:
        for scale in MESHES:
            ref={d:reference(d,scale) for d in sorted(set(itertools.chain.from_iterable(CASES)))}
            print('holdout references',scale[0],ref,flush=True)
            for j,(da,db) in enumerate(CASES):
                for rep in range(REPEATS):
                    off=(rep+j)%3
                    for method in e.METHODS[off:]+e.METHODS[:off]:
                        row,hist=e.pair(method,scale,da,db,rep,ref[db]-ref[da]);rows.append(row);f.write(json.dumps(hist)+'\n');f.flush()
                        gc.collect()
                    e.save('holdout_timings.csv',rows)
                    print('holdout round',scale[0],da,db,rep+1,flush=True)
if __name__=='__main__':main()
