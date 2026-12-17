"""Reduced PCG with a recurrence-based trigger and explicit final certification."""
import numpy as np
from kernels import CertifiedBlockSchur

class RecurrenceSchur(CertifiedBlockSchur):
    def solve(self,rhs):
        if not np.any(rhs) or not self.ni:
            return super().solve(rhs)
        ra=rhs[self.active_idx]; ri=rhs[self.inactive_ids]
        xa0=self.lu_a.solve(ra); active=float(ra@xa0)
        d=ri-self.C.T@xa0
        y=np.zeros_like(d); ay=np.zeros_like(xa0); Sy=np.zeros_like(d)
        r=d.copy()
        P=self.lu_L.solve if self.lu_L is not None else lambda v:v/self.Pdiag
        norm2=(lambda r,z: float(r@z)) if self.lu_L is not None else lambda r,z:float(np.sum(r*r/self.D))
        z=P(r); rz=float(r@z); p=z.copy()
        nA=1; checks=0; restarts=0
        for k in range(self.maxit+1):
            # The reduced quadratic expression is the full frozen-tangent energy.
            energy=active+float(y@Sy)
            if (energy>0 and max(norm2(r,z),0.)<=self.eta**2*energy) or k==self.maxit or rz<=0:
                # A single triangular solve both checks S y and recovers p_a.
                ay=self.lu_a.solve(self.C@y);nA+=1;checks+=1
                Sy=self.Aii@y-self.C.T@ay; s=d-Sy
                z=P(s); gap=max(norm2(s,z),0.)
                v=np.empty_like(rhs);v[self.active_idx]=xa0-ay;v[self.inactive_ids]=y
                slope=float(rhs@v);energy=slope-float(y@s)
                if energy>0 and gap<=self.eta**2*energy:
                    lo=2*float(d@y)-float(y@Sy)
                    return v,self.c0*(active+max(lo+gap,0.)),dict(iterations=k,gap=gap,
                        q_lower=lo,q_upper=max(lo+gap,0.),slope=slope,pAp=energy,
                        backsolves=nA,explicit_checks=checks,restarts=restarts)
                if k==self.maxit: break
                r=s;rz=float(r@z);p=z.copy();restarts+=1
            Ap=self.lu_a.solve(self.C@p);nA+=1
            Sp=self.Aii@p-self.C.T@Ap
            den=float(p@Sp)
            if den<=0 or rz<=0: raise RuntimeError('Nonpositive PCG curvature/residual')
            alpha=rz/den;y+=alpha*p;ay+=alpha*Ap;Sy+=alpha*Sp
            r-=alpha*Sp;z=P(r);rznew=float(r@z)
            p=z+(rznew/rz)*p;rz=rznew
        raise RuntimeError('Explicit Schur residual gate not reached')
