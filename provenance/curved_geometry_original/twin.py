"""Nonlinear twin inclusions: archival geometry, original stress QoI and independent Newton references."""
from pathlib import Path
from types import SimpleNamespace
import os,csv,json,platform
import numpy as np
from elastic_kernels import *
from geometry_adapter import MultiCurvedP2,distance_to_interface,getv
O=Path(os.environ['NEW_OUT'])
EPS=1e-4
def calc(n,factor):
    inp=next(x for x in csv.DictReader(open('source/materials.csv')) if x['case']=='new_g2_2')
    p=np.array(json.loads(inp['params']));p[3]=15.;p[4]*=factor
    M=MultiCurvedP2(p,n,1)
    geom=M.p1
    P=NestedBubbleFEM(M,nq=8,nmodes=0)
    F=HierarchicalP3FEM(M,nq=8)
    band=distance_to_interface(P.points.reshape(-1,2),p).reshape(P.weights.shape)<=.10
    assert F.ndof=={192:19549,384:39133}[n] and np.any(band) and F.weights.min()>0
    assert np.max(abs(F.points-P.points))==0
    # Independent full-space Newton from zero (no Schur direction, tangent reuse or shared state).
    u,ref=F.solve(np.zeros(F.ndof),rtol=2e-11,maxiter=60)
    assert ref['converged'],ref
    z=np.zeros(F.ndof)
    _,rr,M0=F.evaluate(z,True)
    residual_ref=F.evaluate(u,False)[1]
    B0=float(np.sqrt(max(residual_ref@splu(M0.tocsc()).solve(residual_ref),0)/F.qmin))
    p2,xb,LU,A,md=coarse_two_steps_retain_factor(P,np.zeros(P.ndof))
    pad=lambda x:np.r_[x,np.zeros(F.ndof-P.ndof)]
    view=SimpleNamespace(dofs=np.c_[P.dofs,np.full((P.ne,4),-1)],ndof=P.ndof)
    S=CertifiedBlockSchur(F,view,pad(xb),eta=.1,maxit=600,inherited_lu=LU,inherited_Aaa=A)
    K0=F.evaluate(pad(xb),True)[2].tocsc()
    diff=(K0[:P.ndof,:P.ndof]-A).data
    m=float(np.max(abs(diff),initial=0)/np.max(abs(A.data)))
    assert m<1e-12 and S.lu_a is LU
    lu0=splu(K0)
    x,info=solve_schur_chord(F,S,pad(p2),band,eps=EPS,maxit=100)
    err=F.stress_norm(x-u,band); R=F.stress_norm(u,band)
    r=F.evaluate(x,False)[1]
    exactB=float(np.sqrt(max(S.c0*float(r@lu0.solve(r)),0)/F.qmin))
    B=float(info['B'])
    assert B+1e-10>=err+B0 and B+1e-10>=exactB and info['certificate']<=EPS
    # The small elapsed solve values from different processes are not used as speed comparisons.
    h=info['history']
    row=dict(ntheta=n,dofs=F.ndof,contrast=p[3],lamfactor=factor,lambda_value=p[4],reference_value=R,
        outer_updates=info['iterations'],max_inner=max(r['pcg'] for r in h),pcg_total=info['pcg_total'],
        backtracks=info['backtracks'],reference_steps=ref['iters'],reference_relative_residual=ref['relres'],
        reference_radius=B0,relative_online_certificate=info['certificate'],true_relative_upper=(err+B0)/max(R-B0,1e-300),
        certificate=B,error=err,full_tangent_certificate=exactB,inner_bound_inflation=B/exactB,
        effectivity=B/(err+B0),inherited_relative_mismatch=m)
    np.savez_compressed(O/f'twin_{n}_{factor}.npz',p=p,points=M.xy,tri=M.tri,phase=M.phase,band=band,
        x_initial=pad(p2),x_reference=u,x_schur=x,p3_dofs=F.dofs)
    (O/f'twin_{n}_{factor}_history.json').write_text(json.dumps(h,indent=2))
    return row
def main():
    rows=[]
    (O/'environment.json').write_text(json.dumps(dict(platform=platform.platform(),machine=platform.machine(),geos=getv().decode(),numpy=np.__version__)))
    for n in [192,384]:
        for factor in [1,4]:
            z=calc(n,factor); print(z,flush=True);rows.append(z)
            with (O/'twin_summary.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
