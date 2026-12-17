"""Nonlinear certified-stop comparisons; saved mesh and independent reference reused."""
import csv,json,os,time,platform,itertools
from types import SimpleNamespace
import numpy as np, scipy
from pathlib import Path
from kernels import *
from block_pcg import FullSpacePCG
O=Path(os.environ.get('BENCH_OUT','output'))
EPS=1e-4
methods=['Schur','Chord','Block','NewtonCurrent','Newton']
def run(F,P,band,reference,ref_bound,method):
    clk=time.process_time
    t=clk()
    p2,xb,Afac,A,_=coarse_two_steps_retain_factor(P,np.zeros(P.ndof))
    pad=lambda x:np.r_[x,np.zeros(F.ndof-P.ndof)]
    x=pad(p2);xbar=pad(xb); prep=clk()-t
    S=None; nfac=0; Asec=0.;factsec=0.;checks=0.
    t=clk()
    if method in ('Schur','Block'):
        V=SimpleNamespace(dofs=np.c_[P.dofs,np.full((P.ne,4),-1)],ndof=P.ndof)
        S=(CertifiedBlockSchur if method=='Schur' else FullSpacePCG)(F,V,xbar,eta=.1,maxit=600,inherited_lu=Afac,inherited_Aaa=A)
        c0=S.c0
    elif method!='NewtonCurrent':
        _,_,K0=F.evaluate(xbar,True)
        K0fac=splu(K0.tocsc());nfac=1
        c0=float(np.max(1.+2.*F.lam*F.q*np.linalg.norm(F.stress_field(xbar),axis=-1)))
    setup=clk()-t
    states=[];hist=[]; updates=0;backs=0
    for i in range(101):
        if method!='NewtonCurrent':e,r=F.evaluate(x,False)
        tj=clk()
        if method in ('Schur','Block'):
            d,dual,stats=S.solve(r);inner=int(stats['iterations'])
        elif method=='NewtonCurrent':
            tj=time.process_time();e,r,KH=F.evaluate(x,True);Asec+=time.process_time()-tj
            tj=time.process_time();d=splu(KH.tocsc()).solve(r);factsec+=time.process_time()-tj;nfac+=1
            cx=float(np.max(1.+2.*F.lam*F.q*np.linalg.norm(F.stress_field(x),axis=-1)))
            dual=cx*float(r@d);inner=0
        else:
            d=K0fac.solve(r);dual=c0*float(r@d);inner=0
        B=float(np.sqrt(max(dual,0)/F.qmin))
        Tx=F.stress_norm(x,band)
        cert=B/max(Tx-B,1e-300)
        checks+=clk()-tj
        hist.append(dict(k=i,B=B,relative_B=cert,pcg=inner))
        states.append(x.copy()) # identical inexpensive logging in all methods; error check is offline
        if Tx>B and cert<=EPS:break
        if method=='Newton':
            tj=clk();_,_,K=F.evaluate(x,True);Asec+=clk()-tj
            tj=clk();d=splu(K.tocsc()).solve(r);factsec+=clk()-tj;nfac+=1
        updates+=1
        a,b=armijo(F,x,d,e,float(d@r));hist[-1].update(alpha=a,backtracks=b);x-=a*d;backs+=b
    else:raise RuntimeError('no stop')
    fine=clk()-t
    Sref=F.stress_norm(reference,band)
    for point,u in zip(hist,states):
        error=F.stress_norm(u-reference,band)
        point['relative_observed_error']=error/Sref
        assert point['B']+1e-10>=error+ref_bound,(method,point,error,ref_bound)
    return dict(prep_s=prep,fine_s=fine,total_s=prep+fine,setup_s=setup,monitor_and_linear_s=checks,
                updated_tangent_assembly_s=Asec,updated_factor_backsolve_s=factsec,
                full_factors=nfac,outer=updates,backs=backs,final_relative_B=cert,
                final_relative_observed_error=hist[-1]['relative_observed_error']),hist
