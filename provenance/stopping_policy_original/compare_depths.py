"""Fixed-torque linear model: fixed physical ROI, discrete algebraic enclosures, mesh checks."""
import math
import json
from itertools import combinations
from types import SimpleNamespace
import numpy as np
import run_pilot as fe
from elastic_kernels import duffy_rule, DL

GB=221.4/(2*1.3)
RATIO=230.4/221.4
TORQUE=5.0  # N m, illustrative normalization; not a measured elastic operating limit
DEPTHS=(0.75,1.00,1.25) # mm, nominal depth plus/minus 25%
EPS=(5e-3,1e-5)
ROI=(9.,11.,.65,1.35) # physical transverse/depth coordinates (mm), bottom centre track
AREA=(ROI[1]-ROI[0])*(ROI[3]-ROI[2])/(fe.a*fe.b)
NROI=tuple(val/ax-1 for val,ax in zip(ROI,(fe.b,fe.b,fe.a,fe.a)))
lam_q,w_q=duffy_rule(4)
SC=GB*fe.a**3*fe.b/fe.L  # stiffness = SC * b^T u
ST=GB*1e3*fe.a/fe.L     # Pa units converted via GPa→MPa, for unit twist angle
def section(h,n,nv,flip=False):
    xx=np.linspace(0,2*fe.b,n+1)
    d=np.min(abs(xx[:,None]-np.asarray(fe.LAY.center_y_mm())[None,:]),axis=1)/(fe.LAY.width_mm/2)
    hh=h*np.sqrt(np.maximum(0,1-d**2))
    b,a=fe.b,fe.a
    pts=[];tris=[];tags=[];idx={}
    def node(y,z):
        p=(round(y/b-1,14),round(z/a-1,14))
        if p not in idx: idx[p]=len(pts);pts.append(p)
        return idx[p]
    for i in range(n):
        for lo0,hi0,lo1,hi1,tag,count in [(0,hh[i],0,hh[i+1],1,nv),(hh[i],2*a-hh[i],hh[i+1],2*a-hh[i+1],0,5*nv),(2*a-hh[i],2*a,2*a-hh[i+1],2*a,1,nv)]:
            for k in range(count):
                al,ah=k/count,(k+1)/count
                l0,l1=[node(xx[i],lo0+u*(hi0-lo0)) for u in (al,ah)]
                r0,r1=[node(xx[i+1],lo1+u*(hi1-lo1)) for u in (al,ah)]
                two=([l0,r0,l1],[r0,r1,l1]) if flip else ([l0,r0,r1],[l0,r1,l1])
                for t in two:
                    if len(set(t))==3: tris.append(t);tags.append(tag)
    return np.asarray(pts),np.asarray(tris),np.asarray(tags)
def clip(poly,ax,bound,sign):
    out=[]
    if not len(poly):return out
    for p,q in zip(poly,[*poly[1:],poly[0]]):
        pi,qi=sign*(p[ax]-bound)>=0,sign*(q[ax]-bound)>=0
        if pi:out.append(p)
        if pi!=qi:out.append(p+(q-p)*((bound-p[ax])/(q[ax]-p[ax])))
    return out
def qoi_operator(v,t,F):
    xyz=v[t]; inside=(xyz[:,:,0].max(axis=1)>NROI[0])&(xyz[:,:,0].min(axis=1)<NROI[1])&(xyz[:,:,1].max(axis=1)>NROI[2])&(xyz[:,:,1].min(axis=1)<NROI[3])
    E=[]; GG=[]; W=[]
    for e in np.flatnonzero(inside):
        z=xyz[e]; poly=list(z)
        for ax,b,sg in ((0,NROI[0],1),(0,NROI[1],-1),(1,NROI[2],1),(1,NROI[3],-1)):poly=clip(poly,ax,b,sg)
        J=(z[1:]-z[0]).T; inv=np.linalg.inv(J)
        for i in range(1,len(poly)-1):
            pp=np.array([poly[0],poly[i],poly[i+1]])
            det=abs(np.linalg.det((pp[1:]-pp[0]).T))
            if det<1e-16:continue
            x=(lam_q@pp-z[0])@inv.T
            l=np.c_[1-x.sum(axis=1),x]
            _,g2=fe.shape_p2(l); _,g4=fe.shape_bubbles(l,1)
            g3=np.stack([27*((l[:,j]*(2*l[:,i]-l[:,j]))[:,None]*DL[i]+(l[:,i]*(l[:,i]-2*l[:,j]))[:,None]*DL[j]) for i,j in ((0,1),(1,2),(2,0))],axis=1)
            g=np.concatenate([g2,g3*F.Nedge_sign[e,:,None],g4],axis=1)@inv
            g[:,:,0]*=fe.a/fe.b
            E.append(e); GG.append(g); W.append(det*w_q)
    assert abs(np.sum(W)-AREA)<2e-12
    E=np.array(E); G=np.asarray(GG); W=np.asarray(W)
    def rms(x):
        s=np.einsum('ei,eqic->eqc',F._local_values(x)[E],G)
        return float(np.sqrt(np.sum(W*np.sum(s*s,axis=-1))/AREA))
    return rms
def interval(u,rho2,K,b,F,rms):
    klow=SC*float(2*(b@u)-u@(K@u)); khigh=klow+SC*rho2
    assert 0<klow<=khigh
    m=rms(u); d=math.sqrt(rho2/F.qmin/AREA)
    return (TORQUE*ST*max(m-d,0.)/khigh,TORQUE*ST*(m+d)/klow)
def main():
    O=fe.OUT
    if (O/'scenario_results.csv').exists(): raise FileExistsError(O)
    rows=[]; pairs=[]
    runs=[('working',40,1,False),('fine_A',80,2,False),('fine_B',160,4,True)]
    for label,n,nv,flip in runs:
        grp=[]
        for depth in DEPTHS:
            v,t,tag=section(depth,n,nv,flip); M=fe.mesh(v,t,tag,RATIO)
            F=fe.HierarchicalP3FEM(M,nq=4)
            _,r,K=F.evaluate(np.zeros(F.ndof)); b=-r
            LU=fe.splu(K.tocsc()); ref=LU.solve(b)
            rms=qoi_operator(v,t,F)
            kr=SC*float(b@ref); qr=TORQUE*ST*rms(ref)/kr
            rr=K@ref-b
            ref_res=float(np.linalg.norm(rr)/np.linalg.norm(b))
            assert ref_res<1e-9 and abs(kr-fe.derived(F,ref,GB))/kr<2e-12
            row=dict(mesh=label,depth_mm=depth,elements=len(t),dofs=F.ndof,stiffness_Nm_rad=kr,reference_RMS_MPa=qr,reference_relres=ref_res)
            if label=='working':
                P=fe.NestedBubbleFEM(M,nq=4,nmodes=0)
                p2,xb,lu,A,_=fe.coarse_two_steps_retain_factor(P,np.zeros(P.ndof))
                pad=lambda y:np.r_[y,np.zeros(F.ndof-P.ndof)]
                V=SimpleNamespace(dofs=np.c_[P.dofs,np.full((P.ne,4),-1)],ndof=P.ndof)
                S=fe.CertifiedBlockSchur(F,V,pad(xb),eta=.1,maxit=600,inherited_lu=lu,inherited_Aaa=A)
                mismatch=K[:P.ndof,:P.ndof]-A
                assert S.lu_a is lu and S.inherited_factor and np.max(abs(mismatch.data),initial=0)<1e-11*np.max(abs(A.data))
                band=np.ones(F.weights.shape,bool)
                for eps,key in zip(EPS,('loose','tight')):
                    u,meta=fe.solve_schur_chord(F,S,pad(p2),band,eps=eps)
                    rho2=meta['B']**2*F.qmin
                    lo,hi=interval(u,rho2,K,b,F,rms)
                    assert lo-1e-10<=qr<=hi+1e-10
                    ku=SC*float(b@u); qu=TORQUE*ST*rms(u)/ku
                    row.update({f'{key}_q':qu,f'{key}_lo':lo,f'{key}_hi':hi,f'{key}_updates':meta['iterations']})
                    (O/f'{label}_{depth}_{key}_history.json').write_text(json.dumps(meta['history'],indent=2)+'\n')
            else:
                for key in ('loose','tight'):
                    row.update({f'{key}_q':None,f'{key}_lo':None,f'{key}_hi':None,f'{key}_updates':None})
            grp.append(row); rows.append(row)
            np.savez_compressed(O/f'{label}_{depth}.npz',vertices=v,triangles=t,phase=tag,p3_dofs=F.dofs,x_reference=ref)
            print(label,depth, F.ndof, f'K={kr:.7f} RMS={qr:.9f}',flush=True)
        for x,y in combinations(grp,2):
            z=dict(mesh=label,low_depth_mm=x['depth_mm'],high_depth_mm=y['depth_mm'],reference_delta_MPa=y['reference_RMS_MPa']-x['reference_RMS_MPa'])
            for key in ('loose','tight'):
                lo=y[f'{key}_lo']-x[f'{key}_hi'] if label=='working' else None
                hi=y[f'{key}_hi']-x[f'{key}_lo'] if label=='working' else None
                z.update({f'{key}_delta_lo':lo,f'{key}_delta_hi':hi,f'{key}_resolved':None if lo is None else (lo>0 or hi<0)})
            pairs.append(z)
    fe.save_csv('scenario_results.csv',rows);fe.save_csv('pairwise_results.csv',pairs)
if __name__=='__main__':main()
