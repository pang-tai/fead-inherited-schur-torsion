"""Independent primal warping formulation, natural traction-free sides.
Physical mm units, P2 Lagrange basis; no inherited Schur solver and no Prandtl assembly
in the independent solve. Reuse only the geometry description, clipping and reference nodes.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from elastic_kernels import duffy_rule
import compare_depths as c
import run_pilot as fe
from pathlib import Path
import csv
DL=np.array([[-1.,-1.],[1.,0.],[0.,1.]])
PAIRS=((0,1),(1,2),(2,0))
REGIONS={'centre':(9.,11.,.65,1.35),'shoulder':(10.7,12.7,.65,1.35)}
def grad(l):
    return np.stack([*(DL[i]*(4*l[:,i,None]-1) for i in range(3)),*(4*(DL[i]*l[:,j,None]+DL[j]*l[:,i,None]) for i,j in PAIRS)],axis=1)
def run(depth,ratio,n,nv,flip):
    v,t,phase=c.section(depth,n,nv,flip)
    v=(v+1)*[fe.b,fe.a]
    vn,mid=fe.enrich_points(v,t)
    nodes=np.c_[t,mid]
    z=v[t]
    J=np.swapaxes(z[:,1:]-z[:,:1],1,2)
    inv=np.linalg.inv(J)
    det=np.linalg.det(J)
    assert det.min()>0 and abs(det.sum()/2-100)<1e-9
    l,ww=duffy_rule(4)
    G=c.GB*1e3*np.where(phase,ratio,1) # MPa
    weights=det[:,None]*ww[None,:]
    x=np.einsum('qi,eia->eqa',l,z)-[fe.b,fe.a]
    spin=x[...,::-1]*[-1,1]
    d=np.einsum('qir,erc->eqic',grad(l),inv,optimize=True)
    ke=np.einsum('eq,eqia,eqja->eij',G[:,None]*weights,d,d,optimize=True)
    f=-np.einsum('eq,eqia,eqa->ei',G[:,None]*weights,d,spin,optimize=True)
    b=np.bincount(nodes.ravel(),weights=f.ravel(),minlength=len(vn))
    K=coo_matrix((ke.ravel(),(np.broadcast_to(nodes[:,:,None],ke.shape).ravel(),np.broadcast_to(nodes[:,None,:],ke.shape).ravel())),shape=(len(vn),len(vn))).tocsr()
    # A fixed scalar gauge removes only the rigid warping translation.
    w=np.r_[0.,splu(K[1:,1:].tocsc()).solve(b[1:])]
    r=np.linalg.norm(K@w-b)/np.linalg.norm(b)
    assert r<1e-8
    g=np.einsum('ei,eqia->eqa',w[nodes],d,optimize=True)+spin
    rigidity=float(np.sum(weights*G[:,None]*np.sum(g*g,axis=2)))
    traction_rigidity=float(np.sum(weights*G[:,None]*np.sum(g*spin,axis=2)))
    assert abs(traction_rigidity/rigidity-1)<1e-10
    row=dict(depth_mm=depth,contrast=ratio,strips=n,p2_warp_dofs=len(w)-1,stiffness_Nm_rad=rigidity/fe.L/1e3,residual=r)
    for tag,(xa,xb,za,zb) in REGIONS.items():
        area=0.; sq=0.
        inside=(z[:,:,0].max(axis=1)>xa)&(z[:,:,0].min(axis=1)<xb)&(z[:,:,1].max(axis=1)>za)&(z[:,:,1].min(axis=1)<zb)
        for eid in np.flatnonzero(inside):
            p=list(z[eid])
            for j,bound,side in ((0,xa,1),(0,xb,-1),(1,za,1),(1,zb,-1)):
                p=c.clip(p,j,bound,side)
            for j in range(1,len(p)-1):
                zz=np.asarray([p[0],p[j],p[j+1]])
                wi=abs(np.linalg.det((zz[1:]-zz[0]).T))*ww
                pt=l@zz
                uv=(pt-z[eid,0])@inv[eid].T
                bary=np.c_[1-uv.sum(axis=1),uv]
                grad_w=np.einsum('i,qia->qa',w[nodes[eid]],grad(bary)@inv[eid])
                tau=(grad_w+(pt-[fe.b,fe.a])[:,::-1]*[-1,1])*G[eid]*(c.TORQUE*1e3/rigidity)
                sq+=float(wi@np.sum(tau*tau,axis=1));area+=float(wi.sum())
        assert abs(area-(xb-xa)*(zb-za))<1e-10
        row[tag+'_MPa']=float(np.sqrt(sq/area))
    return row
def main():
    rows=[]
    for n,nv,flip in ((160,4,False),(320,8,True)):
        for depth,ratio in ((1.,1.),(.75,c.RATIO),(.98,c.RATIO),(1.,c.RATIO),(1.02,c.RATIO),(1.25,c.RATIO)):
            z=run(depth,ratio,n,nv,flip);rows.append(z);print(z,flush=True)
        fe.save_csv('warping_reference.csv',rows)
if __name__=='__main__':main()
