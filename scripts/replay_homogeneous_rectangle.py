"""Homogeneous rectangular-bar check (§7.1); extracted from the original FEAD precursor."""
import csv, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.sparse.linalg import splu
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from kernels import HierarchicalP3FEM, shape_p2, shape_bubbles
a,b,L=2.5,10.0,100.0
LAY=SimpleNamespace(center_y_mm=lambda:[4.,10.,16.])
PAIR=[[0,1],[1,2],[2,0]]
def section(track):
    xx=np.linspace(0,2*b,41 if track else 21)
    centers=np.asarray(LAY.center_y_mm())
    h=np.zeros(len(xx))
    if track: raise ValueError('homogeneous benchmark only')
    pts=[];tris=[];tags=[];idx={}
    def node(x,z):
        p=(round(x/b-1,14),round(z/a-1,14))
        if p not in idx: idx[p]=len(pts);pts.append(p)
        return idx[p]
    for i in range(len(xx)-1):
        zones=[(0,h[i],0,h[i+1],True,1),(h[i],2*a-h[i],h[i+1],2*a-h[i+1],False,5),(2*a-h[i],2*a,2*a-h[i+1],2*a,True,1)] if track else [(0,2*a,0,2*a,False,5)]
        for lo0,hi0,lo1,hi1,tag,n in zones:
            for k in range(n):
                al,ah=k/n,(k+1)/n
                q=[node(xx[i],lo0+u*(hi0-lo0)) for u in (al,ah)]
                q1=[node(xx[i+1],lo1+u*(hi1-lo1)) for u in (al,ah)]
                for t in ([q[0],q1[0],q1[1]],[q[0],q1[1],q[1]]):
                    if len(set(t))==3:tris.append(t);tags.append(tag)
    return np.asarray(pts),np.asarray(tris),np.asarray(tags)

def enrich_points(v,t):
    ed,inv=np.unique(np.sort(t[:,PAIR].reshape(-1,2),axis=1),axis=0,return_inverse=True)
    z=np.vstack((v,v[ed].mean(axis=1)))
    m=(len(v)+inv).reshape(-1,3)
    return z,m

def refining(v,t,tag):
    z,m=enrich_points(v,t)
    i,j,k=t.T;x,y,w=m.T
    return z,np.vstack([np.c_[i,x,w],np.c_[x,j,y],np.c_[w,y,k],np.c_[x,y,w]]),np.tile(tag,4)

def mesh(v,t,tag,c):
    z,m=enrich_points(v,t)
    tri=np.c_[t,m];bd=np.any(abs(abs(z)-1)<1e-10,axis=1)
    idx=np.full(len(z),-1);idx[~bd]=np.arange((~bd).sum())
    q=np.where(tag,1/c,1.)
    return SimpleNamespace(xy=z,tri=tri,index=idx[tri],numfree=int((~bd).sum()),q=q,kappa=a/b,p=np.zeros(7),p1=SimpleNamespace(xy=v,tri=t))

def derived(F,x,gb):
    loc=F._local_values(x)
    N=F.N
    u=np.einsum('ei,eqi->eq',loc,N) if N.ndim==3 else loc@N.T
    # psi = G_base[MPa]*(theta/L)[1/mm]*a^2[mm^2]*u; T=2 int psi dA
    return float(2*gb*1e3*a**2*a*b/L/1e3*np.sum(u*F.weights))

def stress_mid(F,u,v,t,gb):
    # top midpoint (X,Y)=(0,1); average magnitudes from both adjacent triangles, for theta=1 rad
    p=np.array([0.,1.]); samples=[]
    for e in np.flatnonzero(np.sum(np.isclose(v[t][:,:,1],1),axis=1)==2):
        z=v[t[e]];J=(z[1:]-z[0]).T
        x=np.linalg.solve(J,p-z[0]); lam=np.r_[1-x.sum(),x]
        if np.min(lam)<-1e-12: continue
        _,gp=shape_p2(lam[None,:]); pairs=((0,1),(1,2),(2,0))
        DL=np.array([[-1.,-1.],[1.,0.],[0.,1.]])
        ge=np.array([27*(lam[j]*(2*lam[i]-lam[j])*DL[i]+lam[i]*(lam[i]-2*lam[j])*DL[j]) for i,j in pairs])
        _,gcell=shape_bubbles(lam[None,:],1)
        g=np.vstack((gp[0],ge*F.Nedge_sign[e,:,None],gcell[0]))@np.linalg.inv(J)
        g[:,0]*=a/b
        s=F._local_values(u)[e]@g
        samples.append(np.linalg.norm(s)*gb*1e3*a/L)
    assert len(samples)==2
    return float(np.mean(samples))

def analytic(gb):
    n=np.arange(1,402,2,dtype=float);arg=n*np.pi*b/(2*a)
    jmm4=(16/3)*b*a**3*(1-192*a/(np.pi**5*b)*np.sum(np.tanh(arg)/n**5))
    tau=(2*a-16*a/np.pi**2*np.sum((2*np.exp(-arg)/(1+np.exp(-2*arg)))/n**2))*gb*1e3/L
    return float(jmm4),float(jmm4*gb/L),float(tau)

def direct(v,t,tag,c):
    F=HierarchicalP3FEM(mesh(v,t,tag,c),nq=8)
    _,r,K=F.evaluate(np.zeros(F.ndof))
    x=splu(K.tocsc()).solve(-r)
    return F,x
if __name__=="__main__":
    gb=221.4/(2*1.3)
    j,k,tau=analytic(gb)
    v,t,tag=section(False)
    writer=csv.writer(sys.stdout)
    writer.writerow(["p3_dofs","J_exact_mm4","J_FEM_mm4","J_relative_error","midpoint_relative_error"])
    for i in range(3):
        F,x=direct(v,t,tag,1.)
        kf=derived(F,x,gb)
        writer.writerow([F.ndof,j,kf*L/gb,abs(kf/k-1),abs(stress_mid(F,x,v,t,gb)/tau-1)])
        if i<2: v,t,tag=refining(v,t,tag)
