from pathlib import Path
from types import SimpleNamespace
import csv, os
import numpy as np
from scipy.sparse.linalg import splu
from elastic_kernels import *
a,b,L=2.5,10.0,100.0
LAY=SimpleNamespace(width_mm=4.,center_y_mm=lambda:[4.,10.,16.])
OUT=Path(os.environ.get('SCHUR_OUTPUT','output'))
PAIR=[[0,1],[1,2],[2,0]]


def save_csv(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def enrich_points(v,t):
    ed,inv=np.unique(np.sort(t[:,PAIR].reshape(-1,2),axis=1),axis=0,return_inverse=True)
    z=np.vstack((v,v[ed].mean(axis=1)))
    m=(len(v)+inv).reshape(-1,3)
    return z,m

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

def direct(v,t,tag,c):
    F=HierarchicalP3FEM(mesh(v,t,tag,c),nq=8)
    _,r,K=F.evaluate(np.zeros(F.ndof))
    x=splu(K.tocsc()).solve(-r)
    return F,x
