from __future__ import annotations

import time

import numpy as np

from numpy.polynomial.legendre import leggauss

from scipy.sparse import coo_matrix

from scipy.sparse.linalg import splu, spsolve

DL=np.array([[-1.,-1.],[1.,0.],[0.,1.]])

# Verbatim from nested_enriched_tangent.py

def duffy_rule(nq:int):
    x,w=np.polynomial.legendre.leggauss(nq)
    x=(x+1.)/2.; w=w/2.
    pts=[]; weights=[]
    for i,a in enumerate(x):
        for j,b in enumerate(x):
            r=a; s=(1.-a)*b
            pts.append([1.-r-s,r,s])
            weights.append(w[i]*w[j]*(1.-a))
    return np.asarray(pts),np.asarray(weights)

# Verbatim from nested_enriched_tangent.py

def shape_p2(lam):
    n=len(lam); N=np.empty((n,6)); G=np.empty((n,6,2))
    for k in range(3):
        N[:,k]=lam[:,k]*(2*lam[:,k]-1)
        G[:,k]=(4*lam[:,k]-1)[:,None]*DL[k]
    for j,(i,k) in enumerate(((0,1),(1,2),(2,0)),3):
        N[:,j]=4*lam[:,i]*lam[:,k]
        G[:,j]=4*(lam[:,i,None]*DL[k]+lam[:,k,None]*DL[i])
    return N,G

# Verbatim from nested_enriched_tangent.py

def shape_bubbles(lam, nmodes):
    """Hierarchical interior bubbles b times P_{m}(lambda_0-lambda_1,lambda_1-lambda_2)."""
    if nmodes==0: return np.zeros((len(lam),0)),np.zeros((len(lam),0,2))
    l0,l1,l2=lam.T
    b=27*l0*l1*l2
    gb=27*(l1*l2)[:,None]*DL[0]+27*(l0*l2)[:,None]*DL[1]+27*(l0*l1)[:,None]*DL[2]
    x=l0-l1; y=l1-l2
    gx=DL[0]-DL[1]; gy=DL[1]-DL[2]
    # Nested polynomial sets: dimensions 1, 3, 6, 10 (P0--P3 factors).
    powers=[(0,0),(1,0),(0,1),(2,0),(1,1),(0,2),(3,0),(2,1),(1,2),(0,3)]
    Ns=[]; Gs=[]
    for a,c in powers[:nmodes]:
        xa=np.ones_like(x) if a==0 else x**a
        yc=np.ones_like(y) if c==0 else y**c
        f=xa*yc
        df=np.zeros((len(lam),2))
        if a: df += (a*(x**(a-1))*yc)[:,None]*gx
        if c: df += (c*xa*(y**(c-1)))[:,None]*gy
        Ns.append(b*f)
        Gs.append(gb*f[:,None]+b[:,None]*df)
    return np.column_stack(Ns),np.stack(Gs,axis=1)

# Verbatim from nested_enriched_tangent.py

class NestedBubbleFEM:
    def __init__(self, mesh, nq=8, nmodes=0):
        self.M=mesh; self.nq=nq; self.nmodes=nmodes
        self.lam_ref,self.wref=duffy_rule(nq)
        self.Np,self.Gp=shape_p2(self.lam_ref)
        self.Nb,self.Gb=shape_bubbles(self.lam_ref,nmodes)
        self.N=np.column_stack([self.Np,self.Nb])
        # Isoparametric map is always the original curved P2 map.
        pts=mesh.xy[mesh.tri]
        J=np.einsum('eic, qir -> eqcr',pts,self.Gp)
        det=np.linalg.det(J)
        if np.min(det)<=0: raise ValueError(f'nonpositive curved Jacobian: {np.min(det)}')
        inv=np.linalg.inv(J)
        gradp=np.einsum('qir,eqrc->eqic',self.Gp,inv)
        gradb=np.einsum('qir,eqrc->eqic',self.Gb,inv)
        grad=np.concatenate([gradp,gradb],axis=2)
        D=grad.copy(); D[:,:,:,0]*=mesh.kappa
        self.D=D
        self.weights=det*self.wref[None,:]
        self.points=np.einsum('qi,eic->eqc',self.Np,pts)
        self.ne=len(mesh.tri); self.np2=mesh.numfree; self.ndof=self.np2+self.ne*nmodes
        self.dofs=np.full((self.ne,6+nmodes),-1,dtype=int)
        self.dofs[:,:6]=mesh.index
        if nmodes:
            self.dofs[:,6:]=self.np2+np.arange(self.ne*nmodes).reshape(self.ne,nmodes)
        self.valid=self.dofs>=0
        self.q=mesh.q[:,None]
        self.lam=float(mesh.p[4])
        self.qmin=float(np.min(mesh.q))
        self._A=None
    def _local_values(self,x):
        loc=np.zeros(self.dofs.shape)
        loc[self.valid]=x[self.dofs[self.valid]]
        return loc
    def evaluate(self,x, need_hess=True):
        loc=self._local_values(x)
        disp=np.einsum('ei,qi->eq',loc,self.N)
        g=np.einsum('ei,eqic->eqc',loc,self.D)
        rho=np.linalg.norm(g,axis=2)
        q=self.q
        coef=q+self.lam*q*q*rho
        energy=float(np.sum(self.weights*(.5*q*rho*rho+(self.lam/3)*q*q*rho**3-2*disp)))
        flux=coef[:,:,None]*g
        lr=np.einsum('eq,eqc,eqic->ei',self.weights,flux,self.D)-np.einsum('eq,qi->ei',2*self.weights,self.N)
        rr=np.zeros(self.ndof)
        np.add.at(rr,self.dofs[self.valid],lr[self.valid])
        if not need_hess: return energy,rr
        H=coef[:,:,None,None]*np.eye(2)[None,None,:,:]
        fac=(self.lam*q*q/np.maximum(rho,1e-14))[:,:,None,None]
        H=H+fac*g[:,:,:,None]*g[:,:,None,:]
        lh=np.einsum('eq,eqia,eqab,eqjb->eij',self.weights,self.D,H,self.D)
        rows=np.broadcast_to(self.dofs[:,:,None],lh.shape)
        cols=np.broadcast_to(self.dofs[:,None,:],lh.shape)
        mask=(rows>=0)&(cols>=0)
        K=coo_matrix((lh[mask],(rows[mask],cols[mask])),shape=(self.ndof,self.ndof)).tocsr()
        return energy,rr,K
    def stiffness_zero(self):
        if self._A is None:
            self._A=self.evaluate(np.zeros(self.ndof),True)[2].tocsc()
        return self._A
    def stress_field(self,x):
        loc=self._local_values(x)
        g=np.einsum('ei,eqic->eqc',loc,self.D)
        return np.stack([g[:,:,1],-g[:,:,0]],axis=-1)
    def stress_norm(self,x,band):
        s=self.stress_field(x)
        return float(np.sqrt(np.sum(self.weights[band]*np.sum(s[band]**2,axis=-1))))
    def solve(self,x0=None,rtol=2e-10,maxiter=30):
        x=np.zeros(self.ndof) if x0 is None else np.asarray(x0,float).copy()
        fref=max(np.linalg.norm(self.evaluate(np.zeros(self.ndof),False)[1]),1e-14)
        hist=[]; t0=time.process_time()
        for it in range(maxiter):
            E,r,K=self.evaluate(x,True); rel=np.linalg.norm(r)/fref; hist.append(rel)
            if rel<=rtol: break
            lu=splu(K.tocsc()); z=lu.solve(r); rz=float(r@z); a=1.
            for _ in range(30):
                En,_=self.evaluate(x-a*z,False)
                if En<=E-1e-4*a*rz+1e-14: break
                a*=.5
            else: raise RuntimeError(f'Armijo failed at relres={rel:.3e}')
            x-=a*z
        E,r=self.evaluate(x,False); rel=np.linalg.norm(r)/fref
        return x,dict(converged=bool(rel<=rtol),relres=float(rel),iters=len(hist)-1,cpu_s=time.process_time()-t0,energy=E,history=hist)

# Verbatim from hierarchical_p3_audit.py

class HierarchicalP3FEM(NestedBubbleFEM):
    def __init__(self,mesh,nq=8,marked=None):
        self.M=mesh; self.nq=nq; self.nmodes=0
        self.lam_ref,self.wref=duffy_rule(nq)
        lam=self.lam_ref
        Np,Gp=shape_p2(lam)
        # One cubic hierarchical edge mode on each edge.
        edge_pairs=((0,1),(1,2),(2,0))
        Ne=np.empty((len(lam),3)); Ge=np.empty((len(lam),3,2))
        for k,(i,j) in enumerate(edge_pairs):
            a=lam[:,i]; b=lam[:,j]
            Ne[:,k]=27*a*b*(a-b)
            Ge[:,k]=27*(b*(2*a-b))[:,None]*DL[i]+27*(a*(a-2*b))[:,None]*DL[j]
        Nb,Gb=shape_bubbles(lam,1)
        self.N=np.column_stack([Np,Ne,Nb])
        pts=mesh.xy[mesh.tri]
        J=np.einsum('eic,qir->eqcr',pts,Gp)
        det=np.linalg.det(J)
        if np.min(det)<=0:raise ValueError('nonpositive curved P2 Jacobian')
        inv=np.linalg.inv(J)
        gradp=np.einsum('qir,eqrc->eqic',Gp,inv)
        grade=np.einsum('qir,eqrc->eqic',Ge,inv)
        gradb=np.einsum('qir,eqrc->eqic',Gb,inv)
        grad=np.concatenate([gradp,grade,gradb],axis=2)
        D=grad.copy();D[:,:,:,0]*=mesh.kappa
        self.D=D;self.weights=det*self.wref[None,:]
        self.points=np.einsum('qi,eic->eqc',Np,pts)
        self.ne=len(mesh.tri);self.np2=mesh.numfree
        # Unique base edges and a global orientation for each edge mode.
        base=mesh.p1.tri;xy=mesh.p1.xy
        all_edges=np.stack([base[:,[0,1]],base[:,[1,2]],base[:,[2,0]]],axis=1)
        flat=np.sort(all_edges.reshape(-1,2),axis=1)
        edges,back=np.unique(flat,axis=0,return_inverse=True)
        edge_ids=back.reshape(self.ne,3)
        ep=xy[edges]
        tol=2e-10
        x0,y0=ep[:,0,0],ep[:,0,1];x1,y1=ep[:,1,0],ep[:,1,1]
        boundary=((np.abs(x0-1)<tol)&(np.abs(x1-1)<tol))|((np.abs(x0+1)<tol)&(np.abs(x1+1)<tol))|((np.abs(y0-1)<tol)&(np.abs(y1-1)<tol))|((np.abs(y0+1)<tol)&(np.abs(y1+1)<tol))
        if marked is None:
            active_cells=np.ones(self.ne,dtype=bool)
        else:
            active_cells=np.zeros(self.ne,dtype=bool); active_cells[np.asarray(marked,int)]=True
        active_edges=np.zeros(len(edges),dtype=bool)
        if marked is None: active_edges[:]=True
        else: active_edges[np.unique(edge_ids[active_cells].ravel())]=True
        active_edges &= ~boundary
        edge_dofs=np.full(len(edges),-1,dtype=int)
        ninterior=int(active_edges.sum())
        edge_dofs[active_edges]=self.np2+np.arange(ninterior)
        local_edge_dofs=edge_dofs[edge_ids]
        start=base[:,[0,1,2]];end=base[:,[1,2,0]]
        signs=np.where(start<end,1.,-1.)
        self.N[:,3:6]=self.N[:,3:6] # local edge mode signs applied to basis below
        self.Nedge_sign=signs
        bubble_dofs=np.full(self.ne,-1,dtype=int)
        nmarked=int(active_cells.sum())
        bubble_dofs[active_cells]=self.np2+ninterior+np.arange(nmarked)
        self.dofs=np.column_stack([mesh.index,local_edge_dofs,bubble_dofs[:,None]])
        self.valid=self.dofs>=0
        # Apply the orientation sign to the local edge basis and gradients.
        self.N[:,3:6] # reference basis shared; local sign is element-dependent
        self.Ne_local=np.broadcast_to(Ne[None,:,:],(self.ne,)+Ne.shape)*signs[:,None,:]
        self.Ge_local=np.broadcast_to(Ge[None,:,:,:],(self.ne,)+Ge.shape)*signs[:,None,:,None]
        self.Nlocal=np.concatenate([np.broadcast_to(Np[None,:,:],(self.ne,)+Np.shape),self.Ne_local,
                                    np.broadcast_to(Nb[None,:,:],(self.ne,)+Nb.shape)],axis=2)
        grad_local=np.concatenate([gradp,grade,gradb],axis=2)
        # Map edge-reference gradients with J^{-1}, then apply global orientation.
        grade_physical=grade*signs[:,None,:,None]
        grad_local=np.concatenate([gradp,grade_physical,gradb],axis=2)
        Dloc=grad_local.copy();Dloc[:,:,:,0]*=mesh.kappa
        self.D=Dloc
        self.q=mesh.q[:,None];self.lam=float(mesh.p[4]);self.qmin=float(np.min(mesh.q));self._A=None
        # Override shape values in the base evaluate method.
        self.N=self.Nlocal
        self.ndof=self.np2+ninterior+nmarked
        self.ne_interior_edges=ninterior
        self.marked_elements=np.where(active_cells)[0]
        self.edges=edges;self.edge_ids=edge_ids;self.edge_boundary=boundary

    def _local_values(self,x):
        loc=np.zeros(self.dofs.shape)
        loc[self.valid]=x[self.dofs[self.valid]]
        return loc

    def evaluate(self,x,need_hess=True):
        loc=self._local_values(x)
        disp=np.einsum('ei,eqi->eq',loc,self.Nlocal)
        g=np.einsum('ei,eqic->eqc',loc,self.D)
        rho=np.linalg.norm(g,axis=2);q=self.q
        coef=q+self.lam*q*q*rho
        energy=float(np.sum(self.weights*(.5*q*rho*rho+(self.lam/3)*q*q*rho**3-2*disp)))
        flux=coef[:,:,None]*g
        lr=np.einsum('eq,eqc,eqic->ei',self.weights,flux,self.D)-np.einsum('eq,eqi->ei',2*self.weights,self.Nlocal)
        rr=np.zeros(self.ndof);np.add.at(rr,self.dofs[self.valid],lr[self.valid])
        if not need_hess:return energy,rr
        H=coef[:,:,None,None]*np.eye(2)[None,None,:,:]
        fac=(self.lam*q*q/np.maximum(rho,1e-14))[:,:,None,None]
        H=H+fac*g[:,:,:,None]*g[:,:,None,:]
        lh=np.einsum('eq,eqia,eqab,eqjb->eij',self.weights,self.D,H,self.D)
        rows=np.broadcast_to(self.dofs[:,:,None],lh.shape);cols=np.broadcast_to(self.dofs[:,None,:],lh.shape)
        mask=(rows>=0)&(cols>=0)
        K=coo_matrix((lh[mask],(rows[mask],cols[mask])),shape=(self.ndof,self.ndof)).tocsr()
        return energy,rr,K

# Verbatim from full_p3_schur_reusable_tangent.py

def embed_index(local,full):
    idx=-np.ones(local.ndof,dtype=int);ok=local.dofs>=0;idx[local.dofs[ok]]=full.dofs[ok]
    assert (idx>=0).all() and len(np.unique(idx))==len(idx)
    return idx

# Verbatim from full_p3_schur_reusable_tangent.py

def element_tangent_matrices(FE,xref):
    loc=FE._local_values(xref);g=np.einsum('ei,eqic->eqc',loc,FE.D);rho=np.linalg.norm(g,axis=2)
    q=FE.q;lam=FE.lam
    H=(q+lam*q*q*rho)[:,:,None,None]*np.eye(2)[None,None,:,:]
    H+=(lam*q*q/np.maximum(rho,1e-14))[:,:,None,None]*g[:,:,:,None]*g[:,:,None,:]
    Ke=np.einsum('eq,eqia,eqab,eqjb->eij',FE.weights,FE.D,H,FE.D,optimize=True)
    c0=float(np.max(1.+2.*lam*q*rho))
    return Ke,c0

# Verbatim from full_p3_schur_reusable_tangent.py

def reference_local_schur(FE, inactive_bits):
    """Reference-element Schur matrix for one inactive cubic-mode pattern."""
    lam=FE.lam_ref;Gp=shape_p2(lam)[1];DL=np.array([[-1.,-1.],[1.,0.],[0.,1.]])
    pairs=((0,1),(1,2),(2,0));Ge=np.empty((len(lam),3,2))
    for k,(i,j) in enumerate(pairs):
        a=lam[:,i];b=lam[:,j]
        Ge[:,k]=27*(b*(2*a-b))[:,None]*DL[i]+27*(a*(a-2*b))[:,None]*DL[j]
    Gb=shape_bubbles(lam,1)[1]
    G=np.concatenate([Gp,Ge,Gb],axis=1)
    Kref=np.einsum('q,qic,qjc->ij',FE.wref,G,G,optimize=True)
    ii=6+np.asarray(inactive_bits,int)
    ia=np.array([1,2,3,4,5]+[j for j in range(6,10) if j not in ii],int)
    Kaa=Kref[np.ix_(ia,ia)];Kai=Kref[np.ix_(ia,ii)];Kii=Kref[np.ix_(ii,ii)]
    X=np.linalg.solve(Kaa,Kai);S=Kii-Kai.T@X;S=.5*(S+S.T)
    eig=np.linalg.eigvalsh(S)
    return S,float(eig[0])

# Verbatim from full_p3_schur_reusable_tangent.py

def assemble_blocks(FE,FL,xref_full,lower_mode='reference'):
    """Assemble exact K0 blocks and a certified lower preconditioner L >= D.

    In reference mode, the local Schur lower bound is obtained from a
    reference-element Schur matrix and a quadrature-point metric lower bound.
    This avoids per-element dense Schur factorizations.
    """
    active_idx=embed_index(FL,FE);mask=np.zeros(FE.ndof,bool);mask[active_idx]=True
    inactive_ids=np.flatnonzero(~mask);invmap=-np.ones(FE.ndof,int);invmap[inactive_ids]=np.arange(len(inactive_ids))
    na=FL.ndof;ni=len(inactive_ids);Ke_all,c0=element_tangent_matrices(FE,xref_full)
    full_inactive=invmap[FE.dofs]
    full_inactive[FE.dofs<0]=-1
    cmask=(FL.dofs[:,:,None]>=0)&(full_inactive[:,None,:]>=0)
    ce,ci,cj=np.nonzero(cmask)
    C=coo_matrix((Ke_all[ce,ci,cj],(FL.dofs[ce,ci],full_inactive[ce,cj])),shape=(na,ni)).tocsr();C.sum_duplicates()
    imask=(full_inactive[:,:,None]>=0)&(full_inactive[:,None,:]>=0)
    ae,ai,aj=np.nonzero(imask)
    Aii=coo_matrix((Ke_all[ae,ai,aj],(full_inactive[ae,ai],full_inactive[ae,aj])),shape=(ni,ni)).tocsr();Aii.sum_duplicates()
    inactive_cubic=(FE.dofs[:,6:10]>=0)&(FL.dofs[:,6:10]<0)
    codes=inactive_cubic.astype(np.int8)@np.array([1,2,4,8],dtype=np.int8)
    Lr=[];Lc=[];Lv=[];D=np.zeros(ni);Pdiag=np.zeros(ni);lmins=[]
    if lower_mode=='reference':
        # Quadrature-defined metric lower bound: K_T(x0) >= alpha_T K_ref.
        pts=FE.M.xy[FE.M.tri];Gp=shape_p2(FE.lam_ref)[1]
        J=np.einsum('eic,qir->eqcr',pts,Gp);det=np.linalg.det(J);inv=np.linalg.inv(J)
        Tmap=np.zeros_like(inv);Tmap[...,0,:]=FE.M.kappa*inv[...,0,:];Tmap[...,1,:]=inv[...,1,:]
        smin=np.linalg.svd(Tmap,compute_uv=False)[...,-1]
        alpha=FE.q[:,0]*np.min(det*smin*smin,axis=1)
        ref_cache={}
        for code in np.unique(codes):
            if code==0:continue
            bits=[j for j in range(4) if code&(1<<j)]
            Sref,lmin=reference_local_schur(FE,bits);ref_cache[int(code)]=(Sref,lmin)
            eids=np.flatnonzero(codes==code);ii=6+np.asarray(bits,int)
            gids=FE.dofs[eids[:,None],ii[None,:]];gmap=invmap[gids]
            signs=FE.Nedge_sign[eids]
            fullsign=np.column_stack([np.ones((len(eids),6)),signs,np.ones(len(eids))])
            si=fullsign[:,ii]
            Ss=alpha[eids,None,None]*Sref[None,:,:]*si[:,:,None]*si[:,None,:]
            lam=alpha[eids]*lmin
            for j in range(len(ii)):
                np.add.at(D,gmap[:,j],lam);np.add.at(Pdiag,gmap[:,j],alpha[eids]*np.diag(Sref)[j])
            Lr.append(np.broadcast_to(gmap[:,:,None],Ss.shape).ravel())
            Lc.append(np.broadcast_to(gmap[:,None,:],Ss.shape).ravel())
            Lv.append(Ss.ravel());lmins.append(lam)
    elif lower_mode=='actual':
        for code in np.unique(codes):
            if code==0:continue
            eids=np.flatnonzero(codes==code);bits=np.array([j for j in range(4) if code&(1<<j)],int);ii=6+bits
            ia=np.array([1,2,3,4,5]+[j for j in range(6,10) if j not in ii],int);Ke=Ke_all[eids]
            Kaa=Ke[:,ia][:,:,ia];Kai=Ke[:,ia][:,:,ii];Kii=Ke[:,ii][:,:,ii]
            X=np.linalg.solve(Kaa,Kai);S=Kii-np.swapaxes(Kai,1,2)@X;S=.5*(S+np.swapaxes(S,1,2))
            eig=np.linalg.eigvalsh(S);lam=eig[:,0]-2e-11*np.maximum(np.linalg.norm(S,axis=(1,2)),1.)
            gids=FE.dofs[eids[:,None],ii[None,:]];gmap=invmap[gids]
            for j in range(len(ii)):
                np.add.at(D,gmap[:,j],lam);np.add.at(Pdiag,gmap[:,j],S[:,j,j])
            Lr.append(np.broadcast_to(gmap[:,:,None],S.shape).ravel());Lc.append(np.broadcast_to(gmap[:,None,:],S.shape).ravel());Lv.append(S.ravel());lmins.append(lam)
    else:raise ValueError(lower_mode)
    if Lr:
        L=coo_matrix((np.concatenate(Lv),(np.concatenate(Lr),np.concatenate(Lc))),shape=(ni,ni)).tocsr();L.sum_duplicates()
        lmins=np.concatenate(lmins)
    else:L=coo_matrix((ni,ni)).tocsr();lmins=np.array([])
    if ni and np.any(D<=0):raise RuntimeError('nonpositive Schur lower diagonal')
    return active_idx,inactive_ids,C,Aii,L,D,Pdiag,lmins,c0

# Verbatim from full_p3_schur_reusable_tangent.py

class CertifiedBlockSchur:
    def __init__(self,FE,FL,xref_full,eta=.1,maxit=300,lower_mode='actual',preconditioner='fullL',inherited_lu=None,inherited_Aaa=None):
        self.FE=FE;self.FL=FL;self.eta=eta;self.maxit=maxit
        t=time.process_time();self.active_idx,self.inactive_ids,self.C,self.Aii,self.L,self.D,self.Pdiag,self.lmins,self.c0=assemble_blocks(FE,FL,xref_full,lower_mode);self.block_assembly_cpu=time.process_time()-t
        self.preconditioner=preconditioner
        xref_active=xref_full[self.active_idx]
        t=time.process_time()
        if inherited_lu is not None:
            if inherited_Aaa is None: raise ValueError('Inherited factor needs the original SPD active matrix')
            self.Aaa=inherited_Aaa.tocsc(); self.lu_a=inherited_lu
            self.inherited_factor=True
        else:
            _,_,Kaa=FL.evaluate(xref_active,True);self.Aaa=Kaa.tocsc();self.lu_a=splu(self.Aaa)
            self.inherited_factor=False
        self.factor_active_cpu=time.process_time()-t
        t=time.process_time();self.lu_L=splu(self.L.tocsc()) if len(self.inactive_ids) and preconditioner=='fullL' else None;self.factor_prec_cpu=time.process_time()-t
        self.na=FL.ndof;self.ni=len(self.inactive_ids)
    def sigma_mv(self,y):return self.Aii@y-self.C.T@self.lu_a.solve(self.C@y)
    def solve(self,rhs):
        if not np.any(rhs):
            return np.zeros_like(rhs),0.,dict(iterations=0,gap=0.)
        ra=rhs[self.active_idx];ri=rhs[self.inactive_ids];xa0=self.lu_a.solve(ra);active=float(ra@xa0)
        if not self.ni:
            p=np.zeros(self.FE.ndof);p[self.active_idx]=xa0
            return p,self.c0*active,dict(iterations=0,gap=0.,q_lower=0.,q_upper=0.,slope=float(rhs@p),pAp=active)
        d=ri-self.C.T@xa0;y=np.zeros_like(d);r=d.copy();z=(self.lu_L.solve(r) if self.preconditioner=='fullL' else r/self.Pdiag);pdir=z.copy();rz=float(r@z)
        for k in range(self.maxit+1):
            Sy=self.sigma_mv(y);s=d-Sy;gap=max(float(s@self.lu_L.solve(s)),0.) if self.lu_L is not None else max(float(np.sum(s*s/self.D)),0.)
            qlower=2*float(d@y)-float(y@Sy);qupper=max(qlower+gap,0.)
            xa=xa0-self.lu_a.solve(self.C@y);p=np.zeros(self.FE.ndof);p[self.active_idx]=xa;p[self.inactive_ids]=y
            slope=float(rhs@p);pAp=slope-float(y@s)
            if pAp>0 and gap<=self.eta*self.eta*pAp:
                return p,self.c0*(active+qupper),dict(iterations=k,gap=gap,q_lower=qlower,q_upper=qupper,
                    slope=slope,pAp=pAp,schur_relres=float(np.linalg.norm(s)/max(np.linalg.norm(d),1e-300)))
            if k==self.maxit:break
            Sp=self.sigma_mv(pdir);den=float(pdir@Sp)
            if den<=0:raise RuntimeError(f'non-SPD Schur operator {den}')
            alpha=rz/den;y+=alpha*pdir;r-=alpha*Sp;z=(self.lu_L.solve(r) if self.preconditioner=='fullL' else r/self.Pdiag);rznew=float(r@z)
            beta=rznew/max(rz,1e-300);pdir=z+beta*pdir;rz=rznew
        raise RuntimeError('certified Schur solve failed to meet inexactness condition')

# Verbatim from full_p3_schur_reusable_tangent.py

def armijo(FE,x,p,E,slope):
    a=1.
    for bt in range(40):
        En,_=FE.evaluate(x-a*p,False)
        if En<=E-1e-4*a*slope+1e-14:return a,bt
        a*=.5
    raise RuntimeError('Armijo failed')

# Verbatim from full_p3_schur_reusable_tangent.py

def solve_schur_chord(FE,solver,x0,band,eps=5e-3,maxit=50):
    if not np.any(band):
        raise ValueError("Empty stress band")
    t=time.process_time();x=x0.copy();hist=[];backs=0;pcg_total=0
    for it in range(maxit+1):
        E,r=FE.evaluate(x,False);p,dualub,sm=solver.solve(r);pcg_total+=sm['iterations']
        B=np.sqrt(max(dualub,0.)/FE.qmin);stress=FE.stress_norm(x,band);ratio=B/max(stress-B,1e-30)
        hist.append(dict(iter=it,stress=stress,B=B,ratio=ratio,pcg=sm['iterations'],gap=sm['gap']))
        if stress>B and ratio<=eps:
            return x,dict(cpu=time.process_time()-t,iterations=it,pcg_total=pcg_total,backtracks=backs,
                certificate=ratio,B=B,stress=stress,history=hist)
        if it==maxit:break
        slope=float(r@p)
        if slope<=0:raise RuntimeError('Schur direction not descending')
        a,bt=armijo(FE,x,p,E,slope);backs+=bt;x-=a*p
    raise RuntimeError(f'Schur chord failed; last={hist[-1]}')

# Verbatim from full_p3_inherited_schur.py

def coarse_two_steps_retain_factor(H0,x):
    """Two P2 Newton steps; retain K_h(x_ref) factor from the second step."""
    x=x.copy();t=time.process_time();x_ref=None;lu_ref=None;K_ref=None;backtracks=0
    for k in range(2):
        E,r,K=H0.evaluate(x,True);lu=splu(K.tocsc())
        if k==1:x_ref=x.copy();lu_ref=lu;K_ref=K
        p=lu.solve(r);slope=float(r@p);a=1.
        for bt in range(40):
            En,_=H0.evaluate(x-a*p,False)
            if En<=E-1e-4*a*slope+1e-14:break
            a*=.5;backtracks+=1
        else:raise RuntimeError('coarse Armijo failure')
        x-=a*p
    return x,x_ref,lu_ref,K_ref,dict(cpu=time.process_time()-t,backtracks=backtracks)
