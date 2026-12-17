import csv, json, statistics as st
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from types import SimpleNamespace
from kernels import HierarchicalP3FEM
ROOT=Path(__file__).resolve().parent.parent
O=ROOT/'new_figures';O.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','font.size':8.6,
 'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.65,'axes.labelsize':8.5,'axes.titlesize':8.5,
 'xtick.direction':'in','ytick.direction':'in','xtick.major.size':3,'ytick.major.size':3,
 'legend.frameon':False,'legend.fontsize':7.2,'lines.linewidth':1.18})
COL={'Schur':'#1f5274','Chord':'#a55a33','Block':'#377961','Newton':'#4b4b4b','NewtonCurrent':'#795581'}
MARK={'Schur':'o','Chord':'s','Block':'D','Newton':'^','NewtonCurrent':'v'}
LABEL={'Schur':'Schur','Chord':'Direct chord','Block':'Block-diag. PCG','Newton':'Newton, frozen cert.','NewtonCurrent':'Newton, current cert.'}
def save(f,p):
    for a,s in [('pdf',None),('png',450)]: f.savefig(O/f'{p}.{a}',dpi=s)
    plt.close(f)
def label(a,l,w):a.set_title(f'({l}) {w}',loc='left',pad=5)
def geom():
    z=np.load(ROOT/'data/recorded/specimen_stress.npz'); Z=z['vertices'];t=z['triangles'];ph=z['phase']
    v=(Z+1)*[10,2.5]; idx=z['p3_dofs'][:,:6]
    ed,inv=np.unique(np.sort(t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0,return_inverse=True)
    mid=(len(Z)+inv).reshape(-1,3)
    M=SimpleNamespace(q=np.where(ph,221.4/230.4,1.),p=np.zeros(7),kappa=.25,xy=np.vstack([Z,Z[ed].mean(axis=1)]),
        tri=np.c_[t,mid],p1=SimpleNamespace(xy=Z,tri=t),index=idx,numfree=int(idx.max()+1))
    F=HierarchicalP3FEM(M,nq=4); x=z['x_reference']
    g=F.stress_field(x);us=np.einsum('ei,eqi->eq',F._local_values(x),F.N)
    gb=221.4/2.6; K=2*gb*2.5**3*10/100*np.sum(us*F.weights)
    assert len(x)==34957 and K>0
    g*=5*gb*1000*2.5/100/K
    values=np.sqrt(np.sum(F.weights*np.sum(g*g,axis=-1),axis=1)/F.weights.sum(axis=1))
    r=np.load(ROOT/'data/inputs/twin_192_1.npz')
    f=plt.figure(figsize=(7.25,3.45),layout='constrained')
    gs=f.add_gridspec(2,2,width_ratios=[.83,1.38])
    a=f.add_subplot(gs[:,0]); b=f.add_subplot(gs[0,1]); c=f.add_subplot(gs[1,1])
    p=r['points']; T=r['tri']; phase=r['phase']; band=r['band']; Zp=p[T[:,:3]]
    a.tripcolor(p[:,0],p[:,1],T[:,:3],facecolors=phase>=0,vmin=0,vmax=4,cmap='Blues',edgecolors='none')
    # Unique shared edges, de-emphasize far-field clutter without dropping geometry.
    ee=np.unique(np.sort(T[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)

    a.add_collection(LineCollection(p[ee],color='#8794a0',lw=.12,alpha=.48))
    # Draw the actual fitted quadratic interface, not just the chord.
    ids=np.where(phase>=0)[0]; neigh={}
    for j,k,m in [(0,1,3),(1,2,4),(2,0,5)]:
        for rr in ids:
            ee=tuple(sorted(T[rr,[j,k]]))
            neigh.setdefault(ee,[]).append((int(T[rr,j]),int(T[rr,k]),int(T[rr,m])))
    curve=[]
    for t3 in neigh.values():
        if len(t3)!=1:continue
        u=np.linspace(0,1,9)[:,None];a0,b0,m0=p[list(t3[0])]
        curve.append((1-u)*(1-2*u)*a0+u*(2*u-1)*b0+4*u*(1-u)*m0)
    a.add_collection(LineCollection(curve,color='#193e5a',lw=.60))
    a.set(xlim=(-.74,.71),ylim=(-.68,.55),xlabel=r'$x_1$',ylabel=r'$x_2$',aspect='equal')
    a.xaxis.set_major_locator(MaxNLocator(4));a.yaxis.set_major_locator(MaxNLocator(4))
    label(a,'a','Curved twin inclusions')
    def paint_roi(ax,colors,is_mesh):
        for txt,rect,ls,col in [('Centre',(9,.65,2,.70),'-',colors[0]),('Shoulder',(10.7,.65,2,.70),'--',colors[1])]:
            ax.add_patch(Rectangle(rect[:2],*rect[2:],fill=False,lw=1.02,ls=ls,ec=col))
        ax.set(xlim=(0,20),ylim=(0,5),aspect='equal',ylabel='Depth (mm)',yticks=[0,2.5,5])
        if is_mesh:
            ax.annotate('Centre',(9.10,1.28),(7.2,2.14),ha='right',fontsize=7.3,arrowprops={'arrowstyle':'-','lw':.48})
            ax.annotate('Shoulder',(12.5,1.29),(13.8,2.12),ha='left',fontsize=7.3,arrowprops={'arrowstyle':'-','lw':.48})
    b.tripcolor(v[:,0],v[:,1],t,facecolors=ph,vmin=0,vmax=2.1,cmap='Blues',edgecolors='none')
    b.add_collection(LineCollection(v[ed],color='#84909a',lw=.19,alpha=.52))
    paint_roi(b,['#181818']*2,True);label(b,'b','Hardening tracks and observation bands')
    c0=c.tripcolor(v[:,0],v[:,1],t,facecolors=values,cmap='cividis',edgecolors='none')
    paint_roi(c,['white']*2,False);c.set_xlabel('Width coordinate (mm)');label(c,'c','Reference cell RMS at 5 N m')
    f.colorbar(c0,ax=c,label='MPa',pad=.02,aspect=14)
    save(f,'fig1_geometry')

from matplotlib.lines import Line2D
D=ROOT/'data/recorded'
geom()
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','font.size':8.6,'pdf.fonttype':42,
    'axes.linewidth':.65,'xtick.direction':'in','ytick.direction':'in','legend.frameon':False,'axes.grid':False})
rec=[json.loads(l) for l in (D/'paired.jsonl').read_text().splitlines()]
r={(x['run']['n'],x['run']['lamfactor'],x['run']['method']):x for x in rec if x['run']['rep']==1 and x['run']['kind']=='Twin'}
red='#a35734'; blue='#214f71'; plum='#765386'
f,axs=plt.subplots(2,2,figsize=(7.13,4.8),sharey=True,layout='constrained')
for a,(n,lf),letter in zip(axs.flat,[(192,1),(384,1),(192,4),(384,4)],'abcd'):
    x=r[n,lf,'Schur']; h=x['trace']
    y=r[n,lf,'NewtonCurrent']['trace']
    kval=[z['k'] for z in h]; bv=[z['relative_B'] if z['relative_B']<1e250 else np.nan for z in h]
    val=[z['relative_observed_error'] for z in h]
    a.semilogy(kval,bv,color=blue,marker='o',ms=3.4,lw=1.02)
    a.semilogy(kval,val,color=blue,ls='--',marker='o',mfc='white',ms=3.1,lw=.92)
    ny=y[-1];a.semilogy([ny['k']],[ny['relative_B']],marker='D',color=plum,ms=4.2)
    for t in h:
        if t.get('alpha',1)<1:a.axvline(t['k']+1,color='#757575',ls=':',lw=.52,zorder=0)
    a.axhline(1e-4,color=red,ls=':',lw=.88)
    lim=12.35 if max(kval)<=12 else max(kval)+.35
    a.set(xlim=(-.25,lim),xlabel='Outer iteration',ylim=(2e-8,3),title=f"({letter}) {x['run']['dofs']:,} DOFs, "+(r'$\lambda_0$' if lf==1 else r'$4\lambda_0$'))
    a.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
    if letter in 'ac': a.set_ylabel('Relative output error or bound')
    a.grid(axis='y',color='#d4d4d4',lw=.35)
axs[0,1].legend(handles=[Line2D([0],[0],color=blue,marker='o',ms=3,label='Schur certificate'),
    Line2D([0],[0],color=blue,marker='o',mfc='white',ls='--',ms=3,label='Schur reference error'),
    Line2D([0],[0],color=plum,marker='D',ls='none',ms=4,label='Newton certificate at stop'),
    Line2D([0],[0],color=red,ls=':',label=r'$10^{-4}$ target')],loc='upper right',fontsize=7)
save(f,'fig2_nonlinear_history')
# Read the stored trajectory; retain a separate first-stop view for near-zero intervals.
raw=json.loads(Path(ROOT/'data/recorded/elastic_history.json').read_text())['fineB']
by={float(k):v for k,v in raw.items()}
ref=list(csv.DictReader(Path(ROOT/'data/recorded/elastic_stopping.csv').open()))
f,ax=plt.subplots(2,3,figsize=(7.1,3.42),layout='constrained',height_ratios=[1.25,1])
for j,(da,db,name,limits) in enumerate([(.75,1.25,'Wide difference',(-.011,.157)),(.98,1.,'Near tie',(-.0005,.0071)),(1.,1.,'Equal control',(-.00031,.00031))]):
    r=next(p for p in ref if p['mesh']=='fineB' and p['region']=='shoulder' and p['rule']=='local' and (float(p['da']),float(p['db']))==(da,db))
    stop=int(r['update_round']); truth=float(r['reference_delta'])
    for k in range(4):
        a,b=by[da][k]['shoulder'],by[db][k]['shoulder']
        lo,hi,m=b[1]-a[2],b[2]-a[1],b[0]-a[0]
        assert lo-1e-10<=truth<=hi+1e-10 and lo<=m<=hi
        for panel,y in [(ax[0,j],k)]+([(ax[1,j],.6)] if k==stop else []):
            kw=dict(fmt='o',color=blue if k==stop else '#777777',capsize=2.2,ms=3.3,lw=.9)
            scale=1000. if j==2 and panel is ax[1,j] else 1.
            panel.errorbar(scale*m,y,xerr=[[scale*(m-lo)],[scale*(hi-m)]],**kw)
    for i,axj in enumerate(ax[:,j]):
        axj.axvline(0,ls=':',color='#222',lw=.65)
        axj.xaxis.set_major_locator(MaxNLocator(4))
        axj.grid(axis='x',color='#e1e1e1',lw=.40)
    ax[0,j].set(title=f"({'abc'[j]}) {name}",yticks=[0,1,2,3],ylim=(3.37,-.37))
    if j==0:ax[0,j].set_ylabel('Update round')
    scale=1000. if j==2 else 1.
    ax[1,j].plot(scale*truth,.3,'D',ms=3.6,color=red)
    ax[1,j].set(title=f'First local stop: round {stop}',xlim=tuple(scale*x for x in limits),ylim=(.13,.82),yticks=[],xlabel='Stress difference (kPa)' if j==2 else 'Stress difference (MPa)')

save(f,'fig3_local_intervals')
