import argparse,csv,hashlib,json,os,sys
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator,MaxNLocator,LogLocator
from PIL import Image
A=argparse.ArgumentParser()
A.add_argument('reproduction',type=Path)
A.add_argument('--out',type=Path,default=Path(__file__).parent)
a=A.parse_args(); ROOT=a.reproduction.resolve(); O=a.out.resolve()
sys.path.insert(0,str(ROOT/'src'))
O.mkdir(exist_ok=True)
new=O/'revised';old=O/'original';new.mkdir(exist_ok=True);old.mkdir(exist_ok=True)
names=['fig1_geometry','fig2_nonlinear_history','fig3_local_intervals']
common={'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'mathtext.fontset':'dejavusans','font.size':7,'axes.labelsize':7.2,
 'axes.titlesize':7.4,'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.65,
 'xtick.direction':'in','ytick.direction':'in','xtick.major.size':3,'ytick.major.size':3,
 'legend.frameon':False,'legend.fontsize':6.8,'savefig.facecolor':'white'}
plt.rcParams.update(common)
def save(f,p):
    f.savefig(new/(p+'.pdf'),dpi=600)
    f.savefig(new/(p+'.svg'))
    f.savefig(new/(p+'.png'),dpi=450)
    f.savefig(new/(p+'.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(f)
blue='#007987'; brown='#a9522f'; purple='#79588c'; gray='#58585b'; pale='#d1d4d8'
# Geometry uses the existing, independently verified FE field and mesh generator.
src=(ROOT/'scripts'/'make_figures.py').read_text()
head='\n'.join(src.splitlines()[:12])
geom=src[src.index('def geom():'):src.index('from matplotlib.lines import Line2D')]
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from types import SimpleNamespace
from kernels import HierarchicalP3FEM
def label(ax,letter,title):
    ax.set_title(title,loc='left',pad=5,x=.071,fontweight='regular')
    ax.text(0,1.018,letter,transform=ax.transAxes,fontsize=8.6,fontweight='bold',va='bottom')
geom=geom.replace("figsize=(7.25,3.45),layout='constrained'","figsize=(183/25.4,101/25.4)")
geom=geom.replace("gs=f.add_gridspec(2,2,width_ratios=[.83,1.38])","gs=f.add_gridspec(2,2,width_ratios=[.79,1.32])")
geom=geom.replace("a=f.add_subplot(gs[:,0]); b=f.add_subplot(gs[0,1]); c=f.add_subplot(gs[1,1])",
    "c=f.add_axes([.12,.535,.745,.392]); a=f.add_axes([.057,.133,.30,.292]); b=f.add_axes([.422,.122,.555,.304])")
geom=geom.replace("a.add_collection(LineCollection(p[ee],color='#8794a0',lw=.12,alpha=.48))","a.add_collection(LineCollection(p[ee],color='#78828a',lw=.11,alpha=.41))")
geom=geom.replace("a.add_collection(LineCollection(curve,color='#193e5a',lw=.60))","a.add_collection(LineCollection(curve,color='#007987',lw=.90))")
geom=geom.replace("label(a,'a','Curved twin inclusions')","label(a,'b','Fitted twin-inclusion mesh')")
geom=geom.replace("'#84909a',lw=.19,alpha=.52","'#77868a',lw=.16,alpha=.36")
geom=geom.replace("paint_roi(b,['#181818']*2,True);label(b,'b','Hardening tracks and observation bands')",
    "paint_roi(b,['#234f59','#985135'],True);label(b,'c','Tracks and observation bands');b.set_xlabel('Width (mm)')")
geom=geom.replace("paint_roi(c,['white']*2,False);c.set_xlabel('Width coordinate (mm)');label(c,'c','Reference cell RMS at 5 N m')",
    "paint_roi(c,['white','#ffe39d'],False);label(c,'a','Reference cell RMS shear stress at 5 N m');c.set_xlabel('Width (mm)')")
geom=geom.replace("f.colorbar(c0,ax=c,label='MPa',pad=.02,aspect=14)",
    "c.set_anchor('W'); f.colorbar(c0,cax=f.add_axes([.885,.574,.017,.312]),label='MPa'); b.tick_params(labelsize=6.5)")
exec(compile(geom,'<frozen baseline geometry function>','exec'))
geom()
D=ROOT/'data/recorded'
rec=[json.loads(l) for l in (D/'paired.jsonl').read_text().splitlines()]
assert len(rec)==200
R={(x['run']['n'],x['run']['lamfactor'],x['run']['method']):x for x in rec if x['run']['rep']==1 and x['run']['kind']=='Twin'}
f,axs=plt.subplots(2,2,figsize=(183/25.4,4.45),sharex=True,sharey=True)
f.subplots_adjust(left=.108,right=.981,bottom=.13,top=.83,hspace=.40,wspace=.14)
handles=[Line2D([0],[0],color=blue,marker='o',ms=3.6,label='Schur certificate'),
 Line2D([0],[0],color='#4d4d4d',ls='--',marker='s',mfc='white',ms=3.5,label='Schur reference error'),
 Line2D([0],[0],color=purple,marker='D',ls='none',ms=4.6,label='Newton certificate at stop'),
 Line2D([0],[0],color=brown,ls=':',label=r'$10^{-4}$ target')]
f.legend(handles=handles,ncol=2,loc='upper center',bbox_to_anchor=(.55,.992),columnspacing=2.6)
stop2=[]
for ax,(n,lf),letter in zip(axs.flat,[(192,1),(384,1),(192,4),(384,4)],'abcd'):
    sch=R[n,lf,'Schur']; h=sch['trace']; ny=R[n,lf,'NewtonCurrent']['trace'][-1]
    k=[v['k'] for v in h]
    b=[j['relative_B'] if 0<j['relative_B']<1e250 else np.nan for j in h]
    e=[j['relative_observed_error'] for j in h]
    assert np.all(np.asarray(e)>0) and b[-1]<=1e-4 and 0<ny['relative_B']<=1e-4
    ax.semilogy(k,b,color=blue,marker='o',ms=3.6,lw=1.08,zorder=4)
    ax.semilogy(k,e,color='#4d4d4d',marker='s',mfc='white',ms=3.5,lw=.95,ls='--',zorder=3)
    ax.semilogy([ny['k']],[ny['relative_B']],color=purple,marker='D',ms=4.6,zorder=5)
    ax.scatter([k[-1]],[b[-1]],s=35,facecolors='none',edgecolors=blue,linewidths=.68,zorder=5)
    half=[j['k']+1 for j in h if j.get('alpha',1)<1]
    for x in half: ax.axvline(x,color='#91959a',ls=(0,(1.3,2.3)),lw=.55,zorder=1)
    ax.axhline(1e-4,color=brown,ls=':',lw=.9,zorder=2)
    ax.set(xlim=(-.45,12.35),ylim=(1e-8,3),xticks=np.arange(0,13,2))
    ax.yaxis.set_major_locator(LogLocator(base=10,numticks=6))
    ax.spines[['top','right']].set_visible(False)
    label(ax,letter,f"{sch['run']['dofs']:,} DOFs, "+(r'$\lambda_0$' if lf==1 else r'$4\lambda_0$'))
    stop2.append([n,lf,len(h),k[-1],b[-1],ny['k'],ny['relative_B'],half])
f.supxlabel('Outer iteration',x=.545,y=.035,fontsize=8.5)
f.supylabel('Relative output error or bound',x=.023,y=.472,fontsize=8.5)
save(f,names[1])
raw=json.loads((D/'elastic_history.json').read_text())['fineB'];by={float(k):v for k,v in raw.items()}
with (D/'elastic_stopping.csv').open() as q: ref=list(csv.DictReader(q))
f,ax=plt.subplots(2,3,figsize=(183/25.4,3.56),gridspec_kw={'height_ratios':[1,1.23],'width_ratios':[1,1.26,1]})
f.subplots_adjust(left=.100,right=.978,top=.808,bottom=.135,hspace=.68,wspace=.29)
stops=[]
for j,(da,db,name,limits) in enumerate([(.75,1.25,'Wide difference',(-11,157)),(.98,1.,'Near tie',(-.50,7.1)),(1.,1.,'Equal control',(-.31,.31))]):
    row=next(p for p in ref if p['mesh']=='fineB' and p['region']=='shoulder' and p['rule']=='local' and (float(p['da']),float(p['db']))==(da,db))
    stop=int(row['update_round']);truth=float(row['reference_delta'])
    def plot_diff(axis,m,lo,hi,y,active):
        axis.errorbar(1000*m,y,xerr=[[1000*(m-lo)],[1000*(hi-m)]],fmt='o',color=blue if active else '#8b8e92',
             capsize=2.35,ms=3.5,lw=1.04,zorder=3)
    for k in range(4):
        za,zb=by[da][k]['shoulder'],by[db][k]['shoulder']
        lo,hi,m=zb[1]-za[2],zb[2]-za[1],zb[0]-za[0]
        assert lo-1e-10<=truth<=hi+1e-10 and lo<=m<=hi
        plot_diff(ax[0,j],m,lo,hi,k,k==stop)
        if k==stop:
            for key,expected in [('lo',lo),('hi',hi),('computed_delta',m)]: assert abs(float(row[key])-expected)<1e-10
            assert limits[0]<=1000*lo<=1000*hi<=limits[1] and limits[0]<=1000*truth<=limits[1]
            plot_diff(ax[1,j],m,lo,hi,.62,True)
            stops.append([name,stop,lo,hi,m,truth])
    for i,u in enumerate(ax[:,j]):
        u.axvline(0,ls=(0,(2,2)),color='#383838',lw=.72,zorder=1)
        u.xaxis.set_major_locator(MaxNLocator(4))
        u.spines[['top','right']].set_visible(False)
        if i==1: u.spines['left'].set_visible(False)
        else: u.set(xlim=(-305,455),xticks=[-200,0,200,400])
    label(ax[0,j],'abc'[j],name)
    ax[0,j].set(yticks=range(4),ylim=(3.38,-.38))
    if j==0: ax[0,j].set_ylabel('Update round')
    else: ax[0,j].tick_params(axis='y',labelleft=False)
    ax[1,j].plot(1000*truth,.29,'D',ms=4.0,color=brown,zorder=4)
    ax[1,j].set(title=f'First local stop: round {stop}',xlim=limits,ylim=(.09,.86),yticks=[])
    ax[1,j].text(.04,.93,'Positive interval' if da!=db else 'Interval contains zero',transform=ax[1,j].transAxes,ha='left',va='top',fontsize=6.3)
f.legend(handles=[Line2D([0],[0],color=gray,marker='o',label='Other recorded round'),
    Line2D([0],[0],color=blue,marker='o',label='First local stop / interval'),
    Line2D([0],[0],color=brown,ls='none',marker='D',label='Independent reference')],
    loc='upper center',ncol=3,bbox_to_anchor=(.54,.975),columnspacing=1.5)
f.supxlabel('Shoulder-band stress difference (kPa)',x=.54,y=.041,fontsize=8.5)
save(f,names[2])

print('Vector and raster artwork regenerated.')
