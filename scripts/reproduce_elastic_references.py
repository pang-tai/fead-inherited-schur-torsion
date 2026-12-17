import os
"""Add both bands on the independently assembled fine affine Prandtl grid."""
import csv,itertools
from pathlib import Path
import extended as e
import elastic_timing as u
import compare_depths as c
import numpy as np
from scipy.sparse.linalg import splu
D=Path(os.environ.get('FEAD_OUTPUT',Path(__file__).resolve().parent.parent/'new_results'));D.mkdir(parents=True,exist_ok=True)
rows=[]
for depth in (.75,.98,1.,1.02,1.25):
    v,t,M,F=e.setup(depth,c.RATIO,320,8,False)
    K=u.assemble_linear(F); b=-F.evaluate(np.zeros(F.ndof),False)[1]
    x=splu(K.tocsc()).solve(b)
    res=float(np.linalg.norm(K@x-b)/np.linalg.norm(b))
    assert F.ndof==141337 and res<1e-8 and np.all(F.weights>0)
    kk=c.SC*float(b@x)
    vals={name+'_MPa':c.TORQUE*c.ST*e.obs(v,t,F,name)[0](x)/kk for name in e.REGIONS}
    rows.append(dict(mesh='fineC',depth_mm=depth,contrast=c.RATIO,dofs=F.ndof,stiffness_Nm_rad=kk,relres=res,**vals))
    print(depth,vals,flush=True)
with (D/'fine_elastic_reference.csv').open('x',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
