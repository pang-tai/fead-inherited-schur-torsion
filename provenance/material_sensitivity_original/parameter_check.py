"""Sensitivity counterfactuals: shared layer modulus versus separately perturbed moduli."""
import json
import numpy as np
import extended as e
import compare_depths as c
import run_pilot as fe
import optimized as o
cases={
 'same_nominal':((.98,c.RATIO),(1.,c.RATIO)),
 'separate_A_less':((.98,1.03),(1.,1.06)),
 'separate_A_more':((.98,1.06),(1.,1.03)),
}
scales=[('work',40,1,False),('fineA',80,2,False),('fineB',160,4,True)]
def main():
    rows=[]; hist=[]
    # Implement different case moduli through the original setup hook; do not mutate specimen geometry.
    setup=e.setup
    def make(arg,scale,reg):
        depth,ratio=arg
        old=e.setup
        o.REGION=reg
        try:
            e.setup=lambda d,r,*a:setup(d,ratio,*a)
            s=o.LinearOnly('Schur',depth,scale)
        finally:e.setup=old
        s.check()
        while s.bounds[1]-s.bounds[0]>.001:
            if s.count>=10:raise RuntimeError('certificate width not met')
            s.step()
        hist.append(dict(depth=depth,ratio=ratio,region=reg,mesh=scale[0],hist=s.hist))
        return s.bounds
    for case,(a,b) in cases.items():
        for reg in e.REGIONS:
            for scale in scales:
                ah,bh=make(a,scale,reg),make(b,scale,reg)
                a0=e.baseline(*a,scale)[reg+'_MPa'];b0=e.baseline(*b,scale)[reg+'_MPa'];d=b0-a0
                lc,hc=bh[0]-ah[1],bh[1]-ah[0]
                assert lc-1e-8<=d<=hc+1e-8
                rows.append(dict(case=case,region=reg,mesh=scale[0],depth_A_mm=a[0],depth_B_mm=b[0],
                    ratio_A=a[1],ratio_B=b[1],delta_low_MPa=lc,delta_high_MPa=hc,reference_delta_MPa=d,
                    sign=('positive' if lc>0 else ('negative' if hc<0 else 'unresolved'))))
                print(rows[-1],flush=True)
    fe.save_csv('parameter_counterfactuals.csv',rows)
    (fe.OUT/'counterfactual_histories.json').write_text(json.dumps(hist,indent=2))
if __name__=='__main__':main()
