from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'gauss_time_study'
sys.path.insert(0,str(BASE))
import engine as e
import numpy as np
import torch
import json,time
Original=e.Objective
original_key=e.key
original_ref=e.reference

def prepare():
    f,times,u,_=original_ref(.02,128,32,.0025,True)
    s=np.linspace(0,e.L,2001)
    z=np.column_stack((s,s*0))
    bands=[]
    for t in (np.polynomial.legendre.leggauss(8)[0]+1)/2:
        i=np.searchsorted(times,t)
        alpha=(t-times[i-1])/(times[i]-times[i-1])
        v=f.evaluate((1-alpha)*u[i-1]+alpha*u[i],z)
        center=e.front_stats(z,v)['front_s']
        assert np.isfinite(center)
        bands.append([float(t),center-.3,center+.3])
    e.save_json(HERE/'bands.json',bands)

class TrainingRule(Original):
    def __init__(self,spec):
        super().__init__(spec,ns=128,ne=40)
        ns={'global32':32,'global64':64,'global128':128,'focus64':64}[spec['rule']]
        self.blocks=[]
        bands=json.loads((HERE/'bands.json').read_text())
        z,w=e.gauss_rule(160,56)
        ph,d,_=e.test_arrays(z,8)
        gram=ph.T@(w[:,None]*ph)+sum(d[:,:,j].T@(w[:,None]*d[:,:,j]) for j in range(2))
        chol=np.linalg.cholesky(gram)
        for k,t in enumerate(self.times):
            _,lo,hi=bands[k]
            intervals=[(0,lo,20),(lo,hi,24),(hi,e.L,20)] if spec['rule']=='focus64' else [(0,e.L,ns)]
            zz=[];ww=[]
            for a,b,n in intervals:
                z,w=e.gauss_rule(n,40);z[:,0]=a+(b-a)*z[:,0]/e.L
                zz.append(z);ww.append(w*(b-a)/e.L)
            z=np.concatenate(zz);w=np.concatenate(ww)
            assert len(w)==ns*40 and np.isclose(w.sum(),e.AREA)
            ph,d,_=e.test_arrays(z,8)
            self.blocks.append([torch.tensor(e.solve_triangular(chol,v.T*w,lower=True)) for v in (ph,d[:,:,0],d[:,:,1])])
            self.X[k]=e.tx(z,t,True)
    def parts(self,model,k,method=None):
        self.A=self.blocks[k]
        return super().parts(model,k,method)

def worker(job):
    rule,seed=job
    spec=dict(method='vpinn',system='transient',p=8,nu=.02,adam=3000,lbfgs=1500,rule=rule,seed=seed)
    e.ROOT=HERE;e.key=lambda s:s['rule']+'_'+original_key(s)
    e.Objective=TrainingRule
    try: e.train(spec)
    finally:e.Objective=Original
    def reference(*args):
        e.ROOT=BASE
        try:return original_ref(*args)
        finally:e.ROOT=HERE
    e.reference=reference
    return e.evaluate(spec)['key']

if __name__=='__main__':
    prepare()
    jobs=[(rule,seed) for seed in range(2026,2031) for rule in ('global32','global64','global128','focus64')]
    with ProcessPoolExecutor(4) as pool:
        for name in pool.map(worker,jobs):print(name,flush=True)
    import report
    report.build()
