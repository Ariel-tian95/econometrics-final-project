"""E12: add one observed action-history term to the phase-3 likelihood.

This is the original ``run_e12.py`` helper file used by E18.  Its ``main()``
is legacy and depends on files outside this repository; the maintained entry
point for the recovery experiment is ``recovery.py``.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.stats import norm
from e18_model import Model,load,tensors,NAMES

class History(Model):
    def __init__(self,h,zero):
        super().__init__(h); self.zero=zero
    def paths(self,x):
        p2=self.action(x[:3],x[3:6])
        logits=x[6:9][None,:,None]+x[9:12][None,:,None]*self.g[None,None,:]
        logits=logits+x[15]*torch.tensor([0.,1.,1.,1.])[:,None,None]
        p3=torch.softmax(torch.cat([torch.zeros((4,1,len(self.g))),logits],dim=1),dim=1)
        tr=self.eye.expand(4,-1,-1) if self.zero else self.transitions(x[12:15])
        after2=torch.einsum('ak,akl->al',p2*self.initial,tr)
        joint=torch.einsum('ak,abk,bkl->abl',after2,p3,tr).reshape(16,-1)
        mass=joint.sum(1); return mass,joint/mass[:,None]

def expand(v,zero):
    return torch.cat([v[:12],torch.zeros(3),v[12:]]) if zero else v

def fit(m,c,w,starts):
    c,w=tensors(c,w)
    def fun(v):
        t=torch.tensor(v,requires_grad=True)
        a,b=m.eval(expand(t,m.zero),c,w); loss=-(a+b).mean()
        loss.backward()
        return loss.item(),t.grad.numpy().copy()
    rows=[]
    n=len(starts[0]); bounds=[(-8,8)]*12+([(-5,6)]*3 if not m.zero else [])+[(-8,8)]
    for s in starts:
        before=time.perf_counter()
        r=minimize(fun,s,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':250,'ftol':1e-13,'gtol':1e-7,'maxls':30})
        x=expand(torch.tensor(r.x),m.zero).numpy().tolist()
        rows.append(dict(x=x,success=bool(r.success),message=str(r.message),iterations=int(r.nit),seconds=time.perf_counter()-before,loss=float(r.fun),gradient=r.jac.tolist(),boundary=[(NAMES+['history'])[j if not m.zero or j<12 else 15] for j,(lo,hi) in enumerate(bounds) if min(r.x[j]-lo,hi-r.x[j])<1e-6]))
    return min(rows,key=lambda r:r['loss']),rows

@torch.no_grad()
def metric(m,x,c,w):
    z=torch.tensor(x); c1,w1=tensors(c,w); a,b=m.eval(z,c1,w1)
    pm,_=m.paths(z); a2=c.reshape(-1,4,4).sum(2)@pm.reshape(4,4).sum(1).log().numpy()
    return dict(joint_nll=float(-(a+b).mean()), action_nll=float(-a.mean()),
                stage2_action_nll=float(-a2.mean()), stage3_conditional_action_nll=float(-(a.numpy()-a2).mean()),
                winner_nll=float(-b.mean()))

@torch.no_grad()
def probcheck(m,x,counts):
    z=torch.tensor(x); p,_=m.paths(z); assert abs(float(p.sum())-1)<1e-10
    prob=np.zeros(len(counts))
    for h in range(16):
        ok=counts[:,h]>0
        if ok.any():
            _,b=m.eval(z,*tensors(counts[ok],np.full(ok.sum(),h)));prob[ok]+=np.exp(b.numpy())*counts[ok,h]
    err=float(np.max(np.abs(prob-1)));assert err<1e-9
    return err

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,default=Path('e12_results'))
    opt=ap.parse_args();opt.out.mkdir(exist_ok=True,parents=True);torch.set_num_threads(2)
    d,ids,c,w,sha=load(opt.data)
    e10=json.loads(Path('e10_e11_out/report.json').read_text())
    assert sha==e10['data_sha256'] and len(ids)==2000 and len(d)==13917 and c.sum(1).max()<=10
    tr,va=np.split(np.random.default_rng(42).permutation(len(ids)),[1600])
    e09src=e10['profiles'][0]
    x0=np.array(min(e09src['starts'],key=lambda r:r['nll'])['parameters'])
    e07src=json.loads(Path('results.json').read_text())
    e07ref=json.loads(Path('e07_reference.json').read_text())
    xfree=np.array([e07ref['starts'][e07ref['best_index']]['parameters'][k] for k in NAMES])
    models={'zero_no_history':(True,np.r_[x0,0,0,0,0]),'free_no_history':(False,np.r_[xfree,0])}
    m=History(.25,True); base=metric(m,models['zero_no_history'][1],c[va],w[va])
    assert abs(base['joint_nll']-e09src['validation_joint_nll'])<1e-10
    m=History(.25,False); base=metric(m,models['free_no_history'][1],c[va],w[va])
    assert abs(base['joint_nll']-e07src['E09']['E07_validation']['joint_nll'])<1e-10
    z=torch.tensor(np.r_[x0,0,0,0,.25],requires_grad=True); m=History(.25,True); cc,ww=tensors(c[tr[:40]],w[tr[:40]])
    def obj(z):
        a,b=m.eval(z,cc,ww);return -(a+b).mean()
    analytic=torch.autograd.grad(obj(z),z)[0][-1].item()
    diff=torch.zeros_like(z);diff[-1]=1e-5
    numeric=((obj(z+diff)-obj(z-diff))/(2e-5)).item()
    assert abs(analytic-numeric)<1e-7
    runs={}
    best,runs['zero_history']=fit(History(.25,True),c[tr],w[tr],[np.r_[x0,0.],np.r_[x0,.75]])
    models['zero_history']=(True,np.array(best['x']))
    best2,runs['free_history']=fit(History(.25,False),c[tr],w[tr],[np.r_[xfree,best['x'][-1]],np.r_[best['x'][:12],-.2,.4,.8,best['x'][-1]]])
    models['free_history']=(False,np.array(best2['x']))
    data_by_stage=np.sum(c[va],0).reshape(4,4)
    report=dict(sha256=sha,rows=len(d),train=1600,validation=400,seed=42,
                validation_transition_counts=data_by_stage.tolist(),gamma_gradient_check={'analytic':analytic,'finite_difference':numeric},
                models={},runs=runs)
    for label,(zero,x) in models.items():
        m=History(.25,zero)
        gain=[0.]*3 if zero else (norm.pdf(x[12:15])+x[12:15]*norm.cdf(x[12:15])).tolist()
        report['models'][label]=dict(history_coef=x[-1],history_odds_ratio=float(np.exp(x[-1])),
            quality_gains=gain,train=metric(m,x,c[tr],w[tr]),validation=metric(m,x,c[va],w[va]),
            finer_grid_validation_same_parameters=metric(History(.125,zero),x,c[va],w[va]),
            probability_error=probcheck(m,x,c[va]),parameters=dict(zip(NAMES+['history'],x.tolist())))
    for k,r in runs.items():assert any(q['success'] for q in r), k
    for mode in ['zero','free']:
        assert report['models'][mode+'_history']['train']['joint_nll']<=report['models'][mode+'_no_history']['train']['joint_nll']+1e-8
    (opt.out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()

