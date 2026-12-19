"""E18: continuous independent simulated contests, frozen E12 estimator.

The original E18 code was supplied in ``contest_E18_recovery.zip``.  This
entry point keeps its simulation and estimation logic; the only changes are
relative paths and an explicit ``--e16-report`` argument (the original read a
hard-coded ``full_report.json`` from the current directory).
"""
import argparse, json, time, platform
from pathlib import Path
import numpy as np
import torch
from scipy.special import softmax
from scipy.stats import norm
from e18_model import load, NAMES
from e18_estimate import History, fit, metric, probcheck

def gains(x):
    m=np.asarray(x)[12:15];return norm.pdf(m)+m*norm.cdf(m)

def simulate(x,sizes,seed):
    rng=np.random.default_rng(seed);n=int(sizes.sum());q=rng.normal(size=n)
    def choose(q,alpha,beta,history):
        p=softmax(np.column_stack([np.zeros(n),alpha[None,:]+q[:,None]*beta[None,:]+history[:,None]]),axis=1)
        return np.minimum((rng.random(n)[:,None]>np.cumsum(p,axis=1)).sum(1),3)
    def advance(q,a):
        mu=np.r_[0,x[12:15]][a];return q+np.where(a>0,np.maximum(0,mu+rng.normal(size=n)),0)
    a2=choose(q,x[:3],x[3:6],np.zeros(n));q=advance(q,a2)
    a3=choose(q,x[6:9],x[9:12],x[15]*(a2!=0));q=advance(q,a3)
    paths=4*a2+a3;starts=np.r_[0,np.cumsum(sizes)];c=[];w=[]
    for l,r in zip(starts[:-1],starts[1:]):
        c.append(np.bincount(paths[l:r],minlength=16));w.append(paths[l+np.argmax(q[l:r])])
    return np.array(c),np.array(w)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('out'))
    p.add_argument('--e16-report',type=Path,default=Path('results/E16_fine_grid_report.json'))
    p.add_argument('--scenario',choices=['data_like','weak_gain'],required=True)
    p.add_argument('--seeds',nargs='+',type=int,required=True)
    args=p.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter();torch.set_num_threads(2)
    d,ids,c,w,sha=load(args.data);assert sha=='4bc1c942dd760d07d793eb7f0547a34d9ed382d8a933cdd521cc429a0d894aa0' and len(ids)==2000 and len(d)==13917
    full=json.loads(args.e16_report.read_text(encoding='utf-8'));truth=np.array(full['runs'][-1]['best']['x']);m=History(.25,False);fine=History(.125,False)
    check=metric(fine,truth,c,w);assert abs(check['joint_nll']-full['runs'][-1]['best']['loss'])<1e-8
    weak=truth.copy();weak[12:15]=[-.9,-1.2,-.7]
    # Freeze blind starts independently of simulated truth and observations.
    s1=np.r_[[-1.]*3,[.35]*3,[-.6]*3,[.35]*3,[.4]*3,.3]
    s2=np.r_[[-.7]*3,[-.4]*3,[-.7]*3,[-.3]*3,[1.]*3,.7]
    sz=np.r_[[-1.]*3,[.65]*3,[-.6]*3,[.65]*3,[-4.8]*3,.3]
    label=args.scenario;theta=truth if label=='data_like' else weak
    for seed in args.seeds:
        c1,w1=simulate(theta,c.sum(1),seed);assert c1.sum()==len(d)
        starts=[s1,s2]+([sz] if seed in [101,202,711,822] else [])
        _,runs=fit(m,c1,w1,starts);successes=[x for x in runs if x['success']];best=min(successes or runs,key=lambda x:x['loss']);x=np.array(best['x']);
        rec=dict(scenario=label,seed=seed,truth=dict(zip(NAMES+['history'],theta.tolist())),true_gains=gains(theta).tolist(),best=best,runs=runs,estimated_gains=gains(x).tolist(),truth_nll=metric(m,theta,c1,w1)['joint_nll'],fine_nll=metric(fine,x,c1,w1)['joint_nll'],prob_error=probcheck(m,x,c1[:20]),data_sha256=sha,rows=len(d),contests=len(ids),grid=.25,threads=2,e16_recheck=check,starts=[v.tolist() for v in starts],seconds_batch_elapsed=time.perf_counter()-start)
        print(label,seed,'gain',np.round(gains(x),4),'beta2',np.round(x[3:6],4),'gamma',round(x[15],4),'loss',round(best['loss'],6),'starts',[(round(r['loss'],6),r['success'],r['boundary'],round(r['seconds'],2)) for r in runs],flush=True)
        (args.out/f'{label}_{seed}.json').write_text(json.dumps(rec,indent=2))
    print('BATCH TOTAL',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
