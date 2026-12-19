"""Paper-inspired hidden-quality contest likelihood, eq. 9b/10 adaptation.

This is the original E07 model file used by the E18 recovery; it is kept for
provenance.  The E12-specific likelihood is in ``e18_estimate.py``; the entry
point for the recovery experiment is ``recovery.py``.
"""
import argparse, io, json, time, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from numpy.polynomial.legendre import leggauss
torch.set_default_dtype(torch.float64)
NAMES=['alpha2_R','alpha2_V','alpha2_B','theta2_R','theta2_V','theta2_B','alpha3_R','alpha3_V','alpha3_B','theta3_R','theta3_V','theta3_B','mu_R','mu_V','mu_B']
def load(path):
    if path.suffix=='.zip':
        with zipfile.ZipFile(path) as z:
            names=[n for n in z.namelist() if n.endswith('.xlsx') and not Path(n).name.startswith('~$')]; assert len(names)==1
            raw=z.read(names[0])
    else: raw=path.read_bytes()
    d=pd.read_excel(io.BytesIO(raw)); assert not d.duplicated(['contest_id','solver_id']).any() and d.winner.isin([0,1]).all()
    for t in (2,3):
        a=d[[s+str(t) for s in ('redesign','revise','do-both')]].to_numpy(); assert np.isin(a,[0,1]).all() and (a.sum(1)<=1).all(); d['a'+str(t)]=a@np.arange(1,4)
    d['path']=4*d.a2+d.a3; assert d.groupby('contest_id').winner.sum().eq(1).all()
    ids=[]; counts=[]; winners=[]
    for k,g in d.groupby('contest_id',sort=True):
        ids.append(k); counts.append(np.bincount(g.path,minlength=16)); winners.append(int(g.loc[g.winner==1,'path'].iloc[0]))
    return d,np.array(ids),np.array(counts),np.array(winners),hashlib.sha256(raw).hexdigest()
class Model:
    def __init__(self,h=.5,sigma=1.):
        self.h=h; self.sigma=sigma; self.g=torch.arange(-7.,28.+h/2,h); self.delta=self.g[None,:]-self.g[:,None]; self.eye=torch.eye(len(self.g))
        self.initial=torch.special.ndtr(self.g+h/2)-torch.special.ndtr(self.g-h/2); self.initial/=self.initial.sum()
        nodes,weights=leggauss(5); self.nodes=torch.tensor((nodes+1)/2); self.weights=torch.tensor(weights/2)
    def transitions(self,mu):
        d=self.delta[None,:,:]; a=mu[:,None,None]; s=self.sigma; h=self.h; lo=(d-h/2-a)/s; hi=(d+h/2-a)/s
        p=torch.where(lo>0,torch.special.ndtr(-lo)-torch.special.ndtr(-hi),torch.special.ndtr(hi)-torch.special.ndtr(lo))
        p=torch.where(d>0,p,torch.where(d==0,torch.special.ndtr(hi),0.))
        p=p+torch.nn.functional.pad((1-p.sum(-1)).clamp_min(0).unsqueeze(-1),(p.shape[-1]-1,0)); return torch.cat([self.eye[None,:,:],p],0)
    def action(self,alpha,theta):
        return torch.softmax(torch.cat([torch.zeros((1,len(self.g))),alpha[:,None]+theta[:,None]*self.g[None,:]],0),0)
    def paths(self,x):
        p2=self.action(x[:3],x[3:6]); p3=self.action(x[6:9],x[9:12]); tr=self.transitions(x[12:]); after2=torch.einsum('ak,akl->al',p2*self.initial,tr)
        joint=torch.einsum('ak,bk,bkl->abl',after2,p3,tr).reshape(16,-1); mass=joint.sum(1); return mass,joint/mass[:,None]
    def eval(self,x,c,w):
        mass,pmf=self.paths(x); below=torch.cumsum(pmf,1)-pmf
        # Uniform tie breaking: integrate product(F_below + u*mass) for each opponent.
        # 5-point Gauss-Legendre is exact for this polynomial with <=10 players.
        f=(below[:,None,:]+self.nodes[None,:,None]*pmf[:,None,:]).clamp_min(1e-100); lf=f.log().reshape(16,-1)
        opp=c-torch.nn.functional.one_hot(w,16); lp=opp@lf+pmf[w,None,:].clamp_min(1e-100).log().expand(-1,5,-1).reshape(len(c),-1)
        lp=lp+self.weights.log()[None,:,None].expand(len(c),-1,len(self.g)).reshape(len(c),-1)
        return c@mass.log(),torch.logsumexp(lp,1)
def tensors(c,w): return torch.tensor(c,dtype=torch.float64),torch.tensor(w,dtype=torch.long)
def fit(m,c,w,start,maxiter):
    c,w=tensors(c,w); begin=time.perf_counter()
    def fun(v):
        x=torch.tensor(v,requires_grad=True); a,b=m.eval(x,c,w); loss=-(a+b).mean(); loss.backward(); return float(loss.detach()),x.grad.detach().numpy().copy()
    bounds=[(-8,8)]*12+[(-5,6)]*3
    r=minimize(fun,start,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':maxiter,'ftol':1e-10,'gtol':2e-6,'maxls':30})
    return r,dict(success=bool(r.success),message=str(r.message),iterations=int(r.nit),evaluations=int(r.nfev),seconds=time.perf_counter()-begin,train_joint_nll=float(r.fun),max_abs_gradient_mean=float(np.max(np.abs(r.jac))),boundary=[NAMES[i] for i,(lo,hi) in enumerate(bounds) if min(abs(r.x[i]-lo),abs(r.x[i]-hi))<1e-5],parameters=dict(zip(NAMES,map(float,r.x))))
def evaluate(m,x,c,w):
    with torch.no_grad():
        a,b=m.eval(torch.tensor(x),*tensors(c,w)); return dict(joint_nll=float(-(a+b).mean()),action_nll=float(-a.mean()),winner_nll=float(-b.mean()),random_winner_nll=float(np.log(c.sum(1)).mean()))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,required=True); ap.add_argument('--out',type=Path,default=Path('results')); ap.add_argument('--step',type=float,default=.5); ap.add_argument('--sigma',type=float,default=1.); ap.add_argument('--maxiter',type=int,default=120); ap.add_argument('--threads',type=int,default=2); ap.add_argument('--starts',type=int,default=2); args=ap.parse_args(); torch.set_num_threads(args.threads)
    assert args.step in (.5,.25,.125); assert args.sigma>0; assert args.starts>0
    d,ids,c,w,sha=load(args.data); assert c.sum(1).max()<=10; args.out.mkdir(parents=True,exist_ok=True)
    perm=np.random.default_rng(42).permutation(len(ids)); tr=perm[:int(.8*len(ids))]; va=perm[int(.8*len(ids)):]; m=Model(args.step,args.sigma); start=np.zeros(15); start[12:]=.5
    with torch.no_grad():
        x=torch.tensor(start); mass,_=m.paths(x); assert abs(float(mass.sum())-1)<1e-10; cc=c[:20]; sums=np.zeros(len(cc))
        for h in range(16):
            mask=cc[:,h]>0
            if mask.any():
                _,b=m.eval(x,*tensors(cc[mask],np.full(mask.sum(),h))); sums[mask]+=np.exp(b.numpy())*cc[mask,h]
        assert np.max(np.abs(sums-1))<1e-9
    runs=[]; results=[]
    for j in range(args.starts):
        s=start.copy(); s[3:6]=[.2,-.5,.8][j%3]; s[9:12]=[.4,-.5,.8][j%3]; s[12:]=[.5,1.,-.3][j%3]
        r,info=fit(m,c[tr],w[tr],s,args.maxiter); runs.append(info); results.append(r); print(json.dumps(info,ensure_ascii=False),flush=True); (args.out/'starts.json').write_text(json.dumps(runs,indent=2),encoding='utf8')
    bi=int(np.argmin([r.fun for r in results])); x=results[bi].x
    report=dict(rows=len(d),contests=len(ids),unique_solvers=int(d.solver_id.nunique()),data_sha256=sha,train_contests=len(tr),validation_contests=len(va),split_seed=42,step=args.step,sigma=args.sigma,probability_check_max_error=float(np.max(np.abs(sums-1))),starts=runs,best_index=bi,train=evaluate(m,x,c[tr],w[tr]),validation=evaluate(m,x,c[va],w[va]),finer_grid_train_same_parameters=evaluate(Model(args.step/2,args.sigma),x,c[tr],w[tr]),finer_grid_validation_same_parameters=evaluate(Model(args.step/2,args.sigma),x,c[va],w[va]))
    (args.out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8'); pd.DataFrame({'contest_id':ids,'split':np.where(np.isin(np.arange(len(ids)),tr),'train','validation')}).to_csv(args.out/'split.csv',index=False); print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__': main()
