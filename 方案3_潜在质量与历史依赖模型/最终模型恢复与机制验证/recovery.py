from simulation import np,pd,OUT,Spec,Grid,training_start,data,draw,layout,contest,load_params,gain
from concurrent.futures import ProcessPoolExecutor
import argparse

S=Spec("S3")

def init(sizes):
    global design,idx
    design=layout(sizes)
    idx=np.arange(len(sizes))

def run(job):
    label,seed=job
    truth=load_params("S3")
    if label=="low":
        truth[10:13]=[-.8,-1.4,-.8]
    true=S.reduce(truth)
    c,w=contest(truth,draw(len(design[0]),np.random.default_rng(seed)),design)
    first=S.reduce(training_start("shared"))
    second=first.copy()
    second[3:6]=[.4,-.25,.35]
    second[9:]=[-.5,-1.1,.35]
    coarse=Grid(c,w,"normal",.25,(-8,16))
    fine=Grid(c,w,"normal",.125,(-8,16))
    runs=[S.fit(v,coarse,idx) for v in (first,second)]
    r=S.fit(min(runs,key=lambda t:t.fun).x,fine,idx)
    v=r.x
    g=lambda x:S.obj(x,fine,idx)[1]
    step=1e-4
    raw=np.stack([(g(v+d)-g(v-d))*len(idx)/(2*step) for d in np.eye(S.k)*step])
    H=(raw+raw.T)/2
    eig=np.linalg.eigvalsh(H)
    gap=8-abs(v)
    pg=max(abs(v-np.clip(v-r.jac,-8,8)))
    valid=r.success and pg<1e-5 and eig[0]>0 and min(gap)>1e-4
    sd=np.sqrt(np.diag(np.linalg.inv(H))) if valid else np.full(S.k,np.nan)
    run=dict(scenario=label,seed=seed,success=r.success,reason=r.message,iterations=r.nit,
             logLik=-len(idx)*r.fun,projected=pg,min_gap=gap.min(),bound=min(gap)<1e-4,
             min_eigen=eig[0],condition=np.linalg.cond(H),valid=valid,
             start1=-1200*runs[0].fun,start2=-1200*runs[1].fun,
             success1=runs[0].success,success2=runs[1].success)
    pars=[dict(scenario=label,seed=seed,parameter=name,truth=t,estimate=y,error=y-t,
               se=s,low=y-1.96*s,high=y+1.96*s,covered=float(abs(y-t)<=1.96*s) if valid else np.nan,
               bound=gap[i]<1e-4)
          for i,(name,t,y,s) in enumerate(zip(S.names,true,v,sd))]
    return run,pars

def tables(results):
    runs=pd.DataFrame([r for r,p in results])
    pars=pd.DataFrame([i for r,p in results for i in p])
    summary=[]
    for (label,name),a in pars.groupby(["scenario","parameter"],sort=False):
        err=a.error.to_numpy()
        summary.append(dict(scenario=label,parameter=name,truth=a.truth.iloc[0],mean=a.estimate.mean(),
                            bias=err.mean(),rmse=np.sqrt(np.mean(err**2)),emp_sd=a.estimate.std(),
                            mean_se=a.se.mean(),coverage=a.covered.mean(),usable=a.covered.count(),
                            hits=a.bound.sum(),n=len(a)))
    for file,df in [("recovery_runs",runs),("recovery_estimates",pars),("recovery_summary",pd.DataFrame(summary))]:
        df.to_csv(OUT/(file+".csv"),index=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--rep",type=int,default=50)
    args=parser.parse_args()
    c,w,tr,va,ids=data()
    sizes=c[tr].sum(1).astype(int)
    results=[]
    jobs=[(scenario,seed) for seed in range(61001,61001+args.rep) for scenario in ["fitted","low"]]
    with ProcessPoolExecutor(3,initializer=init,initargs=(sizes,)) as pool:
        for i,(r,p) in enumerate(pool.map(run,jobs)):
            results.append((r,p))
            print(i+1,r["scenario"],r["seed"],r["success"],r["min_gap"],r["condition"],r["valid"],flush=True)
            if i%6==1: tables(results)
    tables(results)
