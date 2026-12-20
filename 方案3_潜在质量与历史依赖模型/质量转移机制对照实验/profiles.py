from quality import np,pd,OUT,Quality,vector,data
from scipy.optimize import brentq
from scipy.stats import chi2
from concurrent.futures import ProcessPoolExecutor

def profile(row):
    key=row["model"]
    c,w,tr,_,_=data()
    m=Quality(c,w,key)
    optimum=vector(row)
    records=[]
    cache={}
    def fixed(rho,x,source):
        r=m.optimize(x,tr,fixed=rho)
        item=m.record(r,source,rho)
        item["deviance"]=2*(row["logLik"]-item["logLik"])
        records.append(item)
        if rho not in cache or cache[rho].fun>r.fun:
            cache[rho]=r
        print(key,source,rho,r.success,item["deviance"],flush=True)
        return r.x
    grid=np.unique(np.r_[np.arange(11)/10,.85,.95,.975,.99])
    x=optimum
    for rho in grid[::-1]:
        x=fixed(rho,x,"descending")
    x=optimum.copy()
    x[:14]+=np.random.default_rng(53).normal(0,.4,14)
    for rho in grid:
        x=fixed(rho,x,"ascending")
    def dev(t):
        if t not in cache:
            fixed(t,cache[min(cache,key=lambda r:abs(r-t))].x,"root")
        return 2*(row["logLik"]+1200*cache[t].fun)
    # Invert pointwise LR with the interior cutoff for interior candidates.
    # At endpoints use the one-sided 50:50 mixture reference.
    inside=chi2.ppf(.95,1)
    boundary=chi2.ppf(.90,1)
    assert min(dev(t) for t in grid)>-1e-4 and dev(1)<boundary
    crossings=[(a,b) for a,b in zip(grid,grid[1:]) if (dev(a)-inside)*(dev(b)-inside)<0]
    assert len(crossings)==1 and dev(0)>boundary
    low=brentq(lambda t:dev(t)-inside,*crossings[0],xtol=1e-5)
    out=pd.DataFrame(records)
    assert out.success.all()
    out.to_csv(OUT/(key+"_profile.csv"),index=False)
    return dict(model=key,rho=optimum[-1],lower=low,upper=1.,D0=dev(0),D1=max(0.,dev(1)),
                interior_cut=inside,boundary_cut=boundary,
                max_restart_gap=max(abs(g.deviance.max()-g.deviance.min()) for _,g in out.groupby("rho")))

if __name__=="__main__":
    rows=pd.read_csv(OUT/"best.csv").query("model in ['Q2','Q3']")
    with ProcessPoolExecutor(2) as pool:
        result=list(pool.map(profile,rows.to_dict("records")))
    pd.DataFrame(result).to_csv(OUT/"rho_intervals.csv",index=False)
