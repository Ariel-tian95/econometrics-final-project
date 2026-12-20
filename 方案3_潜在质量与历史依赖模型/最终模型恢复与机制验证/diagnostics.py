"""Weak identification diagnostics and factual conditional rates."""
from simulation import np,pd,OUT,data,layout,draw,contest,gain,Grid,load_params,Spec
from replicate import A
from scipy.special import ndtr
from scipy.optimize import minimize

def main():
    c,w,tr,va,_=data()
    runs=pd.read_csv(OUT/"recovery_runs.csv")
    est=pd.read_csv(OUT/"recovery_estimates.csv")
    runs["weak"]=runs.condition>1e8
    est=est.merge(runs[["scenario","seed","weak"]],on=["scenario","seed"])
    audit=[]
    for (sc,param),v in est.groupby(["scenario","parameter"]):
        good=v[~v.weak]
        audit.append(dict(scenario=sc,parameter=param,n=len(v),weak=v.weak.sum(),
                    sign_match=(np.sign(v.truth)==np.sign(v.estimate)).mean(),
                    coverage=v.covered.mean(),median_se=v.se.median(),
                    coverage_screened=good.covered.mean(),screened_n=len(good),
                    coverage_mc_se=v.covered.std()/np.sqrt(len(v))))
    pd.DataFrame(audit).to_csv(OUT/"recovery_audit.csv",index=False)
    transformed=[]
    for (sc,param),v in est[est.parameter.isin(["mu_V","mu_RB"])].groupby(["scenario","parameter"]):
        for name,func in [("expected",gain),("positive",ndtr)]:
            t=func(v.truth.iloc[0])
            delta=func(v.estimate)-t
            transformed.append(dict(scenario=sc,parameter=param,target=name,truth=t,
                                 mean=t+delta.mean(),bias=delta.mean(),rmse=np.sqrt(np.mean(delta**2))))
    pd.DataFrame(transformed).to_csv(OUT/"transformed.csv",index=False)
    observed=[]
    for stage,j in [("mid",1),("late",0)]:
        counts=c[va].sum(0).reshape(4,4).sum(j)
        wins=np.bincount(w[va],minlength=16).reshape(4,4).sum(j)
        for i,a in enumerate(A):
            observed.append(dict(stage=stage,action=a,entries=counts[i],wins=wins[i],observed=wins[i]/counts[i]))
    pd.DataFrame(observed).to_csv(OUT/"observed.csv",index=False)
    # Inspect one typical fitted sample and the most ill-conditioned low sample.
    s=Spec("S3")
    design=layout(c[tr].sum(1).astype(int))
    idx=np.arange(len(tr))
    rows=[]
    for sc in ["fitted","low"]:
        block=runs[runs.scenario==sc]
        seed=61001 if sc=="fitted" else int(block.loc[block.condition.idxmax(),"seed"])
        truth=load_params("S3")
        if sc=="low":
            truth[10:13]=[-.8,-1.4,-.8]
        cnt,win=contest(truth,draw(len(design[0]),np.random.default_rng(seed)),design)
        v=est.query("scenario==@sc and seed==@seed").set_index("parameter").loc[s.names,"estimate"].to_numpy()
        target=s.names.index("mu_V")
        for h in [.125,.0625]:
            m=Grid(cnt,win,"normal",h,(-8,16))
            r=s.fit(v,m,idx)
            if h==.125:
                ref=block.loc[block.seed==seed,"logLik"].item()
                assert abs(len(idx)*r.fun+ref)<1e-4
            for fixed in [-8.,-6.,-4.,-2.,-1.4,-.8,0.,.2]:
                bounds=[(-8.,8.)]*s.k
                bounds[target]=(fixed,fixed)
                fit=minimize(s.obj,v,args=(m,idx),bounds=bounds,method="L-BFGS-B",jac=True,
                             options=dict(maxiter=450,ftol=1e-13,gtol=2e-7))
                rows.append(dict(scenario=sc,seed=seed,h=h,free_mu=r.x[target],fixed=fixed,
                                 deviance=2*len(idx)*(fit.fun-r.fun),success=fit.success,
                                 max_grad=max(abs(np.delete(fit.jac,target)))))
            print(sc,seed,h,r.x[target],flush=True)
    pd.DataFrame(rows).to_csv(OUT/"profile.csv",index=False)
if __name__=="__main__":
    main()
