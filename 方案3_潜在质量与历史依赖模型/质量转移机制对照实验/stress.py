"""Independent starts at selected profile points and no-history revision profiles."""
from quality import data,Quality,vector,OUT,pd,np,training_start
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import minimize

def init():
    global ds
    ds=data()

def check(row):
    c,w,tr,va,_=ds
    key=row["model"]; hist=row["hist"]
    x=vector(row)
    out=[]
    if hist:
        lower=pd.read_csv(OUT/"rho_intervals.csv").set_index("model").loc[key,"lower"]
        grid=pd.read_csv(OUT/"grid.csv")
        fine=grid.query("model==@key and grid=='fine_refit'").logLik.item()
        for h,points in [(.125,[0.,.2,.5,lower,.85,1.]),(.0625,[lower])]:
            m=Quality(c,w,key,h)
            for rho in points:
                start=np.r_[training_start("shared"),rho] if h==.125 else x
                r=m.optimize(start,tr,fixed=rho)
                ref=row["logLik"] if h==.125 else fine
                out.append(dict(model=key,h=h,parameter="rho",fixed=rho,
                                deviance=2*(ref+1200*r.fun),ok=r.success,
                                max_free_grad=max(abs(r.jac[:-1]))))
    else:
        m=Quality(c,w,key,hist=False)
        for v in ([-8.,-6.,-4.,-2.] if m.keep else [-1.,-.8,-.65,-.5,-.3]):
            bounds=m.bounds.copy()
            bounds[11]=(v,v)
            r=minimize(m.objective,x,args=(tr,),method="L-BFGS-B",bounds=bounds,jac=True,
                       options=dict(maxiter=400,gtol=3e-7,ftol=1e-13,maxls=40))
            out.append(dict(model=key,h=.125,parameter="mu_V_no_gamma",fixed=v,
                            deviance=2*(row["logLik"]+1200*r.fun),ok=r.success,
                            max_free_grad=max(abs(np.delete(r.jac,11)))))
    print(key,hist,len(out),flush=True)
    return out

if __name__=="__main__":
    rows=pd.concat([pd.read_csv(OUT/"best.csv").iloc[2:],pd.read_csv(OUT/"no_history.csv")])
    with ProcessPoolExecutor(3,initializer=init) as pool:
        runs=list(pool.map(check,rows.to_dict("records")))
    pd.DataFrame([r for batch in runs for r in batch]).to_csv(OUT/"stress.csv",index=False)
