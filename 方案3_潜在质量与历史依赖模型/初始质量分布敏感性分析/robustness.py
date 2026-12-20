"""Profile the revision gain under H0 and refit on a half-step grid."""
from common import np, pd, OUT, data, NAMES_SHARED
from engine import Grid
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor

def init():
    global dataset
    dataset = data()

def check(row):
    c,w,tr,va,_ = dataset
    name,k = row["dist"],row["k"]
    table = pd.read_csv(OUT/"parameters.csv",float_precision="round_trip")
    x = table.query("dist==@name and k==@k").set_index("parameter").loc[NAMES_SHARED[:k],"value"].to_numpy()
    g = Grid(c,w,name,.0625)
    r = g.optimize(x,tr)
    val = g.calc(g.masses(r.x),va).sum(1).mean()
    result = dict(dist=name,k=k,nll=r.fun,delta_total=r.fun*len(tr)+row["logLik"],
                  delta_val=val-row["joint"],val=val,success=r.success,grad=max(abs(r.jac)),
                  **dict(zip(NAMES_SHARED,r.x)))
    profiles = []
    if k==13:
        m = Grid(c,w,name)
        for fixed in (-8.,-6.,-4.,-3.,-2.,-1.,0.,.5):
            bounds = [(-8.,8.)]*k
            bounds[11] = (fixed,fixed)
            fit = minimize(m.objective,x,args=(tr,),jac=True,method="L-BFGS-B",
                           bounds=bounds,options=dict(ftol=1e-13,gtol=3e-7,maxiter=500))
            profiles.append(dict(dist=name,fixed=fixed,success=fit.success,
                                 loss_total=fit.fun*len(tr)+row["logLik"],
                                 free_grad=max(abs(np.delete(fit.jac,11)))))
    return result,profiles

if __name__=="__main__":
    with ProcessPoolExecutor(3,initializer=init) as pool:
        results = list(pool.map(check,pd.read_csv(OUT/"summary.csv").to_dict("records")))
    pd.DataFrame([r for r,p in results]).to_csv(OUT/"refit.csv",index=False)
    pd.DataFrame([v for r,p in results for v in p]).to_csv(OUT/"profile.csv",index=False)
