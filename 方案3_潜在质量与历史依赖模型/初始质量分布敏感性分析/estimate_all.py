from common import np, pd, data, OUT, NAMES_SHARED, training_start
from engine import Grid, DIST
from concurrent.futures import ProcessPoolExecutor
from itertools import product

def initialize():
    global dataset
    dataset = data()

def fit_one(task):
    name,k = task
    c,w,tr,va,_ = dataset
    base = pd.read_csv(OUT/"baseline_x.csv").estimate.to_numpy()
    rng = np.random.default_rng(202412)
    starts = [base, training_start("shared"), base+rng.normal(0,.65,14),
              np.r_[base[:3],.8,.4,.8,base[6:9],.55,.4,.25,.4,.15]]
    models = [Grid(c,w,name,h) for h in (.25,.125)]
    rows = []
    for i,x in enumerate(starts):
        x = x[:k]
        for m in models:
            r = m.optimize(x,tr)
            x = r.x
            rows.append(dict(dist=name,k=k,start=i,h=m.h,nll=r.fun,success=r.success,
                             iterations=r.nit,grad=max(abs(r.jac)),max_param=max(abs(x)),
                             reason=str(r.message),**dict(zip(NAMES_SHARED,x))))
            print(name,k,i,m.h,r.fun,r.success,max(abs(x)),flush=True)
    return rows

if __name__ == "__main__":
    tasks = list(product(DIST,[14,13]))
    rows = []
    with ProcessPoolExecutor(3,initializer=initialize) as pool:
        for batch in pool.map(fit_one,tasks):
            rows.extend(batch)
            pd.DataFrame(rows).to_csv(OUT/"starts.csv",index=False)
