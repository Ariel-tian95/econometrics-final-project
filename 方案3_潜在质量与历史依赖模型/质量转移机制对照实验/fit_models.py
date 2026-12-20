from quality import np,pd,OUT,data,Quality,baseline,training_start,MODELS,vector
from concurrent.futures import ProcessPoolExecutor
from itertools import product

def init():
    global ds
    ds = data()

def path(task):
    key,hist,i = task
    c,w,tr,va,_=ds
    x = baseline()
    rng=np.random.default_rng(305)
    starts=[x,training_start("shared"),x+rng.normal(0,.55,14),
            np.r_[x[:3],.8,.4,.8,x[6:9],.55,.4,.25,.4,.15]]
    x = starts[i][:13+int(hist)]
    if key in MODELS[2:]:
        x = np.r_[x,[1.,.5,.05,.8][i]]
    rows=[]
    for h in (.25,.125):
        m=Quality(c,w,key,h,hist)
        r=m.optimize(x,tr)
        x=r.x
        rec=m.record(r,i)
        print(key,hist,i,h,r.success,rec["logLik"],rec["projected"],rec.get("rho"),flush=True)
        rows.append(rec)
    return rows

def run(keys,hist):
    tasks=[(key,hist,i) for i,key in product(range(4),keys)]
    rows=[]
    file = OUT/("starts.csv" if hist else "no_history_starts.csv")
    with ProcessPoolExecutor(3,initializer=init) as pool:
        for batch in pool.map(path,tasks):
            rows += batch
            pd.DataFrame(rows).to_csv(file,index=False)
    df=pd.DataFrame(rows)
    fine=df[df.h==.125]
    best=fine.loc[fine.groupby("model").logLik.idxmax()]
    assert best.success.all()
    best.to_csv(OUT/("best.csv" if hist else "no_history.csv"),index=False)

if __name__=="__main__":
    run(MODELS,True)
