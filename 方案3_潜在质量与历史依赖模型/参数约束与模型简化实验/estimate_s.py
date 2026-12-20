from spec import OUT,Quality,Spec,FLAGS,FULL,training_start,data,np,pd
from concurrent.futures import ProcessPoolExecutor

def init():
    global tr,models
    c,w,tr,va,ids=data()
    models=[Quality(c,w,"Q0",h) for h in (.25,.125)]

def path(job):
    key,i=job
    s=Spec(key)
    x=pd.read_csv(OUT/"initial.csv",float_precision="round_trip").iloc[0].to_numpy()
    rng=np.random.default_rng(421)
    start=[x,training_start("shared"),x+rng.normal(0,.65,14),
           np.r_[x[:3],.8,.4,.8,x[6:9],.55,.4,.25,.4,.15],
           np.r_[x[:3],-.6,-.9,-.5,x[6:9],-.6,1.,1.,.9,1.2]]
    v=s.reduce(start[i])
    rows=[]
    for m in models:
        r=s.fit(v,m,tr)
        v=r.x
        projected=v-(v-r.jac).clip(-8,8)
        item=dict(model=key,k=s.k,start=i,h=m.h,logLik=-len(tr)*r.fun,success=r.success,
                  nit=r.nit,grad=max(abs(r.jac)),projected=max(abs(projected)),
                  gap=8-max(abs(v)),message=r.message,**dict(zip(FULL,s.A@v)))
        print(key,i,m.h,r.success,item["logLik"],item["projected"],item["gap"],flush=True)
        rows.append(item)
    return rows

if __name__=="__main__":
    rows=[]
    with ProcessPoolExecutor(3,initializer=init) as pool:
        for batch in pool.map(path,[(key,i) for i in range(5) for key in FLAGS]):
            rows.extend(batch)
            pd.DataFrame(rows).to_csv(OUT/"starts.csv",index=False)
    runs=pd.DataFrame(rows).query("h==.125")
    best=runs.loc[runs.groupby("model").logLik.idxmax()]
    assert len(best)==6 and best.success.all()
    best.to_csv(OUT/"best.csv",index=False)
