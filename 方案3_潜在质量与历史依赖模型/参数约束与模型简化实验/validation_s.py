"""Validation, paired comparison and numerical sensitivity."""
from spec import OUT,Quality,Spec,FULL,data,np,pd,frame_for,predict,aggregate
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor

def init():
    global ds
    ds=data()

def stable_top(m,x,va,ids,frame):
    # Exact restrictions can make distinct paths observationally identical
    # for the winning event. Ignore roundoff below 1e-12.
    j=m.masses(x)
    cnt=m.counts[va]
    win=np.zeros_like(cnt)
    for i in range(16):
        mask=cnt[:,i]>0
        win[mask,i]=m.winner_probability(j,cnt[mask],np.full(mask.sum(),i))
    first=[]; fair=[]; num=[]
    for id_,p in zip(ids[va],win):
        paths,y=frame[id_]
        tie=p[paths]>=p.max()-1e-12
        first.append(y[tie][0])
        fair.append(y[tie].mean())
        num.append(tie.sum())
    return first,fair,num

def refine(row):
    c,w,tr,va,ids=ds
    s=Spec(row["model"])
    v=s.reduce(np.array([row[n] for n in FULL]))
    items=[]
    for label,h,lim in [("coarse",.25,(-12,16)),("main",.125,(-12,16)),
                        ("wide",.125,(-24,28)),("fine_refit",.0625,(-12,16))]:
        m=Quality(c,w,"Q0",h,limits=lim)
        y=v
        if label=="fine_refit":
            fit=s.fit(v,m,tr)
            assert fit.success
            y=fit.x
        x=s.A@y
        T=m.matrices(x)[0]
        mass=m.masses(x)
        total=np.zeros(len(c))
        for t in range(16):
            mask=c[:,t]>0
            total[mask]+=c[mask,t]*m.winner_probability(mass,c[mask],np.full(mask.sum(),t))
        assert min(T.flat)>=0 and min(mass.flat)>=0
        items.append(dict(model=s.key,grid=label,h=h,left=lim[0],right=lim[1],
                          logLik=-m.calc(mass,tr).sum(),joint=m.calc(mass,va).sum(1).mean(),
                          edge=mass[:,[0,-1]].sum(),row_error=abs(T.sum(2)-1).max(),
                          path_error=abs(mass.sum()-1),win_error=max(abs(total-1)),**dict(zip(FULL,x))))
    return items

def main():
    rows=pd.read_csv(OUT/"best.csv",float_precision="round_trip").to_dict("records")
    c,w,tr,va,ids=data()
    m=Quality(c,w,"Q0")
    frame=frame_for(ids[va])
    scores={}; summary=[]; paired=[]; diffs=[]; audit=[]
    for row in rows:
        key=row["model"]
        x=np.array([row[n] for n in FULL])
        s=Spec(key)
        assert max(abs(s.A@s.reduce(x)-x))<1e-12
        ll=-m.calc(m.masses(x),tr).sum()
        assert abs(ll-row["logLik"])<1e-6
        a,_=predict(m,x,va,ids,frame)
        first,fair,num=stable_top(m,x,va,ids,frame)
        audit.append(dict(model=key,naive=a.top1.mean(),stable=np.mean(first),fair=np.mean(fair),
                          changed=sum(a.top1!=first),tied=sum(np.array(num)>1)))
        a["top1"]=first
        a["tie_adjusted"]=fair
        scores[key]=a
        summary.append(dict(model=key,k=s.k,logLik=ll,AIC=2*s.k-2*ll,
                            BIC=s.k*np.log(len(tr))-2*ll,**aggregate(a)))
    for ref,key in combinations(scores,2):
        d=scores[key].copy()
        d.iloc[:,2:]=d.iloc[:,2:]-scores[ref].iloc[:,2:]
        paired.append(dict(model=key,ref=ref,**aggregate(d)))
        diffs.append(d.assign(model=key,ref=ref))
    for name,df in [("summary",pd.DataFrame(summary)),("paired",pd.DataFrame(paired)),
                    ("differences",pd.concat(diffs)),("ties",pd.DataFrame(audit)),
                    ("per_contest",pd.concat([v.assign(model=k) for k,v in scores.items()]))]:
        df.to_csv(OUT/(name+".csv"),index=False)
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
    with ProcessPoolExecutor(2,initializer=init) as pool:
        grid=[v for lst in pool.map(refine,rows) for v in lst]
    pd.DataFrame(grid).to_csv(OUT/"grid.csv",index=False)
    print("Grid checks complete",flush=True)

if __name__=="__main__":
    main()
