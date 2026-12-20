"""Hold out the validation observations and reproduce their contest sizes only."""
from simulation import OUT,MODELS,np,pd,layout,contest,load_params,data,draw

A=["N","R","V","B"]
P=[i+j for i in A for j in A]

def metrics(cnt,win,sizes):
    # Output one numerator/denominator pair per statistic.
    tab=cnt.sum(0).reshape(4,4)
    levels=np.stack((tab.sum(1),tab.sum(0)))
    cols=[levels.ravel(),tab.ravel(),np.bincount(win,minlength=16)]
    den=[np.full(8,tab.sum()),np.repeat(tab.sum(1),4),tab.ravel()]
    wc=np.eye(16,dtype=int)[win]
    for n in range(4,11):
        mask=sizes==n
        counts=cnt[mask].sum(0).reshape(4,4)
        wins=wc[mask].sum(0).reshape(4,4)
        # Lift vs 1/n. Pool each action across actions at the other stage.
        cols.extend((n*wins.sum(1),n*wins.sum(0),n*wins.ravel()))
        den.extend((counts.sum(1),counts.sum(0),counts.ravel()))
    return np.concatenate(cols),np.concatenate(den)

def index():
    labels=[("share",stage,0,a) for stage in ["mid","late"] for a in A]
    labels.extend([("transition","late_given_mid",0,p) for p in P])
    labels.extend([("win","path",0,p) for p in P])
    for n in range(4,11):
        labels.extend([("lift",stage,n,a) for stage in ["mid","late"] for a in A])
        labels.extend([("lift","path",n,p) for p in P])
    return pd.DataFrame(labels,columns=["stat","stage","size","group"])

def ratio(num,den):
    return np.divide(num,den,out=np.full(num.shape,np.nan),where=den>0)

def main():
    c,w,tr,va,ids=data()
    sizes=c[va].sum(1).astype(int)
    assert len(sizes)==400 and sizes.sum()==2716
    design=layout(sizes)
    actual,count=metrics(c[va],w[va],sizes)
    obs=ratio(actual,count)
    pd.DataFrame([dict(size=i,train=sum(c[tr].sum(1)==i),val=sum(sizes==i))
                  for i in range(4,11)]).to_csv(OUT/"sizes.csv",index=False)
    allrows=[]
    for key in MODELS:
        x=load_params(key)
        sims=[]
        for seed in range(201001,203001):
            z=draw(len(design[0]),np.random.default_rng(seed))
            cnt,win=contest(x,z,design,key!="Q1")
            assert (cnt.sum(1)==sizes).all()
            sims.append(ratio(*metrics(cnt,win,sizes)))
        arr=np.array(sims)
        lo,hi=np.nanquantile(arr,[.025,.975],axis=0)
        mean=np.nanmean(arr,axis=0)
        df=index().assign(model=key,n_real=count.astype(int),observed=obs,mean=mean,
                          sd=np.nanstd(arr,axis=0,ddof=1),low=lo,high=hi,
                          valid_reps=np.isfinite(arr).sum(0),
                          inside=np.where(np.isnan(obs),np.nan,((obs>=lo)&(obs<=hi)).astype(float)))
        allrows.append(df)
        print(key,"replicates",len(arr),"size",sizes.sum(),"min valid",df.valid_reps.min(),flush=True)
    df=pd.concat(allrows,ignore_index=True)
    df.to_csv(OUT/"predictive.csv",index=False)
    totals=[]
    for (key,stat,stage),block in df.groupby(["model","stat","stage"]):
        totals.append(dict(model=key,stat=stat,stage=stage,total=len(block),available=block.inside.count(),
                           inside=block.inside.sum(),min_count=block.n_real.min(),
                           rmse=np.sqrt(((block.observed-block["mean"])**2).mean())))
    print(pd.DataFrame(totals).to_string(index=False))
    pd.DataFrame(totals).to_csv(OUT/"predictive_check.csv",index=False)

if __name__=="__main__":
    main()
