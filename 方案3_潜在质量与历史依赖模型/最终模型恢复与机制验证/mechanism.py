"""Common-random-number interventions. Only the focal entrant changes."""
from simulation import np,pd,OUT,MODELS,distribution,action,play,draw,layout,update,gain,ndtr
from replicate import A
from scipy.stats import norm

def gains():
    results=[]
    for key in MODELS:
        spec,v,C=distribution(key)
        keep=key!="Q1"
        x=spec.A@v
        sd=np.sqrt(np.diag(spec.A@C@spec.A.T))
        for i,a in enumerate(A):
            if i==0:
                results.append(dict(model=key,action=a,expected=0.,expected_low=0.,expected_high=0.,
                                    positive=0.,positive_low=0.,positive_high=0.,unchanged=1.,negative=0.))
                continue
            mu=x[9+i]
            se=sd[9+i]
            l,u=mu+norm.ppf([.025,.975])*se
            result=dict(model=key,action=a,mu=mu,se=se,mu_low=l,mu_high=u,
                        expected=gain(mu,keep),expected_low=gain(l,keep),expected_high=gain(u,keep),
                        positive=ndtr(mu),positive_low=ndtr(l),positive_high=ndtr(u),
                        unchanged=ndtr(-mu) if keep else 0.,negative=0. if keep else ndtr(-mu))
            results.append(result)
    df=pd.DataFrame(results)
    df.to_csv(OUT/"gains.csv",index=False)
    print(df.round(5).to_string(index=False),flush=True)

def replace(x,keep,z,design):
    q,u,e,v,f=z
    ids,start=design
    a,b,y=play(x,z,keep)
    first=np.maximum.reduceat(y,start)[ids]
    factual=y==first
    second=np.maximum.reduceat(np.where(factual,-np.inf,y),start)[ids]
    rivals=np.where(factual,second,first)
    assert np.all((y>rivals)==factual) and factual.sum()==len(start)
    q1=update(q,a,e,x,keep)
    out=np.empty((3,4))
    for i in range(4):
        choice=np.full(len(q),i)
        alt=update(q,choice,e,x,keep)
        response=action(alt,v,x,choice)
        mid=update(alt,response,f,x,keep)>rivals
        late=update(q1,choice,f,x,keep)>rivals
        freeze=update(alt,b,f,x,keep)>rivals
        assert np.array_equal(mid[a==i],factual[a==i])
        assert np.array_equal(late[b==i],factual[b==i])
        out[:,i]=mid.mean(),late.mean(),freeze.mean()
    return out

def main():
    gains()
    sizes=np.repeat(np.arange(4,11),pd.read_csv(OUT/"sizes.csv").val.to_numpy())
    assert len(sizes)==400 and sizes.sum()==2716
    design=layout(sizes)
    stats=[]
    for key in MODELS:
        spec,v,_=distribution(key)
        x=spec.A@v
        keep=key!="Q1"
        arr=np.array([replace(x,keep,draw(len(design[0]),np.random.default_rng(seed)),design)
                      for seed in range(321001,322001)])
        for j,stage in enumerate(["mid_response","late","mid_fixed_late"]):
            for i,a in enumerate(A):
                p=arr[:,j,i]
                d=p-arr[:,j,0]
                se=d.std(ddof=1)/np.sqrt(len(d))
                stats.append(dict(model=key,stage=stage,action=a,win=p.mean(),none=arr[:,j,0].mean(),
                                  change=d.mean(),mc_se=se,mc_low=d.mean()-1.96*se,mc_high=d.mean()+1.96*se,
                                  n_panels=len(d),entrants=len(design[0])*len(d)))
        for j,stage in enumerate(["mid_response","late","mid_fixed_late"]):
            if key in ("S3","S5"):
                assert np.array_equal(arr[:,j,1],arr[:,j,3])
        print(key,arr.mean(0),flush=True)
    table=pd.DataFrame(stats)
    table.to_csv(OUT/"replacement.csv",index=False)

if __name__=="__main__":
    main()
