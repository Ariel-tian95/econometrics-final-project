"""Independent integral of the single-entrant interventions and delta-method SE."""
from simulation import np,pd,OUT,MODELS,distribution,gain
from quality import Quality
from replicate import A

def integrate(m,x,sizes):
    a,b=m.action_probs(x,"shared")
    kernel=m.matrices(x)[0]
    def moved(p,i):
        return p if i==0 else p@kernel[i-1]
    # Opponents draw both strategies as usual. The random tie rank is uniform.
    mass=m.masses(x).sum(0)
    cdf=mass.cumsum()[None,:]+(m.nodes[:,None]-1)*mass[None,:]/2
    n=sizes["size"].to_numpy()
    weight=n*sizes.val.to_numpy()
    win=sum(z*(m.weights@(cdf**(k-1))) for k,z in zip(n,weight))/weight.sum()
    np.testing.assert_allclose(win@mass,sizes.val.sum()/weight.sum(),atol=1e-10,rtol=0)
    natural_q1=sum(moved(m.initial*a[i],i) for i in range(4))
    out=np.zeros((2,4))
    for i in range(4):
        q1=moved(m.initial,i)
        mid=sum(moved(q1*b[i,j],j) for j in range(4))
        late=moved(natural_q1,i)
        out[:,i]=win@mid,win@late
    return out-out[:,0:1]

def main():
    sims=pd.read_csv(OUT/"replacement.csv")
    sizes=pd.read_csv(OUT/"sizes.csv")
    rows=[]; contrasts=[]
    for key in MODELS:
        spec,v,C=distribution(key)
        model="Q1" if key=="Q1" else "Q0"
        def grid(h):
            return Quality(np.eye(16)[:1],np.zeros(1,dtype=int),model,h)
        fine=grid(.0625)
        def target(y):
            x=spec.A@y
            delta=integrate(fine,x,sizes)
            g=gain(x[10:13],key!="Q1")
            return np.r_[delta.ravel(),g]
        level=target(v)
        coarse=integrate(grid(.125),spec.A@v,sizes)
        h=1e-4
        D=np.column_stack([(target(v+d)-target(v-d))/(2*h) for d in np.eye(len(v))*h])
        cov=D@C@D.T
        for i,t in enumerate(["mid_response","late"]):
            for j,a in enumerate(A):
                r=sims.query("model==@key and stage==@t and action==@a").iloc[0]
                k=4*i+j
                sd=np.sqrt(cov[k,k])
                rows.append(dict(model=key,stage=t,action=a,integral=level[k],change=r.change,
                                 parameter_se=sd,low=level[k]-1.96*sd,high=level[k]+1.96*sd,
                                 mc_se=r.mc_se,mc_minus_integral=r.change-level[k],
                                 coarse_minus_fine=coarse[i,j]-level[k]))
        for t,ix in [("mid_response",1),("late",5),("gain",8)]:
            for label,i,j in [("R-V",ix,ix+1),("B-R",ix+2,ix)]:
                d=level[i]-level[j]
                se=np.sqrt(max(0.,cov[i,i]+cov[j,j]-2*cov[i,j]))
                contrasts.append(dict(model=key,metric=t,pair=label,estimate=d,se=se,
                                      low=d-1.96*se,high=d+1.96*se))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"replacement_ci.csv",index=False)
    pd.DataFrame(contrasts).to_csv(OUT/"contrasts.csv",index=False)
    print(df.round(6).to_string(index=False))

if __name__=="__main__":
    main()
