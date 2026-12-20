"""Reoptimize S1 at fixed late slopes to measure the tradeoff with history."""
from spec import OUT,FULL,data,Spec,Quality,np,pd,minimize

def main():
    c,w,tr,va,_=data()
    m=Quality(c,w,"Q0")
    s=Spec("S1")
    index=s.names.index("theta3_shared")
    best=pd.read_csv(OUT/"best.csv").set_index("model")
    base=best.loc["S1"]
    v=s.reduce(base[FULL].to_numpy(dtype=float))
    rows=[]
    for slope in np.r_[np.arange(-4,3)*.05,base.theta3_shared]:
        bounds=[(-8.,8.)]*s.k
        bounds[index]=(slope,slope)
        r=minimize(s.obj,v,args=(m,tr),method="L-BFGS-B",jac=True,bounds=bounds,
                   options=dict(ftol=1e-14,gtol=1e-7,maxiter=450))
        assert r.success
        x=s.A@r.x
        rows.append(dict(slope=slope,logLik=-len(tr)*r.fun,D=2*(base.logLik+len(tr)*r.fun),
                         joint=m.calc(m.masses(x),va).sum(1).mean(),gamma=x[-1],mu_RB=x[10],
                         mu_V=x[11],free_grad=max(abs(np.delete(r.jac,index)))))
    table=pd.DataFrame(rows).sort_values("slope")
    assert abs(table.loc[table.slope==0,"logLik"].item()-best.loc["S3","logLik"])<1e-6
    table.to_csv(OUT/"slope_profile.csv",index=False)
    print(table.to_string(index=False))
    # At zero slope the late action probability factors from latent quality.
    # Cross-check gamma by the log odds ratio of acting late by mid action.
    counts=c[tr].sum(0).reshape(4,4)
    tab=np.array([[counts[0,0],counts[0,1:].sum()],[counts[1:,0].sum(),counts[1:,1:].sum()]])
    logOR=np.log(tab[1,1]*tab[0,0]/(tab[0,1]*tab[1,0]))
    sd=np.sqrt((1/tab).sum())
    print("Training counts (rows mid, columns late), log OR, SE",tab,logOR,sd)
    np.testing.assert_allclose(best.loc[["S2","S3","S5"],"history"],logOR,atol=1e-6)
    pd.DataFrame(tab,index=["mid_none","mid_active"],columns=["late_none","late_active"]).to_csv(OUT/"history_counts.csv")
if __name__=="__main__":
    main()
