from simulation import OUT,ROOT,MODELS,np,pd,load_params,data
from quality import Quality

def read(n):
    return pd.read_csv(OUT/(n+".csv"))

def main():
    runs=read("recovery_runs")
    pars=read("recovery_estimates")
    assert len(runs)==100 and len(pars)==1200 and runs.groupby("scenario").seed.nunique().eq(50).all()
    assert runs[["success","success1","success2"]].all().all()
    assert runs.projected.max()<1e-5 and not runs.bound.any()
    assert read("profile").success.all()
    np.testing.assert_allclose(pars.estimate-pars.truth,pars.error,atol=1e-12)
    np.testing.assert_array_equal(((pars.low<=pars.truth)&(pars.high>=pars.truth)).astype(float),pars.covered)
    c,w,tr,va,_=data()
    assert (len(tr),len(va),c[tr].sum(),c[va].sum())==(1200,400,8442,2716)
    p=read("predictive")
    assert len(p)==4*(8+16+16+7*24)
    assert p.valid_reps.between(1900,2000).all()
    assert (((p.observed>=p.low)&(p.observed<=p.high))==p.inside).all()
    for key in MODELS:
        part=p[p.model==key]
        m=Quality(c,w,"Q1" if key=="Q1" else "Q0",.0625)
        path=m.masses(load_params(key)).sum(1).reshape(4,4)
        expected=np.r_[path.sum(1),path.sum(0),(path/path.sum(1,keepdims=True)).ravel()]
        freq=part[part.stat.isin(["share","transition"])]
        diff=abs(freq["mean"].values-expected)
        print(key,"max action frequency gap against grid integral",diff.max())
        assert diff.max()<.0025
        for stage in ["mid","late"]:
            share=freq.query("stage==@stage")
            np.testing.assert_allclose(share.observed.sum(),1.)
            np.testing.assert_allclose(share["mean"].sum(),1.)
        win=part.query("stat=='win'")
        assert win.n_real.sum()==2716 and abs(win.n_real@win.observed-400)<1e-6
        for n in range(4,11):
            rows=part[(part["size"]==n)&(part.stage=="path")]
            np.testing.assert_allclose(rows.n_real@rows.observed,rows.n_real.sum())
    g=read("gains")
    np.testing.assert_allclose(g.positive+g.unchanged+g.negative,1.)
    r=read("replacement_ci").query("action!='N'")
    assert abs(r.mc_minus_integral/r.mc_se).max()<3.
    assert abs(r.coarse_minus_fine).max()<.0002
    print("Max simulation/integral difference in MC SE",abs(r.mc_minus_integral/r.mc_se).max())
    for n in ["recovery","transition","paths","lift","replacement"]:
        assert (ROOT/"figures"/(n+".png")).stat().st_size>10000
    print("All checks passed.")
if __name__=="__main__":
    main()
