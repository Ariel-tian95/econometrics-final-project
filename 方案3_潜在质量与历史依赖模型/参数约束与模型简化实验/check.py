"""Audit the archived results without fitting to any new data."""
from spec import OUT,ROOT,QDIR,np,pd,FULL,Spec,FLAGS
from scipy.stats import chi2

def read(key):
    return pd.read_csv(OUT/(key+".csv"),float_precision="round_trip")

def audit():
    best=read("best").set_index("model")
    s=read("summary").set_index("model")
    runs=read("starts")
    split=pd.read_csv(QDIR.parent/"果果标准对比/results/split.csv")
    a=read("per_contest")
    assert set(a.contest_id)==set(split.query("split=='val'").contest_id)
    assert len(a)==2400 and not a.duplicated(["model","contest_id"]).any()
    assert len(read("differences"))==6000
    assert len(runs)==60 and runs.success.all() and runs.gap.min()>0
    assert read("baseline").change.abs().max()<1e-6
    assert np.array_equal(s.k,[14,13,13,12,12,10])
    np.testing.assert_allclose(s.AIC,2*s.k-2*s.logLik)
    np.testing.assert_allclose(s.BIC,np.log(1200)*s.k-2*s.logLik)
    mats=read("matrices")
    checks=read("tests").set_index("model")
    for key in FLAGS:
        spec=Spec(key)
        x=best.loc[key,FULL].to_numpy(dtype=float)
        np.testing.assert_allclose(spec.R@x,0,atol=1e-12)
        matrix=lambda col:mats[mats.model==key].pivot(index="p",columns="q",values=col).loc[spec.names,spec.names].values
        H=matrix("H")
        assert np.linalg.eigvalsh(H).min()>0
        np.testing.assert_allclose(H@matrix("cov"),np.eye(spec.k),atol=1e-9)
        if key=="S0":
            base=x
            cov=matrix("cov")
        else:
            z=spec.R@base
            w=z@np.linalg.solve(spec.R@cov@spec.R.T,z)
            lr=2*(s.loc["S0","logLik"]-s.loc[key,"logLik"])
            df=14-spec.k
            np.testing.assert_allclose(checks.loc[key,["Wald","p_Wald","LR","p_LR"]].values,
                         [w,chi2.sf(w,df),lr,chi2.sf(lr,df)],atol=1e-8)
        sub=a[a.model==key]
        np.testing.assert_allclose(np.average(sub.strategy,weights=sub.n),s.loc[key,"strategy"])
        np.testing.assert_allclose(sub.strategy*sub.n+sub.win,sub.joint)
    grid=read("grid")
    assert len(grid)==24 and grid[["row_error","path_error","win_error"]].max().max()<1e-10
    assert read("curvature")[["grad_check","offopt_check"]].max().max()<1e-6
    for fig in ["comparison","intervals","tradeoff","correlation"]:
        assert (ROOT/"figures"/(fig+".png")).stat().st_size>10000
    print("Passed: replication, parameter restrictions, covariance, Wald, LR, AIC, BIC, validation IDs, loss decomposition, gradients, normalization, figures.")
if __name__=="__main__":
    audit()
