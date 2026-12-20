"""Paired sandwich inference for differences between gamma estimates."""
from common import np,pd,OUT,data,NAMES_SHARED
from engine import Grid,DIST
from scipy.stats import norm

if __name__=="__main__":
    c,w,tr,va,_ = data()
    par = pd.read_csv(OUT/"parameters.csv",float_precision="round_trip").query("k==14")
    mats = pd.read_csv(OUT/"matrices.csv",float_precision="round_trip").query("k==14")
    rows = []
    for name in DIST:
        m = Grid(c,w,name)
        x = par[par.dist==name].set_index("parameter").loc[NAMES_SHARED,"value"].to_numpy()
        H = mats[mats.dist==name].pivot(index="p",columns="q",values="H").loc[NAMES_SHARED,NAMES_SHARED].to_numpy()
        # H is the total negative log-likelihood Hessian. Only the gamma row
        # of its inverse is needed for the contest influence contributions.
        v = np.linalg.inv(H)[-1]
        def losses(t):
            return m.calc(m.masses(x+t*v),tr).sum(1)
        def influence(t):
            return (losses(-t)-losses(t))/(2*t)
        z = influence(1e-4)
        np.testing.assert_allclose(z,influence(5e-5),atol=2e-9)
        if name=="normal":
            ref = z
            gamma0 = x[-1]
        sd = lambda a: np.std(a,ddof=1)*np.sqrt(len(a))
        se = sd(z)
        diff = x[-1]-gamma0
        paired = sd(z-ref)
        q = norm.ppf(1-.05/(2*4))
        rows.append(dict(dist=name,gamma=x[-1],sandwich=se,low=x[-1]-1.96*se,high=x[-1]+1.96*se,
                         delta=diff,paired_se=paired,low_diff=diff-1.96*paired,high_diff=diff+1.96*paired,
                         family_low=diff-q*paired,family_high=diff+q*paired))
    out = pd.DataFrame(rows)
    print(out.round(6).to_string(index=False))
    out.to_csv(OUT/"gamma_paired.csv",index=False)
