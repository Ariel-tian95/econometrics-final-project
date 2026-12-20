"""Continuous pre-selection and retained-work distributions, independent of grid."""
from quality import np,pd,OUT
from scipy.special import ndtr

def changes(row,q,action):
    key=row["model"]
    rho=row["rho"] if action=="R" and key in ("Q2","Q3") else 1.
    keep=key in ("Q0","Q2")
    if action=="none":
        return dict(candidate_delta=np.nan,candidate_quality=np.nan,candidate_up=np.nan,
                    candidate_down=np.nan,candidate_equal=np.nan,
                    delta=0.,quality=q,up=0.,down=0.,equal=1.)
    d=(rho-1)*q+row["mu_"+action]
    up=ndtr(d)
    down=ndtr(-d)
    delta=d*up+np.exp(-.5*d*d)/np.sqrt(2*np.pi) if keep else d
    return dict(candidate_delta=d,candidate_quality=q+d,candidate_up=up,candidate_down=down,
                candidate_equal=0.,delta=delta,quality=q+delta,up=up,down=0. if keep else down,
                equal=down if keep else 0.)

def run():
    rows=[]
    for row in pd.read_csv(OUT/"best.csv").to_dict("records"):
        for q in range(-2,3):
            for action in ["none","R","V","B"]:
                rows.append(dict(model=row["model"],q=q,action=action,**changes(row,q,action)))
    df=pd.DataFrame(rows)
    np.testing.assert_allclose(df.up+df.down+df.equal,1.)
    df.to_csv(OUT/"changes.csv",index=False)
    print(df[df.q==0].round(6).to_string(index=False))
if __name__=="__main__":
    run()
