"""Two prediction conventions and paired uncertainty, validation only."""
from common import np,pd,OUT,data,NAMES_SHARED,OLD
from engine import Grid,DIST,forward,ndtr

def losses(m,x,idx,method):
    cnt = m.counts[idx]
    if method=="prior":
        # Match the earlier prior prediction rule, with the same gain kernel.
        a,b = m.action_probs(np.r_[x,0.][:14],"shared")
        k = np.diff(ndtr(m.z-x[10:13,None]),axis=1,prepend=0.)
        trans = lambda p,i: p if i==0 else forward(p,k[i-1])
        q = np.array([trans(m.initial,i) for i in range(4)])
        p = (a@m.initial)[:,None]*np.einsum("ig,ijg->ij",q,b)
        j = np.array([trans(q[i],l) for i in range(4) for l in range(4)])
    else:
        j = m.masses(x)
        p = j.sum(1).reshape(4,4)
    np.testing.assert_allclose(p.sum(),1,atol=1e-12,rtol=0)
    mid = -cnt.reshape(-1,4,4).sum(2)@np.log(p.sum(1))
    action = -cnt@np.log(p.ravel())
    win = np.zeros_like(cnt)
    for h in range(16):
        mask = cnt[:,h]>0
        win[mask,h] = m.winner_probability(j,cnt[mask],np.full(mask.sum(),h))
    np.testing.assert_allclose((win*cnt).sum(1),1,atol=1e-10,rtol=0)
    champ = win[np.arange(len(idx)),m.winners[idx]]
    return dict(mid=mid,late=action-mid,strategy=action,win=-np.log(champ),
                brier=1-2*champ+(cnt*win**2).sum(1))

if __name__=="__main__":
    c,w,tr,va,_ = data()
    table = pd.read_csv(OUT/"parameters.csv",float_precision="round_trip")
    old = pd.read_csv(OLD/"metrics.csv").query("split=='val' and model=='shared' and method=='prior'").iloc[0]
    summary = pd.read_csv(OUT/"summary.csv")
    size = c[va].sum(1)
    rows = []
    for method in ["posterior","prior"]:
        for k in [14,13]:
            for name in DIST:
                m = Grid(c,w,name)
                x = table.query("dist==@name and k==@k").set_index("parameter").loc[NAMES_SHARED[:k],"value"].to_numpy()
                vals = losses(m,x,va,method)
                if name=="normal":
                    ref = vals
                item = dict(method=method,k=k,dist=name)
                for col,a in vals.items():
                    den = size if col in ("mid","late","strategy") else np.ones_like(size)
                    item[col] = a.sum()/den.sum()
                    delta = (a-ref[col]).sum()/den.sum()
                    item[col+"_delta"] = delta
                    item[col+"_se"] = (a-ref[col]-delta*den).std(ddof=1)/np.sqrt(len(den))/den.mean()
                    if method=="posterior":
                        np.testing.assert_allclose(item[col],summary.query("dist==@name and k==@k")[col].item(),atol=1e-10)
                if name=="normal" and method=="prior" and k==14:
                    np.testing.assert_allclose([item[j] for j in ["mid","late","win","brier"]],
                        [old.a2_logloss,old.a3_logloss,old.win_logloss,old.win_brier],rtol=0,atol=5e-6)
                rows.append(item)
    out = pd.DataFrame(rows)
    out.to_csv(OUT/"validation.csv",index=False)
    print(out.query("k==14")[["method","dist","strategy","win","brier","win_delta","win_se"]].to_string(index=False))
