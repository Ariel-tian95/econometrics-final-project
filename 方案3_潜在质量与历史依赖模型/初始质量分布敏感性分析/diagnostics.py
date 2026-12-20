"""Observed information, validation predictions and quadrature checks."""
from common import np,pd,OUT,NAMES_SHARED,data
from engine import Grid,DIST
from scipy.stats import chi2
from concurrent.futures import ProcessPoolExecutor


def init():
    global dataset
    dataset = data()


def assess(m,x,idx):
    j = m.masses(x)
    cnt = m.counts[idx]
    loss = m.calc(j,idx)
    p = j.sum(1).reshape(4,4)
    a = p.sum(1)
    b = p/a[:,None]
    mid = -cnt.reshape(-1,4,4).sum(2)@np.log(a)
    late = -cnt@np.log(b.ravel())
    np.testing.assert_allclose(mid+late,loss[:,0],atol=1e-10)
    win = np.zeros_like(cnt)
    for h in range(16):
        mask = cnt[:,h]>0
        win[mask,h] = m.winner_probability(j,cnt[mask],np.full(mask.sum(),h))
    mass_err = np.max(abs((win*cnt).sum(1)-1))
    np.testing.assert_allclose(win[np.arange(len(idx)),m.winners[idx]],np.exp(-loss[:,1]))
    assert mass_err<1e-10 and abs(j.sum()-1)<1e-11 and j.min()>=0
    brier = (cnt*win**2).sum(1)+1-2*np.exp(-loss[:,1])
    return dict(joint=loss.sum(1).mean(),strategy=loss[:,0].sum()/cnt.sum(),
                mid=mid.sum()/cnt.sum(),late=late.sum()/cnt.sum(),
                win=loss[:,1].mean(),brier=brier.mean(),mass_err=mass_err,
                path_err=abs(j.sum()-1)), loss.sum(1)


def examine(row):
    c,w,tr,va,ids = dataset
    name,k = row["dist"],row["k"]
    keys = NAMES_SHARED[:k]
    x = np.array([row[j] for j in keys])
    m = Grid(c,w,name)
    info = dict(dist=name,k=k)
    n = len(tr)
    def hessian(step):
        # Central difference of analytic gradient, scaled to total NLL.
        def grad(y):
            return m.objective(y,tr)[1]
        raw = np.stack([(grad(x+e)-grad(x-e))*n/(2*step) for e in step*np.eye(k)])
        return (raw+raw.T)/2
    H = hessian(1e-4)
    H2 = hessian(5e-5)
    diff = np.linalg.norm(H2-H,2)
    vals,vecs = np.linalg.eigh(H)
    pd_ok = vals[0]>0
    se = np.full(k,np.nan)
    cor = np.full((k,k),np.nan)
    if pd_ok:
        se = np.sqrt(np.diag(np.linalg.inv(H)))
        cor = np.linalg.inv(H)/np.outer(se,se)
    a,b = np.unravel_index(np.argmax(np.abs(np.nan_to_num(cor)-np.eye(k))),H.shape)
    mat = [dict(**info,p=i,q=j,H=H[r,s],corr=cor[r,s]) for r,i in enumerate(keys)
           for s,j in enumerate(keys)]
    par = [dict(**info,parameter=j,value=x[i],se=se[i],weak_vector=vecs[i,0])
           for i,j in enumerate(keys)]
    val,loss = assess(m,x,va)
    err,grad = m.objective(x,tr)
    np.testing.assert_allclose(err,row["nll"],atol=1e-10,rtol=0)
    gamma,gs = (x[-1],se[-1]) if k==14 else (np.nan,np.nan)
    summary = dict(**info,start=row["start"],logLik=-n*err,AIC=2*n*err+2*k,
                   BIC=2*n*err+k*np.log(n),**val,gamma=gamma,se=gs,
                   low=gamma-1.96*gs,high=gamma+1.96*gs,
                   min_eig=vals[0],max_eig=vals[-1],cond=np.linalg.cond(H),
                   hessian_change=diff,weak=keys[abs(vecs[:,0]).argmax()],
                   max_corr=cor[a,b],pair=keys[a]+"/"+keys[b],
                   bound_gap=8-max(abs(x)),grad=max(abs(grad)),success=row["success"])
    grids = []
    options = [("coarse",.25,None),("standard",.125,None),("fine",.0625,None)]
    if name=="t5":
        options += [("short",.125,(-7,28)),("wide",.125,(-64,68))]
    for label,h,limits in options:
        g = Grid(c,w,name,h,limits)
        d = DIST[name]
        train = g.calc(g.masses(x),tr).sum(1).mean()
        metrics,_ = assess(g,x,va)
        mean = g.initial@g.g
        out = (g.g<d.support()[0]) | (g.g>d.support()[1])
        grids.append(dict(**info,grid=label,h=h,left=g.g[0],right=g.g[-1],
                          exact_mean=d.mean(),exact_var=d.var(),mass=g.initial.sum(),
                          mean=mean,var=g.initial@((g.g-mean)**2),
                          outside=d.cdf(g.g[0])+d.sf(g.g[-1]),edge_rounding=g.initial[out].sum(),
                          train=train,change_total=n*(train-err),delta_val=metrics["joint"]-val["joint"],**metrics))
    print(name,k,summary["logLik"],summary["joint"],flush=True)
    return summary,mat,par,grids,loss


if __name__=="__main__":
    start = pd.read_csv(OUT/"starts.csv",float_precision="round_trip")
    assert len(start)==80
    fine = start.query("h==0.125")
    selected = fine.loc[fine.groupby(["dist","k"]).nll.idxmin()]
    assert len(selected)==10 and selected.success.all()
    with ProcessPoolExecutor(2,initializer=init) as pool:
        results = list(pool.map(examine,selected.to_dict("records")))
    s = pd.DataFrame([item[0] for item in results])
    for i,file in enumerate(["matrices","parameters","grid"],1):
        pd.DataFrame([r for item in results for r in item[i]]).to_csv(OUT/(file+".csv"),index=False)
    loss = {(r["dist"],r["k"]):item[-1] for r,item in zip(selected.to_dict("records"),results)}
    pairs = []
    for (name,k),v in loss.items():
        for (other,l),u in loss.items():
            if k==l or name==other:
                dif = v-u
                pairs.append(dict(dist=name,k=k,ref=other,ref_k=l,diff=dif.mean(),
                                  se=dif.std(ddof=1)/np.sqrt(len(v))))
    pd.DataFrame(pairs).to_csv(OUT/"paired.csv",index=False)
    s.to_csv(OUT/"summary.csv",index=False)
    lr = []
    for name,p in s.groupby("dist"):
        null,alt = p.sort_values("k").to_dict("records")
        stat = 2*(alt["logLik"]-null["logLik"])
        assert stat>=0
        lr.append(dict(dist=name,ll13=null["logLik"],ll14=alt["logLik"],LR=stat,
                       df=1,p_reference=chi2.sf(stat,1),
                       interior=p.bound_gap.min()>1e-4,positive=p.min_eig.min()>0,
                       worst_condition=p.cond.max()))
    pd.DataFrame(lr).to_csv(OUT/"lr.csv",index=False)
