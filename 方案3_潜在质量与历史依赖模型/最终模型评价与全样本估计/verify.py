from full import OUT,ROOT,np,pd,dataset,gain,ndtr
def read(name):
    return pd.read_csv(OUT/(name+".csv"))
_,ids,c,w,_=dataset()
labels=pd.read_csv(ROOT.parent/"果果标准对比/results/split.csv").set_index("contest_id").split
a=read("per_contest")
assert len(a)==8000 and not a.duplicated(["contest_id","model"]).any()
assert a.contest_id.map(labels).eq(a.split).all()
assert a.top1.between(0,1).all()
assert read("summary").prob_error.max()<1e-10
for r in read("paired").itertuples():
    sub=a[a.split==r.split].set_index("contest_id")
    x=sub[sub.model==r.model]
    y=sub[sub.model==r.ref]
    for col in ["joint","strategy","win","brier","top1"]:
        delta=x[col]-y[col]
        wt=x.n if col=="strategy" else pd.Series(1.,index=x.index)
        diff=(wt*delta).sum()/wt.sum()
        se=(wt*(delta-diff)).std()/wt.mean()/np.sqrt(len(x))
        np.testing.assert_allclose([diff,se],[getattr(r,col),getattr(r,col+"_se")],atol=1e-12)
p=read("parameters").set_index("name")
counts=c.sum(0).reshape(4,4)
u,v,t,b=counts[0,0],counts[0,1:].sum(),counts[1:,0].sum(),counts[1:,1:].sum()
np.testing.assert_allclose([np.log(b*u/v/t),np.sqrt(1/u+1/v+1/t+1/b)],p.loc["history",["estimate","se"]].values,atol=1e-6)
assert read("fits").success.all()
print("All split IDs, 18 paired comparisons, normalization and history OR checks passed.",u,v,t,b)
results=[]
for n in ("mu_RB","mu_V","history"):
    x=p.loc[n,["estimate","low","high"]].to_numpy()
    for metric,fn in ([("odds_ratio",np.exp)] if n=="history" else [("expected_gain",gain),("positive",ndtr)]):
        results.append([n,metric,*fn(x)])
table=pd.DataFrame(results,columns=["name","metric","estimate","low","high"])
table.to_csv(OUT/"interpretation.csv",index=False)
print(table.to_string(index=False))
