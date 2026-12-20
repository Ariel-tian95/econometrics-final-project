from full import OUT,ROOT,np,pd,MODELS,load_params,SDIR,QDIR,FULL,Quality,dataset
from evaluate_models import predict,aggregate
from validation_s import stable_top
from itertools import combinations

def main():
    raw,ids,c,w,sha=dataset()
    frame={i:(g.path.to_numpy(),g.winner.to_numpy()) for i,g in raw.groupby("contest_id")}
    splits=pd.read_csv(ROOT.parent/"果果标准对比/results/split.csv")
    assert splits.contest_id.is_unique and set(splits.contest_id)==set(ids)
    labels=splits.set_index("contest_id").split.reindex(ids).values
    params={k:load_params(k) for k in MODELS}
    pd.DataFrame(params,index=FULL).to_csv(OUT/"frozen.csv")
    out=[]; pairs=[]; per=[]; diffs=[]
    for split,n in zip(["train","val","test"],[1200,400,400]):
        idx=np.flatnonzero(labels==split)
        assert len(idx)==n
        scores={}
        for k,x in params.items():
            m=Quality(c,w,"Q1" if k=="Q1" else "Q0")
            a,err=predict(m,x,idx,ids,frame)
            first,fair,count=stable_top(m,x,idx,ids,frame)
            a["first"]=first
            a["top1"]=fair
            a=a.drop(columns="tie_adjusted")
            scores[k]=a
            metrics=aggregate(a)
            np.testing.assert_allclose(a.strategy*a.n+a.win,a.joint)
            old=QDIR if k=="Q1" else SDIR
            if split=="val":
                ref=pd.read_csv(old/"results/summary.csv").set_index("model").loc[k]
                for col in ["joint","strategy","win","brier"]:
                    np.testing.assert_allclose(metrics[col],ref[col],atol=1e-9,rtol=0)
            if split=="train":
                ref=pd.read_csv(old/"results/best.csv").set_index("model").loc[k]
                assert abs(metrics["joint"]*n+ref.logLik)<1e-6
            out.append(dict(split=split,model=k,contests=n,entries=a.n.sum(),ties=sum(np.array(count)>1),
                            prob_error=err,**metrics))
            per.append(a.assign(model=k,split=split))
        for ref,key in combinations(MODELS,2):
            d=scores[key].copy()
            d.iloc[:,2:]=d.iloc[:,2:]-scores[ref].iloc[:,2:]
            pairs.append(dict(split=split,model=key,ref=ref,**aggregate(d)))
            diffs.append(d.assign(model=key,ref=ref,split=split))
        print(split,"passed",flush=True)
    for file,table in [("summary",pd.DataFrame(out)),("paired",pd.DataFrame(pairs)),
                       ("per_contest",pd.concat(per)),("differences",pd.concat(diffs))]:
        table.to_csv(OUT/(file+".csv"),index=False)
    print(sha,pd.DataFrame(out)[["split","model","joint","strategy","win","brier","top1","first","ties"]].to_string(index=False))
if __name__=="__main__":
    main()
