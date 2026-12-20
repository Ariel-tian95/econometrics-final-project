"""Posterior predictions using the same E12 likelihood as in the sensitivity study."""
from quality import OUT,HERE,PREV,np,pd,Quality,vector,data
from model import load_data
from itertools import combinations

def predict(m,x,idx,ids,frame):
    j=m.masses(x)
    cnt=m.counts[idx]
    y=m.winners[idx]
    p=np.zeros_like(cnt)
    for h in range(16):
        mask=cnt[:,h]>0
        p[mask,h]=m.winner_probability(j,cnt[mask],np.full(mask.sum(),h))
    err=max(abs((p*cnt).sum(1)-1))
    assert err<1e-10 and min(p.flat)>=0
    size=cnt.sum(1)
    champ=p[np.arange(len(idx)),y]
    first=[]
    for key,probs in zip(ids[idx],p):
        paths,labels=frame[key]
        first.append(labels[probs[paths].argmax()])
    ties=p==p.max(1,keepdims=True)
    expected=ties[np.arange(len(idx)),y]/(ties*cnt).sum(1)
    losses=m.calc(j,idx)
    np.testing.assert_allclose(-np.log(champ),losses[:,1])
    marginal=j.sum(1).reshape(4,4).sum(1)
    mid=-cnt.reshape(-1,4,4).sum(2)@np.log(marginal)
    val=pd.DataFrame(dict(contest_id=ids[idx],n=size,joint=losses.sum(1),strategy=losses[:,0]/size,
                          mid=mid/size,late=(losses[:,0]-mid)/size,win=losses[:,1],
                          brier=(cnt*p*p).sum(1)+1-2*champ,top1=first,tie_adjusted=expected))
    return val,err

def aggregate(a):
    out={}
    for col in a.columns[2:]:
        weight=a.n if col in ("mid","late","strategy") else np.ones(len(a))
        out[col]=np.average(a[col],weights=weight)
        out[col+"_se"]=np.std(weight*(a[col]-out[col]),ddof=1)/weight.mean()/np.sqrt(len(a))
    return out

def main():
    c,w,tr,va,ids=data()
    raw=load_data(HERE.parents[1]/"田果.xlsx")[0]
    frame={i:(g.path.to_numpy(),g.winner.to_numpy())
           for i,g in raw[raw.contest_id.isin(ids[va])].groupby("contest_id")}
    outputs=[]; pairs=[]; summary=[]; scores={}; checks=[]
    for file in ["best","no_history"]:
        for row in pd.read_csv(OUT/(file+".csv"),float_precision="round_trip").to_dict("records"):
            model,hist=row["model"],row["hist"]
            label=model if hist else model+"_no_gamma"
            x=vector(row)
            m=Quality(c,w,model,hist=hist)
            k=len(x)
            ll=-m.calc(m.masses(x),tr).sum()
            assert abs(ll-row["logLik"])<1e-7
            val,err=predict(m,x,va,ids,frame)
            scores[label]=val
            outputs.append(val.assign(model=label))
            summary.append(dict(model=label,k=k,logLik=ll,AIC=2*k-2*ll,BIC=k*np.log(len(tr))-2*ll,
                                **aggregate(val)))
            T=m.matrices(x)[0]
            j=m.masses(x)
            checks.append(dict(model=label,row_error=max(abs(T.sum(2)-1).flat),
                               path_error=abs(j.sum()-1),champ_error=err,min_transition=T.min(),
                               min_path=j.min(),edge_mass=j[:,[0,-1]].sum()))
            if label=="Q0":
                ref=pd.read_csv(PREV/"results/summary.csv").query("dist=='normal' and k==14").iloc[0]
                assert abs(ref.logLik-ll)<1e-6 and abs(ref.joint-val.joint.mean())<1e-6
    diffs=[]
    for ref,key in combinations(scores,2):
        d=scores[key].copy()
        d.iloc[:,2:]=d.iloc[:,2:]-scores[ref].iloc[:,2:]
        pairs.append(dict(model=key,ref=ref,**aggregate(d)))
        diffs.append(d.assign(model=key,ref=ref))
    for name,df in [("summary",pd.DataFrame(summary)),("paired",pd.DataFrame(pairs)),
                    ("per_contest",pd.concat(outputs)),("differences",pd.concat(diffs)),
                    ("normalization",pd.DataFrame(checks))]:
        df.to_csv(OUT/(name+".csv"),index=False)
    print(pd.DataFrame(summary)[["model","logLik","AIC","BIC","joint","strategy","win","brier","top1","tie_adjusted"]].to_string(index=False))

if __name__=="__main__":
    main()
