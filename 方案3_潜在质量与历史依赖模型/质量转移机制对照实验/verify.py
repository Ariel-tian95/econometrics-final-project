"""Recompute uncertainty for the change in gamma, then audit stored results."""
from quality import OUT,PREV,HERE,pd,np,data,Quality,vector
from scipy.stats import binomtest

def read(n):
    return pd.read_csv(OUT/(n+".csv"),float_precision="round_trip")

c,w,tr,va,ids=data()
s=read("summary")
val=read("per_contest")
assert len(val)==8*400 and set(val.contest_id)==set(ids[va])
assert len(read("differences"))==28*400
for f in ("starts","no_history_starts"):
    r=read(f)
    assert len(r)==32 and r.success.all()
assert read("stress").ok.all()
for key in ["Q2","Q3"]:
    assert read(key+"_profile").success.all()
assert len(read("changes"))==80
assert read("checks").gradient_error.max()<1e-6
n=read("normalization")
assert n[["row_error","path_error","champ_error"]].max().max()<1e-11
assert n[["min_transition","min_path"]].min().min()>=0
np.testing.assert_allclose(s.AIC,2*s.k-2*s.logLik)
np.testing.assert_allclose(s.BIC,np.log(len(tr))*s.k-2*s.logLik)
for file in ("fit","gains","profile","success","correlations"):
    assert (HERE/"figures"/(file+".png")).stat().st_size>10000
M=read("matrices")
z=[]
for row in read("best").to_dict("records")[:2]:
    model=row["model"]
    m=Quality(c,w,model)
    x=vector(row)
    H=M[M.model==model].pivot(index="p",columns="q",values="H").loc[m.names,m.names].values
    direction=np.linalg.inv(H)[-1]
    def influence(h):
        def loss(t):
            return m.calc(m.masses(x+t*direction),tr).sum(1)
        return (loss(-h)-loss(h))/(2*h)
    inf=influence(1e-4)
    np.testing.assert_allclose(inf,influence(5e-5),atol=1e-8)
    z.append(inf)
diff=read("best").history.diff().iloc[1]
se=np.std(z[1]-z[0],ddof=1)*np.sqrt(len(tr))
top=read("differences").query("model=='Q1' and ref=='Q0'").top1
p=binomtest((top>0).sum(),(top!=0).sum()).pvalue
stats=dict(gamma_delta=diff,se=se,lower=diff-1.96*se,upper=diff+1.96*se,
           top_Q1_only=(top>0).sum(),top_Q0_only=(top<0).sum(),exact_p=p)
print(stats)
pd.DataFrame([stats]).to_csv(OUT/"paired_extra.csv",index=False)
print("Passed validation-only ID audit, 64 optimization stages, profile, IC, normalization and figure checks.")
