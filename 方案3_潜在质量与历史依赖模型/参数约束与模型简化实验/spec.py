"""Exact linear reparameterizations of the Q0 likelihood."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
OUT.mkdir(exist_ok=True)
QDIR=ROOT.parent/"质量转移机制对照实验"
sys.path.insert(0,str(QDIR))
from quality import Quality,np,pd,data,NAMES_SHARED,training_start,minimize
from evaluate_models import aggregate,predict
from model import load_data

FULL=list(NAMES_SHARED)
# G: common R/B gain, L: no late slope, M: common mid slopes
FLAGS=dict(S0="",S1="G",S2="L",S3="GL",S4="M",S5="GLM")
E=np.eye(14)
DIFF={"G":[E[10]-E[12]],"L":[E[9]],"M":[E[3]-E[4],E[3]-E[5]]}

class Spec:
    def __init__(self,key):
        self.key=key
        cols=FULL.copy()
        flags=FLAGS[key]
        if "G" in flags:
            cols[10]=cols[12]="mu_RB"
        if "L" in flags:
            cols[9]=None
        if "M" in flags:
            cols[3:6]=["theta2_shared"]*3
        self.names=list(dict.fromkeys(v for v in cols if v))
        self.k=len(self.names)
        self.A=np.array([[float(n==v) for n in self.names] for v in cols])
        self.R=np.array([r for f in flags for r in DIFF[f]]).reshape(-1,14)
        assert self.k==[14,13,13,12,12,10][int(key[-1])]
        assert np.linalg.matrix_rank(self.A)==self.k and not np.any(self.R@self.A)
        if flags:
            assert np.linalg.matrix_rank(self.R)==14-self.k

    def reduce(self,x):
        return (self.A.T@x)/self.A.sum(0)

    def obj(self,v,m,tr):
        loss,grad=m.objective(self.A@v,tr)
        return loss,self.A.T@grad

    def fit(self,v,m,tr):
        return minimize(self.obj,v,args=(m,tr),jac=True,method="L-BFGS-B",
                        bounds=[(-8.,8.)]*self.k,
                        options=dict(ftol=1e-14,gtol=1e-7,maxiter=500,maxls=45))

def old():
    return pd.read_csv(QDIR/"results/best.csv",float_precision="round_trip").query("model=='Q0'").iloc[0]

def frame_for(ids):
    frame=load_data(ROOT.parents[1]/"田果.xlsx")[0]
    return {i:(g.path.to_numpy(),g.winner.to_numpy())
            for i,g in frame[frame.contest_id.isin(ids)].groupby("contest_id")}

def baseline():
    c,w,tr,va,ids=data()
    x=training_start("shared")
    for h in (.25,.125):
        m=Quality(c,w,"Q0",h)
        res=m.optimize(x,tr)
        assert res.success
        x=res.x
    val,_=predict(m,x,va,ids,frame_for(ids[va]))
    numbers=dict(logLik=-len(tr)*res.fun,**aggregate(val))
    prev=pd.read_csv(QDIR/"results/summary.csv").query("model=='Q0'").iloc[0]
    rows=[]
    for col in ["logLik","joint","strategy","win","brier","top1"]:
        diff=numbers[col]-prev[col]
        assert abs(diff)<1e-6
        rows.append([col,prev[col],numbers[col],diff])
    table=pd.DataFrame(rows,columns=["metric","Q0","replicated","change"])
    print(table.to_string(index=False))
    table.to_csv(OUT/"baseline.csv",index=False)
    pd.DataFrame([dict(zip(FULL,x))]).to_csv(OUT/"initial.csv",index=False)

if __name__=="__main__":
    baseline()
