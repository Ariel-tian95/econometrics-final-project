"""Continuous two-stage contests. No latent draws enter the estimator."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
OUT.mkdir(exist_ok=True)
SDIR=ROOT.parent/"参数约束与模型简化实验"
sys.path.insert(0,str(SDIR))
from spec import np,pd,Spec,FULL,data,training_start,QDIR
from engine import Grid
from scipy.special import ndtr

MODELS=["S3","S0","S5","Q1"]
def load_params(key):
    folder=QDIR if key=="Q1" else SDIR
    best=pd.read_csv(folder/"results/best.csv",float_precision="round_trip").set_index("model")
    return best.loc[key,FULL].to_numpy(float)

def distribution(key):
    directory=QDIR if key=="Q1" else SDIR
    mat=pd.read_csv(directory/"results/matrices.csv",float_precision="round_trip")
    spec=Spec("S0" if key=="Q1" else key)
    H=mat[mat.model==key].pivot(index="p",columns="q",values="H").loc[spec.names,spec.names].to_numpy()
    return spec,spec.reduce(load_params(key)),np.linalg.inv(H)

def draw(n,rng):
    return (rng.standard_normal(n),rng.random(n),rng.standard_normal(n),
            rng.random(n),rng.standard_normal(n))

def action(q,u,x,mid=None):
    if mid is None:
        z=x[:3]+q[:,None]*x[3:6]
    else:
        z=x[6:9]+(x[9]*q+x[13]*(mid>0))[:,None]
    p=np.exp(z)
    total=1+p.sum(1)
    return ((u*total)[:,None] >= np.column_stack((np.ones(len(q)),1+p[:,:2].cumsum(1)))).sum(1)

def update(q,a,e,x,keep):
    delta=np.r_[0.,x[10:13]][a]+e
    return q+np.where(a==0,0,np.maximum(0.,delta) if keep else delta)

def play(x,z,keep=True):
    q,u,e,v,f=z
    a=action(q,u,x)
    q1=update(q,a,e,x,keep)
    b=action(q1,v,x,a)
    return a,b,update(q1,b,f,x,keep)

def layout(sizes):
    ids=np.repeat(np.arange(len(sizes)),sizes)
    start=np.r_[0,np.cumsum(sizes)[:-1]]
    return ids,start

def contest(x,z,design,keep=True):
    ids,start=design
    a,b,final=play(x,z,keep)
    winner=final==np.maximum.reduceat(final,start)[ids]
    assert np.all(np.add.reduceat(winner,start)==1)
    path=4*a+b
    cnt=np.bincount(16*ids+path,minlength=16*len(start)).reshape(-1,16)
    return cnt,path[winner]

def gain(mu,keep=True):
    return mu*ndtr(mu)+np.exp(-.5*mu**2)/np.sqrt(2*np.pi) if keep else mu
