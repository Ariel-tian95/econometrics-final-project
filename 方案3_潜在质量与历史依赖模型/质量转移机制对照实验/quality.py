"""Shared E12 transitions and analytic gradient. All arrays are float64."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
PREV = HERE.parent/"初始质量分布敏感性分析"
sys.path.insert(0,str(PREV))
from common import np,pd,data,NAMES_SHARED,training_start
from engine import Grid
from scipy.special import ndtr
from scipy.optimize import minimize

MODELS = ["Q0","Q1","Q2","Q3"]
def names(model,hist=True):
    return NAMES_SHARED[:13+int(hist)] + (["rho"] if model in MODELS[2:] else [])

def baseline():
    tab = pd.read_csv(PREV/"results/parameters.csv",float_precision="round_trip")
    return tab.query("dist=='normal' and k==14").set_index("parameter").loc[NAMES_SHARED,"value"].to_numpy()

class Quality(Grid):
    def __init__(self,c,w,model,h=.125,hist=True,limits=(-12,16)):
        super().__init__(c,w,"normal",h,limits)
        self.model = model
        self.keep = model in ("Q0","Q2")
        self.free = model in ("Q2","Q3")
        self.hist = hist
        self.names = names(model,hist)
        self.bounds = [(0.,1.) if n=="rho" else (-8.,8.) for n in self.names]
        self.down = self.edges[None,:] < self.g[:,None]

    def matrices(self,x):
        # Boundary columns collect tails. For retained work, cumulative mass
        # below the source node is zero, placing all failed draws on that node.
        rho = x[-1] if self.free else 1.
        loc = np.array([rho,1.,1.])[:,None]*self.g+x[10:13,None]
        z = self.edges[None,None,:] - loc[:,:,None]
        F = ndtr(z)
        D = -np.exp(-.5*z*z)/np.sqrt(2*np.pi)
        if self.keep:
            F[:,self.down] = 0.
            D[:,self.down] = 0.
        return (np.diff(F,axis=2,prepend=0.,append=1.),
                np.diff(D,axis=2,prepend=0.,append=0.))

    def masses(self,x,grad=False):
        a,b = self.action_probs(x[:14] if self.hist else np.r_[x[:13],0.],"shared")
        T,D = self.matrices(x)
        p = a*self.initial
        q = p.copy()
        for i in range(3):
            q[i+1] = p[i+1] @ T[i]
        s = b*q[:,None,:]
        j = s.copy()
        for i in range(3):
            j[:,i+1] = s[:,i+1] @ T[i]
        j = j.reshape(16,-1)
        if not grad:
            return j

        def reverse(g):
            dy = g.reshape(s.shape)
            ds = dy.copy()
            dloc = np.zeros_like(p[1:])
            for i in range(3):
                ds[:,i+1] = dy[:,i+1] @ T[i].T
                dloc[i] = (s[:,i+1]*(dy[:,i+1] @ D[i].T)).sum(0)
            dq = (ds*b).sum(1)
            db = s*(ds-dq[:,None,:])
            dp = dq.copy()
            for i in range(3):
                dp[i+1] = T[i] @ dq[i+1]
                dloc[i] += p[i+1]*(D[i] @ dq[i+1])
            da = p*(dp-(a*dp).sum(0))
            ans = np.r_[da[1:].sum(1),da[1:]@self.g,db[:,1:].sum((0,2)),
                        db[:,1:].sum((0,1))@self.g,dloc.sum(1)]
            if self.hist:
                ans = np.r_[ans,db[1:,1:].sum()]
            if self.free:
                ans = np.r_[ans,dloc[0]@self.g]
            return ans
        return j,reverse

    def optimize(self,x,tr,fixed=None):
        bounds = self.bounds.copy()
        if fixed is not None:
            assert self.free
            bounds[-1]=(fixed,fixed)
        return minimize(self.objective,x,args=(tr,),method="L-BFGS-B",jac=True,bounds=bounds,
                        options=dict(ftol=1e-13,gtol=3e-7,maxiter=450,maxls=45))

    def record(self,r,idx,fixed=None):
        pg = r.x-np.clip(r.x-r.jac,*np.array(self.bounds).T)
        if fixed is not None:
            pg[-1]=0.
        return dict(model=self.model,hist=self.hist,h=self.h,start=idx,success=r.success,
                    logLik=-1200*r.fun,nit=r.nit,grad=max(abs(r.jac)),projected=max(abs(pg)),
                    reason=r.message,**dict(zip(self.names,r.x)))

def vector(row):
    return np.array([row[n] for n in names(row["model"],row["hist"])])

def check():
    c,w,tr,va,_=data()
    x = baseline()
    old = Grid(c,w,"normal")
    models = [Quality(c,w,key) for key in MODELS]
    a,b,d,e = models
    for u,v in [(a,d),(b,e)]:
        np.testing.assert_array_equal(u.matrices(x)[0],v.matrices(np.r_[x,1.])[0])
        np.testing.assert_array_equal(u.masses(x),v.masses(np.r_[x,1.]))
    np.testing.assert_allclose(a.calc(a.masses(x),tr),old.calc(old.masses(x),tr),atol=1e-9,rtol=0)
    rows=[]
    for m in models:
        v = np.r_[x,.42] if m.free else x
        T,_ = m.matrices(v)
        assert T.min()>=0. and max(abs(T.sum(2)-1).flat)<1e-12
        assert (np.tril(T,-1).sum()==0)==m.keep
        sub=tr[:40]
        f,g=m.objective(v,sub)
        loss=lambda y:m.calc(m.masses(y),sub).sum(1).mean()
        fd = np.array([(loss(v+i)-loss(v-i))/2e-5 for i in np.eye(len(v))*1e-5])
        assert max(abs(fd-g))<1e-6
        rows.append(dict(model=m.model,gradient_error=max(abs(fd-g)),equivalence_error=0.,
                         row_error=max(abs(T.sum(2)-1).flat)))
    result = pd.DataFrame(rows)
    print(result)
    result.to_csv(OUT/"checks.csv",index=False)

if __name__=="__main__":
    check()
