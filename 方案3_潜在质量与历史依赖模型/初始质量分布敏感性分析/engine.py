"""E12 shared likelihood. Translation-invariant gain transitions use convolutions."""
from common import E12Model, np, pd, data, OUT
from scipy import stats
from scipy.special import ndtr
from scipy.optimize import minimize

DIST = dict(normal=stats.norm(), logistic=stats.logistic(scale=np.sqrt(3)/np.pi),
            t5=stats.t(5, scale=np.sqrt(3/5)))
for a,b in [(2,5),(5,2)]:
    sd = np.sqrt(a*b/((a+b)**2*(a+b+1)))
    DIST[f"beta{a}{b}"] = stats.beta(a,b,loc=-a/(a+b)/sd,scale=1/sd)


def forward(p, k):
    z = np.convolve(p, k)[:len(p)]
    z[-1] = max(0., p.sum()-z[:-1].sum())
    return z


def backward(p, k, dk, g):
    # Remaining mass lands on last grid node, so differentiate relative to it.
    v = g-g[-1]
    adj = np.correlate(v,k,"full")[len(v)-1:] + g[-1]
    return adj, v @ np.convolve(p,dk)[:len(v)]


class Grid(E12Model):
    def __init__(self,c,w,name,h=.125,limits=None):
        super().__init__(h,c,w)
        lo,hi = limits or ({"t5":(-32,36),"logistic":(-16,28)}.get(name,(-7,28)))
        self.g = np.arange(lo,hi+h/2,h,dtype=float)
        self.edges = self.g[:-1]+h/2
        d = DIST[name]
        cdf = d.cdf(self.edges)
        self.initial = np.diff(cdf, prepend=0., append=1.)
        self.initial = self.initial.clip(min=0)
        self.initial /= self.initial.sum()
        self.z = np.arange(len(self.g))*h+h/2

    def masses(self,x,grad=False):
        full = np.r_[x,0.] if len(x)==13 else x
        a,b = self.action_probs(full,"shared")
        z = self.z - x[10:13,None]
        k = np.diff(ndtr(z),axis=1,prepend=0.)
        dk = np.diff(-np.exp(-.5*z*z)/np.sqrt(2*np.pi),axis=1,prepend=0.)
        p = a*self.initial
        q = np.array([p[0]]+[forward(p[i],k[i-1]) for i in range(1,4)])
        s = b*q[:,None,:]
        j = s.copy()
        for i in range(4):
            for l in range(1,4):
                j[i,l] = forward(s[i,l],k[l-1])
        j = j.reshape(16,-1)
        if not grad:
            return j
        def reverse(g):
            mu = np.zeros(3)
            ds = g.reshape(s.shape).copy()
            for i in range(4):
                for l in range(1,4):
                    ds[i,l],v = backward(s[i,l],k[l-1],dk[l-1],ds[i,l])
                    mu[l-1] += v
            dq = (ds*b).sum(axis=1)
            db = s*(ds-dq[:,None,:])
            dp = dq.copy()
            for i in range(1,4):
                dp[i],v = backward(p[i],k[i-1],dk[i-1],dq[i])
                mu[i-1] += v
            da = p*(dp-(a*dp).sum(axis=0))
            return np.r_[da[1:].sum(1),da[1:]@self.g,db[:,1:].sum((0,2)),
                         db[:,1:].sum((0,1))@self.g,mu,db[1:,1:].sum()][:len(x)]
        return j, reverse

    def objective(self,x,idx):
        j,rev = self.masses(x,True)
        loss,g = self.calc(j,idx,True)
        return loss,rev(g)

    def optimize(self,x,tr):
        return minimize(self.objective,x,args=(tr,),method="L-BFGS-B",jac=True,
                        bounds=[(-8.,8.)]*len(x),
                        options=dict(ftol=1e-13,gtol=3e-7,maxiter=500,maxls=40))


if __name__ == "__main__":
    c,w,tr,va,_ = data()
    x = pd.read_csv(OUT/"baseline_x.csv").estimate.to_numpy()
    original = E12Model(.125,c,w)
    rows = []
    for name in DIST:
        m = Grid(c,w,name)
        for v in (x,x[:-1]):
            j = m.masses(v)
            if name=="normal":
                ref = original.paths(np.r_[v,0.][:14],"shared")
                np.testing.assert_allclose(j,ref,atol=1e-12)
            idx = tr[:45]
            f,g = m.objective(v,idx)
            def value(y):
                return m.calc(m.masses(y),idx).sum(1).mean()
            step = 1e-5
            fd = np.array([(value(v+e)-value(v-e))/(2*step) for e in np.eye(len(v))*step])
            err = max(abs(fd-g))
            print(name,len(v),err,flush=True)
            assert err < 1e-6
            rows.append([name,len(v),err])
    pd.DataFrame(rows,columns=["dist","k","max_grad_error"]).to_csv(OUT/"gradient_check.csv",index=False)
