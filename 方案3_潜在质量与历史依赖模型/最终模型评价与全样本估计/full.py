from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT.parent/"最终模型恢复与机制验证"))
from simulation import np,pd,Spec,FULL,MODELS,load_params,training_start,SDIR,QDIR,gain,ndtr
from spec import Quality,load_data

def dataset():
    return load_data(ROOT.parents[1]/"田果.xlsx")

def main():
    _,ids,c,w,_=dataset()
    idx=np.arange(len(ids))
    s=Spec("S3")
    x=load_params("S3")
    fits=[]
    for i,start in enumerate([x,training_start("shared"),x+np.random.default_rng(83).normal(0,.6,14)]):
        v=s.reduce(start)
        for h in [.25,.125]:
            m=Quality(c,w,"Q0",h)
            r=s.fit(v,m,idx)
            v=r.x
            assert r.success
            fits.append(dict(start=i,h=h,logLik=-len(idx)*r.fun,success=r.success,message=r.message,
                            iterations=r.nit,gradient=max(abs(r.jac)),gap=8-max(abs(v)),**dict(zip(s.names,v))))
            print(i,h,r.fun,r.success,flush=True)
    runs=pd.DataFrame(fits)
    runs.to_csv(OUT/"fits.csv",index=False)
    v=runs.query("h==.125").sort_values("logLik").iloc[-1][s.names].to_numpy(float)
    def hessian(h):
        g=lambda z:s.obj(z,m,idx)[1]
        H=np.array([(g(v+d)-g(v-d))*len(idx)/(2*h) for d in np.eye(s.k)*h])
        return (H+H.T)/2
    H=hessian(1e-4)
    val,U=np.linalg.eigh(H)
    assert val.min()>0
    C=np.linalg.inv(H)
    se=np.sqrt(C.diagonal())
    corr=C/np.outer(se,se)
    loss=lambda z:m.calc(m.masses(s.A@z),idx).sum(1)
    D=np.column_stack([(loss(v+d)-loss(v-d))/2e-5 for d in np.eye(s.k)*1e-5])
    np.testing.assert_allclose(D.mean(0),s.obj(v,m,idx)[1],atol=1e-7)
    robust=np.sqrt(np.cov(D@C,rowvar=False).diagonal()*len(idx))
    par=pd.DataFrame(dict(name=s.names,estimate=v,se=se,low=v-1.96*se,high=v+1.96*se,
                          robust_se=robust,weak_vector=U[:,0]))
    par.to_csv(OUT/"parameters.csv",index=False)
    pd.DataFrame([dict(p=p,q=q,H=H[i,j],cov=C[i,j],corr=corr[i,j]) for i,p in enumerate(s.names)
                  for j,q in enumerate(s.names)]).to_csv(OUT/"matrices.csv",index=False)
    fine=Quality(c,w,"Q0",.0625)
    rr=s.fit(v,fine,idx)
    assert rr.success
    a,b=np.unravel_index(abs(corr-np.eye(s.k)).argmax(),corr.shape)
    diag=dict(min_eigen=val[0],condition=np.linalg.cond(H),step_error=np.linalg.norm(H-hessian(5e-5),2),
              weakest=s.names[abs(U[:,0]).argmax()],pair=s.names[a]+"/"+s.names[b],corr=corr[a,b],
              fine_max_change=max(abs(rr.x-v)),fine_logLik=-len(idx)*rr.fun)
    pd.DataFrame([diag]).to_csv(OUT/"diagnostics.csv",index=False)
    print(par.round(6).to_string(index=False),diag)
if __name__=="__main__":
    main()
