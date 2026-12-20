"""Observed information, sandwich covariance and training likelihood tests."""
from spec import OUT,Quality,Spec,FLAGS,FULL,data,np,pd
from scipy.stats import chi2
from concurrent.futures import ProcessPoolExecutor

def init():
    global ds
    ds=data()

def examine(row):
    c,w,tr,va,_=ds
    key=row["model"]
    s=Spec(key)
    m=Quality(c,w,"Q0")
    v=s.reduce(np.array([row[n] for n in FULL]))
    x=s.A@v
    obj=lambda u:s.obj(u,m,tr)
    def calc(u):
        return m.calc(m.masses(s.A@u),tr).sum(axis=1)
    n=len(tr)
    def hess(h):
        H=np.stack([n*(obj(v+d)[1]-obj(v-d)[1])/(2*h) for d in np.eye(s.k)*h])
        return (H+H.T)/2
    H=hess(1e-4)
    change=np.linalg.norm(H-hess(5e-5),2)
    eig,U=np.linalg.eigh(H)
    assert eig[0]>change
    C=np.linalg.inv(H)
    se=np.sqrt(np.diag(C))
    cor=C/np.outer(se,se)
    # One independent score contribution per contest.
    h=1e-5
    D=np.column_stack([(calc(v+d)-calc(v-d))/(2*h) for d in np.eye(s.k)*h])
    grad_check=max(abs(D.mean(0)-obj(v)[1]))
    u=s.reduce(np.array([-.8,-1.,-.9,.3,-.2,.4,-.6,-.8,-.7,.25,.6,.3,.7,.5]))
    fd=np.array([(calc(u+d).mean()-calc(u-d).mean())/(2*h) for d in np.eye(s.k)*h])
    err=max(abs(obj(u)[1]-fd))
    assert max(err,grad_check)<1e-6
    influence=-D@C
    robust=np.cov(influence,rowvar=False)*n
    scale=np.sqrt(np.diag(H))
    scaled=H/np.outer(scale,scale)
    i,j=np.unravel_index(np.argmax(abs(cor-np.eye(s.k))),H.shape)
    meta=dict(model=key,k=s.k,min_eig=eig[0],max_eig=eig[-1],condition=np.linalg.cond(H),
              scaled_cond=np.linalg.cond(scaled),step_error=change,grad_check=grad_check,
              offopt_check=err,weak=s.names[abs(U[:,0]).argmax()],pair=s.names[i]+"/"+s.names[j],
              max_corr=cor[i,j],grad=max(abs(obj(v)[1])),gap=8-max(abs(v)))
    mats=[dict(model=key,p=p,q=q,H=H[a,b],cov=C[a,b],corr=cor[a,b],sandwich=robust[a,b])
          for a,p in enumerate(s.names) for b,q in enumerate(s.names)]
    pars=[dict(model=key,name=name,value=v[a],se=se[a],low=v[a]-1.96*se[a],high=v[a]+1.96*se[a],
               sandwich_se=np.sqrt(robust[a,a]),eigen_loading=U[a,0],gradient=obj(v)[1][a])
          for a,name in enumerate(s.names)]
    print(meta,flush=True)
    return meta,mats,pars,C,robust,influence@s.A.T

def test(rows,results):
    tests=[]; contrasts=[]; shifts=[]
    base=rows[0]
    x=np.array([base[n] for n in FULL])
    C,B,influence=results[0][3:]
    for row,result in zip(rows[1:],results[1:]):
        name=row["model"]
        R=Spec(name).R
        r=R@x
        df=np.linalg.matrix_rank(R)
        assert df==14-row["k"]
        def wald(V):
            return r@np.linalg.solve(R@V@R.T,r)
        W=wald(C)
        Ws=wald(B)
        LR=2*(base["logLik"]-row["logLik"])
        assert LR>=-1e-6
        tests.append(dict(model=name,df=df,Wald=W,p_Wald=chi2.sf(W,df),LR=LR,p_LR=chi2.sf(LR,df),
                          sandwich_Wald=Ws,p_sandwich=chi2.sf(Ws,df)))
        for j,vec in enumerate(R):
            sd=np.sqrt(vec@C@vec)
            contrasts.append(dict(model=name,contrast=" - ".join(np.array(FULL)[vec!=0]),
                                  estimate=r[j],se=sd,low=r[j]-1.96*sd,high=r[j]+1.96*sd))
        for j in range(10,14):
            delta=row[FULL[j]]-x[j]
            sd=np.std(result[-1][:,j]-influence[:,j],ddof=1)*np.sqrt(len(influence))
            shifts.append(dict(model=name,name=FULL[j],delta=delta,paired_se=sd,low=delta-1.96*sd,high=delta+1.96*sd))
    nested=[]
    for a in rows:
        for b in rows:
            if set(FLAGS[a["model"]])<set(FLAGS[b["model"]]):
                lr=2*(a["logLik"]-b["logLik"])
                df=a["k"]-b["k"]
                nested.append(dict(unrestricted=a["model"],restricted=b["model"],df=df,LR=lr,p=chi2.sf(lr,df)))
    for table,file in [(tests,"tests"),(contrasts,"contrasts"),(shifts,"paired_parameters"),(nested,"nested")]:
        pd.DataFrame(table).to_csv(OUT/(file+".csv"),index=False)

if __name__=="__main__":
    rows=pd.read_csv(OUT/"best.csv",float_precision="round_trip").to_dict("records")
    with ProcessPoolExecutor(2,initializer=init) as pool:
        results=list(pool.map(examine,rows))
    pd.DataFrame([r[0] for r in results]).to_csv(OUT/"curvature.csv",index=False)
    for i,file in [(1,"matrices"),(2,"parameters")]:
        pd.DataFrame([v for r in results for v in r[i]]).to_csv(OUT/(file+".csv"),index=False)
    test(rows,results)
