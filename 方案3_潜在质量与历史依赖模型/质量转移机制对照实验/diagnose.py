from quality import np,pd,data,Quality,OUT,vector
from concurrent.futures import ProcessPoolExecutor

def init():
    global ds
    ds=data()

def analyze(row):
    c,w,tr,va,_=ds
    key,hist=row["model"],row["hist"]
    tag=key if hist else key+"_no_gamma"
    x=vector(row)
    m=Quality(c,w,key,hist=hist)
    f,g=m.objective(x,tr)
    limits=np.array(m.bounds)
    gap=np.min(abs(x[:,None]-limits),axis=1)
    free=gap>1e-6
    pg=x-np.clip(x-g,*limits.T)
    # Ambient curvature extends rho smoothly past a bound for differentiation
    # only. Inference below conditions on the active set.
    def hess(eps):
        grad=lambda y:m.objective(y,tr)[1]
        H=np.stack([(grad(x+d)-grad(x-d))*len(tr)/(2*eps) for d in eps*np.eye(len(x))])
        return (H+H.T)/2
    H=hess(1e-4)
    change=np.linalg.norm(H-hess(5e-5),2)
    A=H[np.ix_(free,free)]
    eig,vec=np.linalg.eigh(A)
    assert eig[0]>0
    C=np.linalg.inv(A)
    se=np.full(len(x),np.nan)
    se[free]=np.sqrt(np.diag(C))
    corr=np.full_like(H,np.nan)
    corr[np.ix_(free,free)]=C/np.outer(se[free],se[free])
    i,j=np.unravel_index(np.argmax(abs(np.nan_to_num(corr-np.eye(len(x))))),H.shape)
    meta=dict(model=tag,ambient_min=np.linalg.eigvalsh(H)[0],ambient_cond=np.linalg.cond(H),
              free_min=eig[0],free_cond=np.linalg.cond(A),change=change,
              weakest=np.array(m.names)[free][np.argmax(abs(vec[:,0]))],
              pair=m.names[i]+"/"+m.names[j],correlation=corr[i,j],
              grad=max(abs(g)),projected=max(abs(pg)))
    par=[dict(model=tag,name=n,x=x[i],se=se[i],gradient=g[i],projected=pg[i],bound_gap=gap[i])
         for i,n in enumerate(m.names)]
    mat=[dict(model=tag,p=p,q=q,H=H[i,j],corr=corr[i,j]) for i,p in enumerate(m.names)
         for j,q in enumerate(m.names)]
    grids=[]
    if hist:
        for option,h,lim in [("coarse",.25,(-12,16)),("base",.125,(-12,16)),
                             ("wide",.125,(-24,28)),("fine_refit",.0625,(-12,16))]:
            u=Quality(c,w,key,h,hist,lim)
            y=x
            if option=="fine_refit":
                res=u.optimize(x,tr)
                assert res.success
                y=res.x
            mass=u.masses(y)
            grids.append(dict(model=tag,grid=option,h=h,lower=lim[0],upper=lim[1],
                              logLik=-u.calc(mass,tr).sum(),val=u.calc(mass,va).sum(1).mean(),
                              edge=mass[:,[0,-1]].sum(),row_err=abs(u.matrices(y)[0].sum(2)-1).max(),
                              **dict(zip(m.names,y))))
    print(meta,flush=True)
    return [meta],par,mat,grids

if __name__=="__main__":
    rows=pd.concat([pd.read_csv(OUT/(f+".csv"),float_precision="round_trip")
                    for f in ["best","no_history"]]).to_dict("records")
    with ProcessPoolExecutor(2,initializer=init) as pool:
        results=list(pool.map(analyze,rows))
    for i,name in enumerate(["curvature","parameters","matrices","grid"]):
        pd.DataFrame([v for res in results for v in res[i]]).to_csv(OUT/(name+".csv"),index=False)
