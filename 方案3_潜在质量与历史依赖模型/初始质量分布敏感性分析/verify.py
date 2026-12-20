"""Check stored numerical results without re-estimating."""
from common import np,pd,OUT,ROOT
from engine import DIST

def read(name):
    return pd.read_csv(OUT/(name+".csv"))

s = read("summary")
assert set(zip(s.dist,s.k))=={(d,k) for d in DIST for k in (13,14)}
np.testing.assert_allclose(s.AIC,-2*s.logLik+2*s.k)
np.testing.assert_allclose(s.BIC,-2*s.logLik+np.log(1200)*s.k)
assert read("baseline")["diff"].abs().max()<1e-7
assert read("gradient_check").max_grad_error.max()<1e-6
for file,n in [("starts",80),("refit",10),("profile",40)]:
    df = read(file)
    assert len(df)==n and df.success.all()
g = read("grid")
assert g.path_err.max()<1e-10 and g.mass_err.max()<1e-10
assert max(abs(g.exact_mean))<1e-12 and max(abs(g.exact_var-1))<1e-12
assert max(abs(g.mass-1))<1e-12
assert max(abs(g.query("grid=='standard'")["var"]-1))<.002
assert len(read("matrices"))==5*(14**2+13**2)
assert len(read("validation"))==20 and len(read("gamma_paired"))==5
lr = read("lr")
np.testing.assert_allclose(lr.LR,2*(lr.ll14-lr.ll13))
for name in ["density","validation","gamma"]:
    assert (ROOT/"figures"/(name+".png")).stat().st_size>10000
print("Passed: baseline, distributions, 10 model fits, grids, profiles, LR, validation and figures.")
