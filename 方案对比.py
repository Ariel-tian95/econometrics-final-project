# -*- coding: utf-8 -*-
"""
Three competing specifications, same 80/20 contest split.
  S1 : conditional logit (no latent variables)   -- baseline
  S2 : joint reduced form P(A2)P(A3|A2)P(W|A2,A3) -- no latent variables
  S3 : random-effects conditional logit (one latent q, integrated) -- complex likelihood
ASCII output on purpose (console encoding); a Chinese summary is written to 方案对比结果.md
"""
import time
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import logsumexp
from scipy.optimize import minimize
from statsmodels.discrete.conditional_models import ConditionalLogit
from statsmodels.discrete.discrete_model import MNLogit

np.random.seed(42)
COLS = ['r2', 'v2', 'b2', 'r3', 'v3', 'b3']

# ------------------------------------------------------------------ data
df = pd.read_excel('田果.xlsx')
df['A2'] = np.select([df['do-both2'] == 1, df['redesign2'] == 1, df['revise2'] == 1], [3, 1, 2], 0)
df['A3'] = np.select([df['do-both3'] == 1, df['redesign3'] == 1, df['revise3'] == 1], [3, 1, 2], 0)
df['any2'] = (df['A2'] > 0).astype(int)
df['any3'] = (df['A3'] > 0).astype(int)
df['r2'] = (df['redesign2'] == 1).astype(int)
df['v2'] = (df['revise2'] == 1).astype(int)
df['b2'] = (df['do-both2'] == 1).astype(int)
df['r3'] = (df['redesign3'] == 1).astype(int)
df['v3'] = (df['revise3'] == 1).astype(int)
df['b3'] = (df['do-both3'] == 1).astype(int)
df['size'] = df.groupby('contest_id')['contest_id'].transform('size')

contests = df['contest_id'].unique()
rng = np.random.default_rng(2024)
test_ids = set(rng.choice(contests, size=int(len(contests) * 0.2), replace=False))
train_ids = set(contests) - test_ids
train = df[df['contest_id'].isin(train_ids)].copy()
test = df[df['contest_id'].isin(test_ids)].copy()

def cl_metrics(model, frame, cols):
    xb = frame[cols].values @ model.params.values
    t = frame.copy()
    t['xb'] = xb
    t['e'] = np.exp(t['xb'] - t.groupby('contest_id')['xb'].transform('max'))
    t['p'] = t['e'] / t.groupby('contest_id')['e'].transform('sum')
    ll = -np.log(t.loc[t['winner'] == 1, 'p']).mean()
    brier = ((t['p'] - t['winner']) ** 2).mean()
    top1 = t.loc[t.groupby('contest_id')['p'].idxmax(), 'winner'].mean()
    return ll, brier, top1

def cl_fit(frame, cols):
    return ConditionalLogit(frame['winner'], frame[cols], groups=frame['contest_id']).fit(disp=0)

rows = []

# ------------------------------------------------------------------ S1
t0 = time.time()
s1a = cl_fit(train, ['any2', 'any3'])
m = cl_metrics(s1a, test, ['any2', 'any3'])
rows.append(dict(scheme='S1a M1(any)', target='win', k=s1a.params.size, ll=s1a.llf,
                 logloss=m[0], brier=m[1], top1=m[2], sec=time.time() - t0))

t0 = time.time()
s1b = cl_fit(train, COLS)
m = cl_metrics(s1b, test, COLS)
rows.append(dict(scheme='S1b M1(4cat)', target='win', k=s1b.params.size, ll=s1b.llf,
                 logloss=m[0], brier=m[1], top1=m[2], sec=time.time() - t0))

# ------------------------------------------------------------------ S2 joint reduced form
t0 = time.time()
d = df.copy().sort_values(['solver_id', 'contest_id']).copy()
d['n_prior'] = d.groupby('solver_id').cumcount()
d['prior_win'] = d.groupby('solver_id')['winner'].cumsum() - d['winner']
d['prior_any'] = d.groupby('solver_id')['any2'].cumsum() - d['any2']
d['hist_win'] = (d['prior_win'] / d['n_prior'].replace(0, np.nan)).fillna(d['winner'].mean())
d['hist_any'] = (d['prior_any'] / d['n_prior'].replace(0, np.nan)).fillna(d['any2'].mean())
CTRL = ['size', 'contest_obs', 'hist_win', 'hist_any', 'n_prior']
dtr = d[d['contest_id'].isin(train_ids)].copy()
dte = d[d['contest_id'].isin(test_ids)].copy()

X = sm.add_constant(dtr[CTRL])
try:
    m2a = MNLogit(dtr['A2'], X).fit(disp=0, cov_type='cluster', cov_kwds={'groups': dtr['contest_id']})
except Exception:
    m2a = MNLogit(dtr['A2'], X).fit(disp=0, cov_type='HC1')
A2d_tr = pd.get_dummies(dtr['A2'], prefix='A2', drop_first=True).astype(int)
X3 = sm.add_constant(pd.concat([A2d_tr, dtr[CTRL]], axis=1))
try:
    m2b = MNLogit(dtr['A3'], X3).fit(disp=0, cov_type='cluster', cov_kwds={'groups': dtr['contest_id']})
except Exception:
    m2b = MNLogit(dtr['A3'], X3).fit(disp=0, cov_type='HC1')

# test predictions for choices
Xte = sm.add_constant(dte[CTRL])
pA2 = np.asarray(m2a.predict(Xte))
llA2 = -np.mean(np.log(pA2[np.arange(len(dte)), dte['A2'].values]))
A2d_te = pd.get_dummies(dte['A2'], prefix='A2', drop_first=True).astype(int)
A2d_te = A2d_te.reindex(columns=A2d_tr.columns, fill_value=0)
X3te = sm.add_constant(pd.concat([A2d_te, dte[CTRL]], axis=1))
pA3 = np.asarray(m2b.predict(X3te))
llA3 = -np.mean(np.log(pA3[np.arange(len(dte)), dte['A3'].values]))

m = cl_metrics(s1b, test, COLS)
k_joint = m2a.params.size + m2b.params.size + s1b.params.size
ll_joint = m2a.llf + m2b.llf + s1b.llf
rows.append(dict(scheme='S2 joint logit', target='joint', k=k_joint, ll=ll_joint,
                 logloss=m[0], brier=m[1], top1=m[2], sec=time.time() - t0))
print('S2 choice logloss: A2=%.4f  A3=%.4f  (train LL A2=%.2f, A3=%.2f)' %
      (llA2, llA3, m2a.llf, m2b.llf))

# ------------------------------------------------------------------ S3 random-effects conditional logit
def build_ct(frame):
    groups = {}
    for cid, g in frame.groupby('contest_id'):
        groups.setdefault(len(g), []).append(g)
    out = {}
    for n, gs in groups.items():
        out[n] = {'x': np.stack([g[COLS].values for g in gs]),      # (C,n,K)
                  'w': np.stack([g['winner'].values for g in gs])}   # (C,n)
    return out

def make_q(data, R, seed, antithetic=True):
    rng = np.random.default_rng(seed)
    out = {}
    for n in data:
        C = data[n]['x'].shape[0]
        if antithetic:
            h = R // 2
            q = np.concatenate([rng.standard_normal((h, C, n)),
                                -rng.standard_normal((h, C, n))], axis=0)
        else:
            q = rng.standard_normal((R, C, n))
        out[n] = q
    return out

def neg_ll_ct(theta, data, draws, R):
    beta, logsig = theta[:-1], theta[-1]
    sig = np.exp(logsig)
    total = 0.0
    for n, d in data.items():
        eta = draws[n] * sig + (d['x'] @ beta)[None, :, :]         # (R,C,n)
        lp = (eta * d['w'][None]).sum(-1) - logsumexp(eta, axis=-1)  # (R,C)
        total += (logsumexp(lp, axis=0) - np.log(R)).sum()
    return -total

def fit_ct(data, R, seed, beta0=None, maxiter=200):
    theta0 = np.concatenate([np.zeros(len(COLS)) if beta0 is None else beta0, [0.0]])
    draws = make_q(data, R, seed)
    res = minimize(neg_ll_ct, theta0, args=(data, draws, R), method='L-BFGS-B',
                   options={'maxiter': maxiter})
    return res, draws

def predict_ct(theta, data, R=200, seed=7):
    beta, logsig = theta[:-1], theta[-1]
    sig = np.exp(logsig)
    rng = np.random.default_rng(seed)
    ll_sum = 0.0; n_contest = 0; brier_num = 0.0; n_row = 0; top1_hit = 0
    for n, d in data.items():
        C = d['x'].shape[0]
        q = np.concatenate([rng.standard_normal((R // 2, C, n)),
                            -rng.standard_normal((R // 2, C, n))], axis=0)
        eta = q * sig + (d['x'] @ beta)[None]
        p = np.exp(eta - eta.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        pbar = p.mean(0)                      # (C,n)
        w = d['w']
        ll_sum += -np.log((w * pbar).sum(1)).sum()
        n_contest += w.shape[0]
        brier_num += ((pbar - w) ** 2).sum()
        n_row += w.size
        top1_hit += (w.argmax(1) == pbar.argmax(1)).sum()
    return ll_sum / n_contest, brier_num / n_row, top1_hit / n_contest

def num_hess(f, x, h=1e-3):
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            ei = np.zeros(n); ej = np.zeros(n)
            ei[i] = h; ej[j] = h
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej)
                                 - f(x - ei + ej) + f(x - ei - ej)) / (4 * h * h)
    return H

t0 = time.time()
train_ct = build_ct(train)
test_ct = build_ct(test)
R_FIT = 200
res3, draws3 = fit_ct(train_ct, R_FIT, seed=123)
m = predict_ct(res3.x, test_ct, R=200)
rows.append(dict(scheme='S3 random-effect q', target='win', k=len(res3.x), ll=-res3.fun,
                 logloss=m[0], brier=m[1], top1=m[2], sec=time.time() - t0))
print('S3 beta =', np.round(res3.x[:-1], 3))
print('S3 sigma = %.3f (log %.3f)' % (np.exp(res3.x[-1]), res3.x[-1]))
print('S3 converged:', res3.success, '| grad inf-norm %.2e' %
      np.max(np.abs(res3.jac)) if hasattr(res3, 'jac') else '')
try:
    H = num_hess(lambda th: neg_ll_ct(th, train_ct, draws3, R_FIT), res3.x)
    se = np.sqrt(np.diag(np.linalg.pinv(H)))
    print('S3 beta SE =', np.round(se[:-1], 3), '| sigma SE(log) = %.3f' % se[-1])
except Exception as e:
    print('S3 Hessian failed:', e)

# sigma profile (fix sigma, optimize beta)
print('S3 sigma profile (neg LL; lower is better):')
prof = []
for s in [0.05, 0.25, 0.5, 1.0, 2.0, 4.0]:
    def f(b, s=s):
        return neg_ll_ct(np.concatenate([b, [np.log(s)]]), train_ct, draws3, R_FIT)
    rr = minimize(f, res3.x[:-1], method='L-BFGS-B', options={'maxiter': 100})
    prof.append((s, rr.fun))
    print('  sigma=%.2f  negLL=%.2f' % (s, rr.fun))

# recovery for S3
true_beta = s1b.params[COLS].values
true_sig = 1.0
rng2 = np.random.default_rng(77)
rec_ids = rng2.choice(sorted(train_ids), size=800, replace=False)
sim = {}
for cid in rec_ids:
    g = train[train['contest_id'] == cid]
    n = len(g)
    x = g[COLS].values
    q = rng2.standard_normal(n)
    eta = true_sig * q + x @ true_beta
    w = np.zeros(n); w[int(np.argmax(eta + rng2.gumbel(size=n)))] = 1
    sim.setdefault(n, []).append({'x': x, 'w': w})
sim_data = {n: {'x': np.stack([r['x'] for r in rs]), 'w': np.stack([r['w'] for r in rs])}
            for n, rs in sim.items()}
res_rec, _ = fit_ct(sim_data, R_FIT, seed=555)
bias = res_rec.x[:-1] - true_beta
print('S3 recovery (800 contests, Gumbel noise, R=%d):' % R_FIT)
print('  true beta =', np.round(true_beta, 3))
print('  est  beta =', np.round(res_rec.x[:-1], 3))
print('  bias      =', np.round(bias, 3), '| max abs bias %.3f' % np.max(np.abs(bias)))
print('  true sigma = %.2f | est sigma = %.3f' % (true_sig, np.exp(res_rec.x[-1])))

# ------------------------------------------------------------------ table
out = pd.DataFrame(rows)
out['ll'] = out['ll'].round(1)
out[['logloss', 'brier', 'top1']] = out[['logloss', 'brier', 'top1']].round(4)
out['sec'] = out['sec'].round(1)
print('\n=== comparison (same 80/20 split) ===')
print(out.to_string(index=False))

# Chinese summary file
with open('方案对比结果.md', 'w', encoding='utf-8') as f:
    f.write('# 三个方案的对比结果（同一 80/20 划分）\n\n')
    f.write('## 赢家预测\n\n')
    try:
        f.write(out.to_markdown(index=False))
    except Exception:
        f.write('```text\n' + out.to_string(index=False) + '\n```')
    f.write('\n\n## 说明\n\n')
    f.write('- S2 的赢家预测部分与 S1b 相同（同一个 6 哑变量条件 Logit）；S2 的增量在策略选择方程。\n')
    f.write('- S2 选择方程测试集 log loss：A2 = %.4f，A3 = %.4f。\n' % (llA2, llA3))
    f.write('- S3 的 sigma = %.3f（log 尺度 %.3f）。\n' % (np.exp(res3.x[-1]), res3.x[-1]))
    f.write('- S3 sigma profile（固定 sigma，优化 beta）：\n\n')
    for s, v in prof:
        f.write('  - sigma=%.2f：negLL=%.2f\n' % (s, v))
    f.write('\n- S3 恢复（800 场，含 Gumbel 噪声，R=%d）：最大绝对偏差 %.3f；真 sigma=1.0，估计 %.3f。\n'
            % (R_FIT, np.max(np.abs(bias)), np.exp(res_rec.x[-1])))
print('\nwritten: 方案对比结果.md')
