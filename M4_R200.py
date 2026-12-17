# -*- coding: utf-8 -*-
"""Full M4 recovery: same TRUE/sample as notebook, R=50 (reproduce) vs R=200."""
import time
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.optimize import minimize

NAMES = ['beta1', 'a21', 'a22', 'a23', 'theta2', 'bR', 'bV', 'bB',
         'a31', 'a32', 'a33', 'theta3', 'bR3', 'bV3', 'bB3', 'w1', 'w2']
TRUE = np.array([1.0, -1.0, -1.0, -1.0, 0.8, 0.5, 0.3, 0.6,
                 -1.0, -1.0, -1.0, 0.8, 0.4, 0.2, 0.5, 1.0, 0.5])


def simulate(theta, sizes, rng):
    (beta1, a21, a22, a23, theta2, bR, bV, bB,
     a31, a32, a33, theta3, bR3, bV3, bB3, w1, w2) = theta
    recs = []
    for n in sizes:
        q = rng.standard_normal(n)
        s2 = beta1 * q + rng.standard_normal(n)
        U2 = np.column_stack([np.zeros(n), a21 + theta2 * s2,
                              a22 + theta2 * s2, a23 + theta2 * s2])
        P2 = np.exp(U2 - U2.max(axis=1, keepdims=True))
        P2 /= P2.sum(axis=1, keepdims=True)
        A2 = np.array([rng.choice(4, p=P2[i]) for i in range(n)])
        r2 = (A2 == 1).astype(int); v2 = (A2 == 2).astype(int); b2 = (A2 == 3).astype(int)
        q1 = q + bR * r2 + bV * v2 + bB * b2
        U3 = np.column_stack([np.zeros(n), a31 + theta3 * q1,
                              a32 + theta3 * q1, a33 + theta3 * q1])
        P3 = np.exp(U3 - U3.max(axis=1, keepdims=True))
        P3 /= P3.sum(axis=1, keepdims=True)
        A3 = np.array([rng.choice(4, p=P3[i]) for i in range(n)])
        r3 = (A3 == 1).astype(int); v3 = (A3 == 2).astype(int); b3 = (A3 == 3).astype(int)
        q2 = q1 + bR3 * r3 + bV3 * v3 + bB3 * b3
        s3 = w1 * q2 + w2 * s2 + rng.gumbel(size=n)   # 关键：Gumbel 噪声
        W = np.zeros(n, dtype=int); W[np.argmax(s3)] = 1
        recs.append(dict(n=n, A2=A2, A3=A3, r2=r2, v2=v2, b2=b2,
                         r3=r3, v3=v3, b3=b3, winner=W))
    return recs


def build_from_recs(recs):
    by_size = {}
    for r in recs:
        by_size.setdefault(r['n'], []).append(r)
    data = {}
    keys = ['A2', 'A3', 'r2', 'v2', 'b2', 'r3', 'v3', 'b3', 'winner']
    for n, rs in by_size.items():
        data[n] = {k: np.stack([r[k] for r in rs]) for k in keys}
    return data


def make_draws(data, R, seed):
    rng = np.random.default_rng(seed)
    draws = {}
    for n, d in data.items():
        C = d['A2'].shape[0]
        half = R // 2
        u = np.concatenate([rng.standard_normal((half, C, n)),
                            -rng.standard_normal((half, C, n))], axis=0)
        e = np.concatenate([rng.standard_normal((half, C, n)),
                            -rng.standard_normal((half, C, n))], axis=0)
        draws[n] = {'u': u, 'e2': e}
    return draws


def neg_ll(theta, data, draws, R):
    (beta1, a21, a22, a23, theta2, bR, bV, bB,
     a31, a32, a33, theta3, bR3, bV3, bB3, w1, w2) = theta
    total = 0.0
    for n, d in data.items():
        C = d['A2'].shape[0]
        u = draws[n]['u'][:, :C, :]; e2 = draws[n]['e2'][:, :C, :]
        q = u
        s2 = beta1 * q + e2
        U2 = np.stack([np.zeros_like(s2), a21 + theta2 * s2,
                       a22 + theta2 * s2, a23 + theta2 * s2], axis=-1)
        lp2 = np.take_along_axis(U2, d['A2'][None, :, :, None], axis=-1).squeeze(-1) \
              - logsumexp(U2, axis=-1)
        q1 = q + bR * d['r2'][None] + bV * d['v2'][None] + bB * d['b2'][None]
        U3 = np.stack([np.zeros_like(q1), a31 + theta3 * q1,
                       a32 + theta3 * q1, a33 + theta3 * q1], axis=-1)
        lp3 = np.take_along_axis(U3, d['A3'][None, :, :, None], axis=-1).squeeze(-1) \
              - logsumexp(U3, axis=-1)
        q2 = q1 + bR3 * d['r3'][None] + bV3 * d['v3'][None] + bB3 * d['b3'][None]
        s3 = w1 * q2 + w2 * s2
        lp_w = (s3 * d['winner'][None]).sum(axis=-1) - logsumexp(s3, axis=-1)
        Lr = (lp2 + lp3).sum(axis=-1) + lp_w
        total += (logsumexp(Lr, axis=0) - np.log(R)).sum()
    return -total


def grad_ll(theta, data, draws, R):
    (beta1, a21, a22, a23, theta2, bR, bV, bB,
     a31, a32, a33, theta3, bR3, bV3, bB3, w1, w2) = theta
    total = np.zeros(len(theta))
    for n, d in data.items():
        C = d['A2'].shape[0]
        u = draws[n]['u'][:, :C, :]; e2 = draws[n]['e2'][:, :C, :]
        q = u
        s2 = beta1 * q + e2
        U2 = np.stack([np.zeros_like(s2), a21 + theta2 * s2,
                       a22 + theta2 * s2, a23 + theta2 * s2], axis=-1)
        P2 = np.exp(U2 - U2.max(axis=-1, keepdims=True)); P2 /= P2.sum(axis=-1, keepdims=True)
        delta2 = np.eye(4)[d['A2']][None] - P2
        S2 = delta2[..., 1:].sum(axis=-1)
        q1 = q + bR * d['r2'][None] + bV * d['v2'][None] + bB * d['b2'][None]
        U3 = np.stack([np.zeros_like(q1), a31 + theta3 * q1,
                       a32 + theta3 * q1, a33 + theta3 * q1], axis=-1)
        P3 = np.exp(U3 - U3.max(axis=-1, keepdims=True)); P3 /= P3.sum(axis=-1, keepdims=True)
        delta3 = np.eye(4)[d['A3']][None] - P3
        S3 = delta3[..., 1:].sum(axis=-1)
        q2 = q1 + bR3 * d['r3'][None] + bV3 * d['v3'][None] + bB3 * d['b3'][None]
        s3 = w1 * q2 + w2 * s2
        Pw = np.exp(s3 - s3.max(axis=-1, keepdims=True)); Pw /= Pw.sum(axis=-1, keepdims=True)
        dw = d['winner'][None] - Pw
        lp2 = np.take_along_axis(U2, d['A2'][None, :, :, None], axis=-1).squeeze(-1) \
              - logsumexp(U2, axis=-1)
        lp3 = np.take_along_axis(U3, d['A3'][None, :, :, None], axis=-1).squeeze(-1) \
              - logsumexp(U3, axis=-1)
        Lr = (lp2 + lp3).sum(axis=-1) + (s3 * d['winner'][None]).sum(axis=-1) \
             - logsumexp(s3, axis=-1)
        Wt = np.exp(Lr - logsumexp(Lr, axis=0)[None, :])
        g = {}
        g['a21'] = delta2[..., 1].sum(axis=-1); g['a22'] = delta2[..., 2].sum(axis=-1)
        g['a23'] = delta2[..., 3].sum(axis=-1); g['theta2'] = (s2 * S2).sum(axis=-1)
        g['a31'] = delta3[..., 1].sum(axis=-1); g['a32'] = delta3[..., 2].sum(axis=-1)
        g['a33'] = delta3[..., 3].sum(axis=-1); g['theta3'] = (q1 * S3).sum(axis=-1)
        g['beta1'] = (q * (theta2 * S2 + w2 * dw)).sum(axis=-1)
        g['bR'] = ((theta3 * S3 + w1 * dw) * d['r2'][None]).sum(axis=-1)
        g['bV'] = ((theta3 * S3 + w1 * dw) * d['v2'][None]).sum(axis=-1)
        g['bB'] = ((theta3 * S3 + w1 * dw) * d['b2'][None]).sum(axis=-1)
        g['bR3'] = (w1 * dw * d['r3'][None]).sum(axis=-1)
        g['bV3'] = (w1 * dw * d['v3'][None]).sum(axis=-1)
        g['bB3'] = (w1 * dw * d['b3'][None]).sum(axis=-1)
        g['w1'] = (dw * q2).sum(axis=-1); g['w2'] = (dw * s2).sum(axis=-1)
        for k, name in enumerate(NAMES):
            total[k] += (Wt * g[name]).sum()
    return -total


def unpack(x):
    beta1 = np.exp(x[0])
    return np.concatenate([[beta1], x[1:]])


def neg_ll_x(x, data, draws, R):
    return neg_ll(unpack(x), data, draws, R)


def grad_ll_x(x, data, draws, R):
    th = unpack(x)
    g = grad_ll(th, data, draws, R)
    g[0] *= th[0]
    return g


if __name__ == '__main__':
    rng = np.random.default_rng(7)
    sizes = rng.integers(4, 11, size=200)
    recs = simulate(TRUE, sizes, rng)
    data = build_from_recs(recs)
    print('simulated contests:', sum(d['A2'].shape[0] for d in data.values()))

    rows = []
    for R, seed in [(50, 123), (200, 123), (200, 456)]:
        draws = make_draws(data, R, seed=seed)
        x0 = TRUE.copy(); x0[0] = np.log(TRUE[0])
        t0 = time.time()
        res = minimize(neg_ll_x, x0, args=(data, draws, R), jac=grad_ll_x,
                       method='L-BFGS-B', options={'maxiter': 150, 'maxfun': 4000})
        th = unpack(res.x)
        bias = th - TRUE
        print('\nR=%d seed=%d | %.1fs | converged=%s | negLL=%.2f | grad=%.2e' %
              (R, seed, time.time() - t0, res.success, res.fun,
               np.max(np.abs(grad_ll_x(res.x, data, draws, R)))))
        print('  negLL at TRUE = %.2f' % neg_ll(TRUE, data, draws, R))
        print('  param   true    est    bias')
        for nm, tv, ev, bv in zip(NAMES, TRUE, th, bias):
            print('  %-7s %6.3f %6.3f %6.3f' % (nm, tv, ev, bv))
        rows.append(dict(R=R, seed=seed, beta1=th[0], theta2=th[4], theta3=th[11],
                         bR=th[5], w1=th[15], w2=th[16],
                         maxbias=np.max(np.abs(bias)), negLL=res.fun,
                         sec=time.time() - t0))
    print('\n=== summary ===')
    print(pd.DataFrame(rows).round(3).to_string(index=False))
