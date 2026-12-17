# -*- coding: utf-8 -*-
import nbformat as nbf

cells = []

cells.append(nbf.v4.new_markdown_cell("""# 实验 3（独立）：压平与固定因子的尝试

**目的**：完整 M4 估不出来，试三种受限设定，看哪一种能把参数估稳。这是"实验室"，主线仍以 `研究总纲.md` 为准。

| 方案 | 做法 | 参数 |
|---|---|---|
| **F1** | 固定 β1 = 1（总纲方案 A 的简化版） | 16 |
| **F2** | 固定 ω1 = 1（切断 β 与 ω1 的乘积） | 16 |
| **B** | 砍掉 s2 层（M4-A） | 14 |

**协议**：
1. 先用已知参数模拟 200 场，R=200 做恢复；不通过不碰真实数据。
2. 恢复看：收敛、梯度、偏差、乘积与单参数。
3. 真实数据 400 场、R=200 是可选步骤（`RUN_REAL=False` 默认不跑）。
4. 所有 MSL 都加 Gumbel 噪声；R=50 只用于快速方向。

> **为什么 F1 只是对照**：完整 M4 的主脊线是 β 与 ω1 的乘积（bR=43、ω1=0.05）。固定 β1 只断开 β1 与 ω2/θ2，**不断开 β 与 ω1**，所以预计 F1 仍会发散。F2 固定 ω1，才直接针对主脊线。"""))

cells.append(nbf.v4.new_code_cell("""import time
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.optimize import minimize

pd.set_option('display.width', 160)

df = pd.read_excel('田果.xlsx')
df['A2'] = np.select([df['do-both2'] == 1, df['redesign2'] == 1, df['revise2'] == 1], [3, 1, 2], 0)
df['A3'] = np.select([df['do-both3'] == 1, df['redesign3'] == 1, df['revise3'] == 1], [3, 1, 2], 0)
for c, col in [('r2', 'redesign2'), ('v2', 'revise2'), ('b2', 'do-both2'),
               ('r3', 'redesign3'), ('v3', 'revise3'), ('b3', 'do-both3')]:
    df[c] = (df[col] == 1).astype(int)
df['size'] = df.groupby('contest_id')['contest_id'].transform('size')

KEYS = ['A2', 'A3', 'r2', 'v2', 'b2', 'r3', 'v3', 'b3', 'winner']

def build_from_df(frame):
    by_size = {}
    for _, g in frame.groupby('contest_id'):
        by_size.setdefault(len(g), []).append(g)
    return {n: {k: np.stack([g[k].values for g in gs]) for k in KEYS}
            for n, gs in by_size.items()}

def build_from_recs(recs):
    by_size = {}
    for r in recs:
        by_size.setdefault(r['n'], []).append(r)
    return {n: {k: np.stack([r[k] for r in rs]) for k in KEYS}
            for n, rs in by_size.items()}

print('rows', len(df), '| contests', df.contest_id.nunique())"""))

cells.append(nbf.v4.new_markdown_cell("""## 三种设定的方程

**F1：固定 β1 = 1**（σ=1）

```
s2 = q + ε2
A2 ~ MNL(α2 + θ2·s2)
q1 = q + β_R R2 + β_V V2 + β_B B2
A3 ~ MNL(α3 + θ3·q1)
q2 = q1 + β_R3 R3 + β_V3 V3 + β_B3 B3
s3 = ω1·q2 + ω2·s2
P(win) = softmax(s3)
```

**F2：固定 ω1 = 1**（σ=1，β1 自由）

```
s2 = β1·q + ε2
...（选择与更新同上）
s3 = q2 + ω2·s2
```

**B：砍掉 s2 层（M4-A）**

```
q ~ N(0,1)
A2 ~ MNL(α2 + θ2·q)
q1 = q + β_R R2 + β_V V2 + β_B B2
A3 ~ MNL(α3 + θ3·q1)
q2 = q1 + β_R3 R3 + β_V3 V3 + β_B3 B3
s3 = q2
P(win) = softmax(s3)
```"""))

cells.append(nbf.v4.new_code_cell("""def make_draws(data, R, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for n, d in data.items():
        C = d['A2'].shape[0]
        h = R // 2
        u = np.concatenate([rng.standard_normal((h, C, n)),
                            -rng.standard_normal((h, C, n))], axis=0)
        e = np.concatenate([rng.standard_normal((h, C, n)),
                            -rng.standard_normal((h, C, n))], axis=0)
        out[n] = {'u': u, 'e2': e}
    return out

def _lp(U, A):
    return np.take_along_axis(U, A[None, :, :, None], axis=-1).squeeze(-1) \\
           - logsumexp(U, axis=-1)

def neg_ll_f1(theta, data, draws, R):
    (a21, a22, a23, t2, bR, bV, bB, a31, a32, a33, t3, bR3, bV3, bB3, w1, w2) = theta
    total = 0.0
    for n, d in data.items():
        C = d['A2'].shape[0]
        u = draws[n]['u'][:, :C, :]; e2 = draws[n]['e2'][:, :C, :]
        q = u
        s2 = q + e2                                   # beta1 = 1
        U2 = np.stack([np.zeros_like(s2), a21 + t2 * s2,
                       a22 + t2 * s2, a23 + t2 * s2], axis=-1)
        lp2 = _lp(U2, d['A2'])
        q1 = q + bR * d['r2'][None] + bV * d['v2'][None] + bB * d['b2'][None]
        U3 = np.stack([np.zeros_like(q1), a31 + t3 * q1,
                       a32 + t3 * q1, a33 + t3 * q1], axis=-1)
        lp3 = _lp(U3, d['A3'])
        q2 = q1 + bR3 * d['r3'][None] + bV3 * d['v3'][None] + bB3 * d['b3'][None]
        s3 = w1 * q2 + w2 * s2
        lp_w = (s3 * d['winner'][None]).sum(-1) - logsumexp(s3, axis=-1)
        Lr = (lp2 + lp3).sum(-1) + lp_w
        total += (logsumexp(Lr, axis=0) - np.log(R)).sum()
    return -total

def neg_ll_f2(theta, data, draws, R):
    (x0, a21, a22, a23, t2, bR, bV, bB, a31, a32, a33, t3, bR3, bV3, bB3, w2) = theta
    b1 = np.exp(x0)
    total = 0.0
    for n, d in data.items():
        C = d['A2'].shape[0]
        u = draws[n]['u'][:, :C, :]; e2 = draws[n]['e2'][:, :C, :]
        q = u
        s2 = b1 * q + e2
        U2 = np.stack([np.zeros_like(s2), a21 + t2 * s2,
                       a22 + t2 * s2, a23 + t2 * s2], axis=-1)
        lp2 = _lp(U2, d['A2'])
        q1 = q + bR * d['r2'][None] + bV * d['v2'][None] + bB * d['b2'][None]
        U3 = np.stack([np.zeros_like(q1), a31 + t3 * q1,
                       a32 + t3 * q1, a33 + t3 * q1], axis=-1)
        lp3 = _lp(U3, d['A3'])
        q2 = q1 + bR3 * d['r3'][None] + bV3 * d['v3'][None] + bB3 * d['b3'][None]
        s3 = q2 + w2 * s2                             # w1 = 1
        lp_w = (s3 * d['winner'][None]).sum(-1) - logsumexp(s3, axis=-1)
        Lr = (lp2 + lp3).sum(-1) + lp_w
        total += (logsumexp(Lr, axis=0) - np.log(R)).sum()
    return -total

def neg_ll_b(theta, data, draws, R):
    (a21, a22, a23, t2, bR, bV, bB, a31, a32, a33, t3, bR3, bV3, bB3) = theta
    total = 0.0
    for n, d in data.items():
        C = d['A2'].shape[0]
        q = draws[n]['u'][:, :C, :]
        U2 = np.stack([np.zeros_like(q), a21 + t2 * q,
                       a22 + t2 * q, a23 + t2 * q], axis=-1)
        lp2 = _lp(U2, d['A2'])
        q1 = q + bR * d['r2'][None] + bV * d['v2'][None] + bB * d['b2'][None]
        U3 = np.stack([np.zeros_like(q1), a31 + t3 * q1,
                       a32 + t3 * q1, a33 + t3 * q1], axis=-1)
        lp3 = _lp(U3, d['A3'])
        q2 = q1 + bR3 * d['r3'][None] + bV3 * d['v3'][None] + bB3 * d['b3'][None]
        s3 = q2                                       # w1 = 1，无 s2
        lp_w = (s3 * d['winner'][None]).sum(-1) - logsumexp(s3, axis=-1)
        Lr = (lp2 + lp3).sum(-1) + lp_w
        total += (logsumexp(Lr, axis=0) - np.log(R)).sum()
    return -total"""))

cells.append(nbf.v4.new_code_cell("""def grad_ll_f1(theta, data, draws, R):
    (a21, a22, a23, t2, bR, bV, bB, a31, a32, a33, t3, bR3, bV3, bB3, w1, w2) = theta
    total = np.zeros(len(theta))
    for n, d in data.items():
        C = d['A2'].shape[0]
        u = draws[n]['u'][:, :C, :]; e2 = draws[n]['e2'][:, :C, :]
        q = u; s2 = q + e2
        U2 = np.stack([np.zeros_like(s2), a21 + t2 * s2,
                       a22 + t2 * s2, a23 + t2 * s2], axis=-1)
        P2 = np.exp(U2 - U2.max(-1, keepdims=True)); P2 /= P2.sum(-1, keepdims=True)
        d2 = np.eye(4)[d['A2']][None] - P2
        S2 = d2[..., 1:].sum(-1)
        q1 = q + bR * d['r2'][None] + bV * d['v2'][None] + bB * d['b2'][None]
        U3 = np.stack([np.zeros_like(q1), a31 + t3 * q1,
                       a32 + t3 * q1, a33 + t3 * q1], axis=-1)
        P3 = np.exp(U3 - U3.max(-1, keepdims=True)); P3 /= P3.sum(-1, keepdims=True)
        d3 = np.eye(4)[d['A3']][None] - P3
        S3 = d3[..., 1:].sum(-1)
        q2 = q1 + bR3 * d['r3'][None] + bV3 * d['v3'][None] + bB3 * d['b3'][None]
        s3 = w1 * q2 + w2 * s2
        Pw = np.exp(s3 - s3.max(-1, keepdims=True)); Pw /= Pw.sum(-1, keepdims=True)
        dw = d['winner'][None] - Pw
        Lr = (_lp(U2, d['A2']) + _lp(U3, d['A3'])).sum(-1) \\
             + (s3 * d['winner'][None]).sum(-1) - logsumexp(s3, axis=-1)
        Wt = np.exp(Lr - logsumexp(Lr, axis=0)[None, :])
        common = t3 * S3 + w1 * dw
        gs = [d2[..., 1].sum(-1), d2[..., 2].sum(-1), d2[..., 3].sum(-1),
              (s2 * S2).sum(-1),
              (common * d['r2'][None]).sum(-1), (common * d['v2'][None]).sum(-1),
              (common * d['b2'][None]).sum(-1),
              d3[..., 1].sum(-1), d3[..., 2].sum(-1), d3[..., 3].sum(-1),
              (q1 * S3).sum(-1),
              (w1 * dw * d['r3'][None]).sum(-1), (w1 * dw * d['v3'][None]).sum(-1),
              (w1 * dw * d['b3'][None]).sum(-1),
              (dw * q2).sum(-1), (dw * s2).sum(-1)]
        for k in range(len(theta)):
            total[k] += (Wt * gs[k]).sum()
    return -total

def grad_ll_f2(theta, data, draws, R):
    (x0, a21, a22, a23, t2, bR, bV, bB, a31, a32, a33, t3, bR3, bV3, bB3, w2) = theta
    b1 = np.exp(x0)
    total = np.zeros(len(theta))
    for n, d in data.items():
        C = d['A2'].shape[0]
        u = draws[n]['u'][:, :C, :]; e2 = draws[n]['e2'][:, :C, :]
        q = u; s2 = b1 * q + e2
        U2 = np.stack([np.zeros_like(s2), a21 + t2 * s2,
                       a22 + t2 * s2, a23 + t2 * s2], axis=-1)
        P2 = np.exp(U2 - U2.max(-1, keepdims=True)); P2 /= P2.sum(-1, keepdims=True)
        d2 = np.eye(4)[d['A2']][None] - P2
        S2 = d2[..., 1:].sum(-1)
        q1 = q + bR * d['r2'][None] + bV * d['v2'][None] + bB * d['b2'][None]
        U3 = np.stack([np.zeros_like(q1), a31 + t3 * q1,
                       a32 + t3 * q1, a33 + t3 * q1], axis=-1)
        P3 = np.exp(U3 - U3.max(-1, keepdims=True)); P3 /= P3.sum(-1, keepdims=True)
        d3 = np.eye(4)[d['A3']][None] - P3
        S3 = d3[..., 1:].sum(-1)
        q2 = q1 + bR3 * d['r3'][None] + bV3 * d['v3'][None] + bB3 * d['b3'][None]
        s3 = q2 + w2 * s2
        Pw = np.exp(s3 - s3.max(-1, keepdims=True)); Pw /= Pw.sum(-1, keepdims=True)
        dw = d['winner'][None] - Pw
        Lr = (_lp(U2, d['A2']) + _lp(U3, d['A3'])).sum(-1) \\
             + (s3 * d['winner'][None]).sum(-1) - logsumexp(s3, axis=-1)
        Wt = np.exp(Lr - logsumexp(Lr, axis=0)[None, :])
        common = t3 * S3 + dw
        gs = [b1 * (q * (t2 * S2 + w2 * dw)).sum(-1),
              d2[..., 1].sum(-1), d2[..., 2].sum(-1), d2[..., 3].sum(-1),
              (s2 * S2).sum(-1),
              (common * d['r2'][None]).sum(-1), (common * d['v2'][None]).sum(-1),
              (common * d['b2'][None]).sum(-1),
              d3[..., 1].sum(-1), d3[..., 2].sum(-1), d3[..., 3].sum(-1),
              (q1 * S3).sum(-1),
              (dw * d['r3'][None]).sum(-1), (dw * d['v3'][None]).sum(-1),
              (dw * d['b3'][None]).sum(-1),
              (dw * s2).sum(-1)]
        for k in range(len(theta)):
            total[k] += (Wt * gs[k]).sum()
    return -total

def grad_ll_b(theta, data, draws, R):
    (a21, a22, a23, t2, bR, bV, bB, a31, a32, a33, t3, bR3, bV3, bB3) = theta
    total = np.zeros(len(theta))
    for n, d in data.items():
        C = d['A2'].shape[0]
        q = draws[n]['u'][:, :C, :]
        U2 = np.stack([np.zeros_like(q), a21 + t2 * q,
                       a22 + t2 * q, a23 + t2 * q], axis=-1)
        P2 = np.exp(U2 - U2.max(-1, keepdims=True)); P2 /= P2.sum(-1, keepdims=True)
        d2 = np.eye(4)[d['A2']][None] - P2
        S2 = d2[..., 1:].sum(-1)
        q1 = q + bR * d['r2'][None] + bV * d['v2'][None] + bB * d['b2'][None]
        U3 = np.stack([np.zeros_like(q1), a31 + t3 * q1,
                       a32 + t3 * q1, a33 + t3 * q1], axis=-1)
        P3 = np.exp(U3 - U3.max(-1, keepdims=True)); P3 /= P3.sum(-1, keepdims=True)
        d3 = np.eye(4)[d['A3']][None] - P3
        S3 = d3[..., 1:].sum(-1)
        q2 = q1 + bR3 * d['r3'][None] + bV3 * d['v3'][None] + bB3 * d['b3'][None]
        s3 = q2
        Pw = np.exp(s3 - s3.max(-1, keepdims=True)); Pw /= Pw.sum(-1, keepdims=True)
        dw = d['winner'][None] - Pw
        Lr = (_lp(U2, d['A2']) + _lp(U3, d['A3'])).sum(-1) \\
             + (s3 * d['winner'][None]).sum(-1) - logsumexp(s3, axis=-1)
        Wt = np.exp(Lr - logsumexp(Lr, axis=0)[None, :])
        common = t3 * S3 + dw
        gs = [d2[..., 1].sum(-1), d2[..., 2].sum(-1), d2[..., 3].sum(-1),
              (q * S2).sum(-1),
              (common * d['r2'][None]).sum(-1), (common * d['v2'][None]).sum(-1),
              (common * d['b2'][None]).sum(-1),
              d3[..., 1].sum(-1), d3[..., 2].sum(-1), d3[..., 3].sum(-1),
              (q1 * S3).sum(-1),
              (dw * d['r3'][None]).sum(-1), (dw * d['v3'][None]).sum(-1),
              (dw * d['b3'][None]).sum(-1)]
        for k in range(len(theta)):
            total[k] += (Wt * gs[k]).sum()
    return -total"""))

cells.append(nbf.v4.new_code_cell("""# 梯度校验：解析 vs 数值（小样本、R=20）
chk_ids = df['contest_id'].unique()[:30]
data_chk = build_from_df(df[df['contest_id'].isin(chk_ids)])

def check_grad(nll, grad, theta, data, R=20, seed=999, h=1e-5):
    draws = make_draws(data, R, seed)
    ga = grad(theta, data, draws, R)
    gn = np.zeros_like(theta)
    for i in range(len(theta)):
        tp = theta.copy(); tp[i] += h
        tm = theta.copy(); tm[i] -= h
        gn[i] = (nll(tp, data, draws, R) - nll(tm, data, draws, R)) / (2 * h)
    print('max |analytic - numeric| = %.2e' % np.max(np.abs(ga - gn)))

T2, T3 = 0.8, 0.8
A2A, A3A = (-1.0, -1.0, -1.0), (-1.0, -1.0, -1.0)
BM, BL = (0.5, 0.3, 0.6), (0.4, 0.2, 0.5)
W1, W2, B1 = 1.0, 0.5, 1.0

TRUE_F1 = np.array([*A2A, T2, *BM, *A3A, T3, *BL, W1, W2])
TRUE_F2 = np.array([np.log(B1), *A2A, T2, *BM, *A3A, T3, *BL, W2])
TRUE_B = np.array([*A2A, T2, *BM, *A3A, T3, *BL])

check_grad(neg_ll_f1, grad_ll_f1, TRUE_F1, data_chk)
check_grad(neg_ll_f2, grad_ll_f2, TRUE_F2, data_chk)
check_grad(neg_ll_b, grad_ll_b, TRUE_B, data_chk)"""))

cells.append(nbf.v4.new_code_cell("""def _softmax_rows(U):
    P = np.exp(U - U.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)

def simulate_f1(theta, sizes, rng):
    (a21, a22, a23, t2, bR, bV, bB, a31, a32, a33, t3, bR3, bV3, bB3, w1, w2) = theta
    recs = []
    for n in sizes:
        q = rng.standard_normal(n)
        s2 = q + rng.standard_normal(n)
        U2 = np.column_stack([np.zeros(n), a21 + t2 * s2, a22 + t2 * s2, a23 + t2 * s2])
        P2 = _softmax_rows(U2)
        A2 = np.array([rng.choice(4, p=P2[i]) for i in range(n)])
        r2 = (A2 == 1).astype(int); v2 = (A2 == 2).astype(int); b2 = (A2 == 3).astype(int)
        q1 = q + bR * r2 + bV * v2 + bB * b2
        U3 = np.column_stack([np.zeros(n), a31 + t3 * q1, a32 + t3 * q1, a33 + t3 * q1])
        P3 = _softmax_rows(U3)
        A3 = np.array([rng.choice(4, p=P3[i]) for i in range(n)])
        r3 = (A3 == 1).astype(int); v3 = (A3 == 2).astype(int); b3 = (A3 == 3).astype(int)
        q2 = q1 + bR3 * r3 + bV3 * v3 + bB3 * b3
        s3 = w1 * q2 + w2 * s2 + rng.gumbel(size=n)
        W = np.zeros(n, dtype=int); W[np.argmax(s3)] = 1
        recs.append(dict(n=n, A2=A2, A3=A3, r2=r2, v2=v2, b2=b2,
                         r3=r3, v3=v3, b3=b3, winner=W))
    return recs

def simulate_f2(theta, sizes, rng):
    (x0, a21, a22, a23, t2, bR, bV, bB, a31, a32, a33, t3, bR3, bV3, bB3, w2) = theta
    b1 = np.exp(x0)
    recs = []
    for n in sizes:
        q = rng.standard_normal(n)
        s2 = b1 * q + rng.standard_normal(n)
        U2 = np.column_stack([np.zeros(n), a21 + t2 * s2, a22 + t2 * s2, a23 + t2 * s2])
        P2 = _softmax_rows(U2)
        A2 = np.array([rng.choice(4, p=P2[i]) for i in range(n)])
        r2 = (A2 == 1).astype(int); v2 = (A2 == 2).astype(int); b2 = (A2 == 3).astype(int)
        q1 = q + bR * r2 + bV * v2 + bB * b2
        U3 = np.column_stack([np.zeros(n), a31 + t3 * q1, a32 + t3 * q1, a33 + t3 * q1])
        P3 = _softmax_rows(U3)
        A3 = np.array([rng.choice(4, p=P3[i]) for i in range(n)])
        r3 = (A3 == 1).astype(int); v3 = (A3 == 2).astype(int); b3 = (A3 == 3).astype(int)
        q2 = q1 + bR3 * r3 + bV3 * v3 + bB3 * b3
        s3 = q2 + w2 * s2 + rng.gumbel(size=n)
        W = np.zeros(n, dtype=int); W[np.argmax(s3)] = 1
        recs.append(dict(n=n, A2=A2, A3=A3, r2=r2, v2=v2, b2=b2,
                         r3=r3, v3=v3, b3=b3, winner=W))
    return recs

def simulate_b(theta, sizes, rng):
    (a21, a22, a23, t2, bR, bV, bB, a31, a32, a33, t3, bR3, bV3, bB3) = theta
    recs = []
    for n in sizes:
        q = rng.standard_normal(n)
        U2 = np.column_stack([np.zeros(n), a21 + t2 * q, a22 + t2 * q, a23 + t2 * q])
        P2 = _softmax_rows(U2)
        A2 = np.array([rng.choice(4, p=P2[i]) for i in range(n)])
        r2 = (A2 == 1).astype(int); v2 = (A2 == 2).astype(int); b2 = (A2 == 3).astype(int)
        q1 = q + bR * r2 + bV * v2 + bB * b2
        U3 = np.column_stack([np.zeros(n), a31 + t3 * q1, a32 + t3 * q1, a33 + t3 * q1])
        P3 = _softmax_rows(U3)
        A3 = np.array([rng.choice(4, p=P3[i]) for i in range(n)])
        r3 = (A3 == 1).astype(int); v3 = (A3 == 2).astype(int); b3 = (A3 == 3).astype(int)
        q2 = q1 + bR3 * r3 + bV3 * v3 + bB3 * b3
        s3 = q2 + rng.gumbel(size=n)
        W = np.zeros(n, dtype=int); W[np.argmax(s3)] = 1
        recs.append(dict(n=n, A2=A2, A3=A3, r2=r2, v2=v2, b2=b2,
                         r3=r3, v3=v3, b3=b3, winner=W))
    return recs"""))

cells.append(nbf.v4.new_code_cell("""NAMES = {
    'F1': ['a21','a22','a23','theta2','bR','bV','bB','a31','a32','a33',
           'theta3','bR3','bV3','bB3','w1','w2'],
    'F2': ['logbeta1','a21','a22','a23','theta2','bR','bV','bB','a31','a32','a33',
           'theta3','bR3','bV3','bB3','w2'],
    'B':  ['a21','a22','a23','theta2','bR','bV','bB','a31','a32','a33',
           'theta3','bR3','bV3','bB3'],
}

def run_recovery(name, nll, grad, theta_true, sim, R=200, n_contests=200,
                 seed_sim=7, seed_draw=123, maxiter=200):
    rng = np.random.default_rng(seed_sim)
    sizes = rng.integers(4, 11, size=n_contests)
    recs = sim(theta_true, sizes, rng)
    data = build_from_recs(recs)
    draws = make_draws(data, R, seed_draw)
    t0 = time.time()
    res = minimize(nll, theta_true.copy(), args=(data, draws, R), jac=grad,
                   method='L-BFGS-B', options={'maxiter': maxiter, 'maxfun': 8000})
    sec = time.time() - t0
    est = res.x; bias = est - theta_true
    gmax = np.max(np.abs(res.jac)) if getattr(res, 'jac', None) is not None else np.nan
    true_nll = nll(theta_true, data, draws, R)

    print('=' * 62)
    print(name, '| R=%d | %d contests | %.1fs' % (R, n_contests, sec))
    print('converged=%s | negLL=%.2f | true negLL=%.2f | grad=%.2e' %
          (res.success, res.fun, true_nll, gmax))
    print('  %-9s %7s %7s %7s' % ('param', 'true', 'est', 'bias'))
    for nm, tv, ev, bv in zip(NAMES[name], theta_true, est, bias):
        print('  %-9s %7.3f %7.3f %7.3f' % (nm, tv, ev, bv))
    if name == 'F2':
        print('  beta1 = %.3f (true 1.000)' % np.exp(est[0]))
    if name == 'F1':
        print('  w1 = %.3f | w1*bR = %.3f | w1*bR3 = %.3f' %
              (est[14], est[14] * est[4], est[14] * est[11]))
    if not res.success:
        print('  WARNING: not converged')
    if gmax > 1e-2:
        print('  WARNING: gradient not near zero')
    if res.fun < true_nll:
        print('  WARNING: estimate fits better than truth (simulation noise / identification)')
    return res, data

RUN_RECOVERY = True
if RUN_RECOVERY:
    res_f1, data_f1 = run_recovery('F1', neg_ll_f1, grad_ll_f1, TRUE_F1, simulate_f1)
    res_f2, data_f2 = run_recovery('F2', neg_ll_f2, grad_ll_f2, TRUE_F2, simulate_f2)
    res_b, data_b = run_recovery('B', neg_ll_b, grad_ll_b, TRUE_B, simulate_b)"""))

cells.append(nbf.v4.new_markdown_cell("""## 真实数据（可选，较慢）

默认 `RUN_REAL=False`。确认恢复通过后，再改成 `True` 跑 400 场、R=200。
**判断标准**：收敛、梯度小、参数与乘积合理、跨种子稳定；任何一条不过，只当诊断。"""))

cells.append(nbf.v4.new_code_cell("""RUN_REAL = False

if RUN_REAL:
    rng = np.random.default_rng(2024)
    ids = rng.choice(df['contest_id'].unique(), size=400, replace=False)
    data_real = build_from_df(df[df['contest_id'].isin(ids)])
    draws_real = make_draws(data_real, 200, seed=456)
    for name, nll, grad, theta0 in [
        ('F1', neg_ll_f1, grad_ll_f1, TRUE_F1),
        ('F2', neg_ll_f2, grad_ll_f2, TRUE_F2),
        ('B', neg_ll_b, grad_ll_b, TRUE_B)]:
        t0 = time.time()
        res = minimize(nll, theta0.copy(), args=(data_real, draws_real, 200), jac=grad,
                       method='L-BFGS-B', options={'maxiter': 200, 'maxfun': 8000})
        gmax = np.max(np.abs(res.jac)) if getattr(res, 'jac', None) is not None else np.nan
        print('=' * 62)
        print(name, '| real 400 contests | %.1fs | converged=%s | grad=%.2e' %
              (time.time() - t0, res.success, gmax))
        print(pd.DataFrame({'param': NAMES[name], 'est': res.x}).round(3).to_string(index=False))
        if name == 'F1':
            print('w1=%.3f | w1*bR=%.3f' % (res.x[14], res.x[14] * res.x[4]))
        if name == 'F2':
            print('beta1=%.3f | w1=1 (fixed)' % np.exp(res.x[0]))"""))

cells.append(nbf.v4.new_markdown_cell("""## 结果对比表（跑完后填）

| 方案 | 固定/砍掉 | 参数 | 收敛 | 梯度 | β1 偏差 | bR 偏差 | 乘积是否稳定 | 结论 |
|---|---|---|---|---|---|---|---|---|
| F1 | β1=1 | 16 |  |  | 固定 |  | w1·β | 预期仍发散（未断开 β vs ω1） |
| F2 | ω1=1 | 16 |  |  |  |  | β 直接可估 | 待填 |
| B  | 砍 s2 | 14 |  |  | 无 |  | 无乘积 | 待填 |

判断顺序：**先看收敛和梯度，再看偏差，最后看乘积**。不收敛的格子，参数一律不解释。"""))

nb = nbf.v4.new_notebook()
nb['cells'] = cells
for i, c in enumerate(nb['cells']):
    c['id'] = 'try-%02d' % i
nbf.write(nb, '实验3_压平尝试.ipynb')
print('written 实验3_压平尝试.ipynb')
