# -*- coding: utf-8 -*-
"""
方案1 B 基准诊断脚本（唯一诊断对象：果果的 14 参数 MSL 结构模型 B）。
完全复用果果 notebook《实验代码汇总_恢复2.ipynb》中的函数与数据划分，不改变模型数学结构与估计框架。

诊断阶段（可用 --phase 选择，结果写入本目录）：
  phase1   一致性复现：M1 / B 训练集点估计 / profile / 800 场恢复 / 全样本，与记录及已有 CSV 比对
  phase2   优化与数值诊断：分散多起点、R 敏感性、抽样种子敏感性、theta2 近 0 曲率
  phase3   识别诊断：Hessian 特征谱/条件数/相关系数、更细剖面、大样本多种子恢复
  phase4   模型-数据吻合：后验预测检查（A2/A3 频率、转移矩阵、路径夺冠率）、A3 拟合、softmax 假设
  phase5   汇总（由脚本打印中间结论，正式报告在 诊断报告.md 中人工撰写）

用法： python -X utf8 diagnose_b.py --phase phase1
"""
import os
import sys
import time
import json
import warnings
import argparse

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.optimize import minimize

warnings.filterwarnings('ignore')
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 40)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = HERE


# ----------------------------------------------------------------------------
# 数据加载与划分（照抄果果 notebook cell 2 / cell 3）
# ----------------------------------------------------------------------------
def load_data():
    DATA_PATH = None
    for cand in [os.path.join(HERE, '..', '..', '田果.xlsx'),
                 os.path.join(HERE, '..', '田果.xlsx'),
                 '田果.xlsx']:
        if os.path.exists(cand):
            DATA_PATH = cand
            break
    if DATA_PATH is None:
        raise FileNotFoundError('找不到 田果.xlsx。')
    df = pd.read_excel(DATA_PATH)
    df['A2'] = np.select(
        [df['do-both2'] == 1, df['redesign2'] == 1, df['revise2'] == 1],
        [3, 1, 2], default=0)
    df['A3'] = np.select(
        [df['do-both3'] == 1, df['redesign3'] == 1, df['revise3'] == 1],
        [3, 1, 2], default=0)
    df['any2'] = df[['redesign2', 'revise2', 'do-both2']].max(axis=1)
    df['any3'] = df[['redesign3', 'revise3', 'do-both3']].max(axis=1)
    for c, col in [('r2', 'redesign2'), ('v2', 'revise2'), ('b2', 'do-both2'),
                   ('r3', 'redesign3'), ('v3', 'revise3'), ('b3', 'do-both3')]:
        df[c] = (df[col] == 1).astype(int)
    df['size'] = df['contest_obs_total'].astype(float)
    return df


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


def make_split(df, seed=2024):
    all_ids = df['contest_id'].unique().copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(all_ids)
    n_all = len(all_ids)
    n_train = int(round(0.6 * n_all))
    n_val = int(round(0.2 * n_all))
    train_ids = all_ids[:n_train]
    val_ids = all_ids[n_train:n_train + n_val]
    test_ids = all_ids[n_train + n_val:]
    return train_ids, val_ids, test_ids


# ----------------------------------------------------------------------------
# 果果 notebook 中的纯函数（原样照抄，不改一字）
# ----------------------------------------------------------------------------
NAMES_B = ['a21', 'a22', 'a23', 'theta2', 'bR', 'bV', 'bB',
           'a31', 'a32', 'a33', 'theta3', 'bR3', 'bV3', 'bB3']


def _lp(U, A):
    return np.take_along_axis(U, A[None, :, :, None], axis=-1).squeeze(-1) \
           - logsumexp(U, axis=-1)


def neg_ll_b(theta, data, draws, R):
    (a21, a22, a23, t2, bR, bV, bB,
     a31, a32, a33, t3, bR3, bV3, bB3) = theta
    total = 0.0
    for n, d in data.items():
        C = d['A2'].shape[0]
        q = draws[n]['q'][:, :C, :]
        U2 = np.stack([np.zeros_like(q), a21 + t2 * q,
                       a22 + t2 * q, a23 + t2 * q], axis=-1)
        lp2 = _lp(U2, d['A2'])
        q1 = q + bR * d['r2'][None] + bV * d['v2'][None] + bB * d['b2'][None]
        U3 = np.stack([np.zeros_like(q1), a31 + t3 * q1,
                       a32 + t3 * q1, a33 + t3 * q1], axis=-1)
        lp3 = _lp(U3, d['A3'])
        q2 = q1 + bR3 * d['r3'][None] + bV3 * d['v3'][None] + bB3 * d['b3'][None]
        s3 = q2
        lp_w = (s3 * d['winner'][None]).sum(-1) - logsumexp(s3, axis=-1)
        Lr = (lp2 + lp3).sum(-1) + lp_w
        total += (logsumexp(Lr, axis=0) - np.log(R)).sum()
    return -total


def grad_ll_b(theta, data, draws, R):
    (a21, a22, a23, t2, bR, bV, bB,
     a31, a32, a33, t3, bR3, bV3, bB3) = theta
    total = np.zeros(len(theta))
    for n, d in data.items():
        C = d['A2'].shape[0]
        q = draws[n]['q'][:, :C, :]
        U2 = np.stack([np.zeros_like(q), a21 + t2 * q,
                       a22 + t2 * q, a23 + t2 * q], axis=-1)
        P2 = np.exp(U2 - U2.max(-1, keepdims=True))
        P2 /= P2.sum(-1, keepdims=True)
        d2 = np.eye(4)[d['A2']][None] - P2
        S2 = d2[..., 1:].sum(-1)
        q1 = q + bR * d['r2'][None] + bV * d['v2'][None] + bB * d['b2'][None]
        U3 = np.stack([np.zeros_like(q1), a31 + t3 * q1,
                       a32 + t3 * q1, a33 + t3 * q1], axis=-1)
        P3 = np.exp(U3 - U3.max(-1, keepdims=True))
        P3 /= P3.sum(-1, keepdims=True)
        d3 = np.eye(4)[d['A3']][None] - P3
        S3 = d3[..., 1:].sum(-1)
        q2 = q1 + bR3 * d['r3'][None] + bV3 * d['v3'][None] + bB3 * d['b3'][None]
        s3 = q2
        Pw = np.exp(s3 - s3.max(-1, keepdims=True))
        Pw /= Pw.sum(-1, keepdims=True)
        dw = d['winner'][None] - Pw
        Lr = (_lp(U2, d['A2']) + _lp(U3, d['A3'])).sum(-1) \
             + (s3 * d['winner'][None]).sum(-1) - logsumexp(s3, axis=-1)
        Wt = np.exp(Lr - logsumexp(Lr, axis=0)[None, :])
        common = t3 * S3 + dw
        gs = [d2[..., 1].sum(-1), d2[..., 2].sum(-1), d2[..., 3].sum(-1),
              (q * S2).sum(-1),
              (common * d['r2'][None]).sum(-1),
              (common * d['v2'][None]).sum(-1),
              (common * d['b2'][None]).sum(-1),
              d3[..., 1].sum(-1), d3[..., 2].sum(-1), d3[..., 3].sum(-1),
              (q1 * S3).sum(-1),
              (dw * d['r3'][None]).sum(-1),
              (dw * d['v3'][None]).sum(-1),
              (dw * d['b3'][None]).sum(-1)]
        for k in range(len(theta)):
            total[k] += (Wt * gs[k]).sum()
    return -total


def make_draws_q(data, R, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for n, d in data.items():
        C = d['A2'].shape[0]
        h = R // 2
        q = np.concatenate([rng.standard_normal((h, C, n)),
                            -rng.standard_normal((h, C, n))], axis=0)
        out[n] = {'q': q}
    return out


def _softmax_rows(U):
    P = np.exp(U - U.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def simulate_b(theta, sizes, rng):
    (a21, a22, a23, t2, bR, bV, bB,
     a31, a32, a33, t3, bR3, bV3, bB3) = theta
    recs = []
    for n in sizes:
        q = rng.standard_normal(n)
        U2 = np.column_stack([np.zeros(n), a21 + t2 * q,
                              a22 + t2 * q, a23 + t2 * q])
        P2 = _softmax_rows(U2)
        A2 = np.array([rng.choice(4, p=P2[i]) for i in range(n)])
        r2 = (A2 == 1).astype(int)
        v2 = (A2 == 2).astype(int)
        b2 = (A2 == 3).astype(int)
        q1 = q + bR * r2 + bV * v2 + bB * b2
        U3 = np.column_stack([np.zeros(n), a31 + t3 * q1,
                              a32 + t3 * q1, a33 + t3 * q1])
        P3 = _softmax_rows(U3)
        A3 = np.array([rng.choice(4, p=P3[i]) for i in range(n)])
        r3 = (A3 == 1).astype(int)
        v3 = (A3 == 2).astype(int)
        b3 = (A3 == 3).astype(int)
        q2 = q1 + bR3 * r3 + bV3 * v3 + bB3 * b3
        s3 = q2 + rng.gumbel(size=n)
        W = np.zeros(n, dtype=int)
        W[np.argmax(s3)] = 1
        recs.append(dict(n=n, A2=A2, A3=A3, r2=r2, v2=v2, b2=b2,
                         r3=r3, v3=v3, b3=b3, winner=W))
    return recs


def eval_metrics_B(data_eval, theta_b, R_pred, seed):
    draws = make_draws_q(data_eval, R_pred, seed)
    (a21, a22, a23, t2, bR, bV, bB,
     a31, a32, a33, t3, bR3, bV3, bB3) = theta_b
    a2_ll, a2_acc, a3_ll, a3_acc, w_ll, w_brier, w_top1 = [], [], [], [], [], [], []
    for n, d in data_eval.items():
        C = d['A2'].shape[0]
        q = draws[n]['q'][:, :C, :]
        U2 = np.stack([np.zeros_like(q), a21 + t2 * q,
                       a22 + t2 * q, a23 + t2 * q], axis=-1)
        P2 = np.exp(U2 - U2.max(-1, keepdims=True))
        P2 /= P2.sum(-1, keepdims=True)
        P2m = P2.mean(axis=0)
        A2 = d['A2']
        p2 = np.take_along_axis(P2m, A2[:, :, None], axis=-1).squeeze(-1)
        a2_ll.append((-np.log(p2 + 1e-12)).ravel())
        a2_acc.append((P2m.argmax(axis=-1) == A2).astype(float).ravel())
        q1 = q + bR * d['r2'][None] + bV * d['v2'][None] + bB * d['b2'][None]
        U3 = np.stack([np.zeros_like(q1), a31 + t3 * q1,
                       a32 + t3 * q1, a33 + t3 * q1], axis=-1)
        P3 = np.exp(U3 - U3.max(-1, keepdims=True))
        P3 /= P3.sum(-1, keepdims=True)
        P3m = P3.mean(axis=0)
        A3 = d['A3']
        p3 = np.take_along_axis(P3m, A3[:, :, None], axis=-1).squeeze(-1)
        a3_ll.append((-np.log(p3 + 1e-12)).ravel())
        a3_acc.append((P3m.argmax(axis=-1) == A3).astype(float).ravel())
        q2 = q1 + bR3 * d['r3'][None] + bV3 * d['v3'][None] + bB3 * d['b3'][None]
        Pw = np.exp(q2 - q2.max(-1, keepdims=True))
        Pw /= Pw.sum(-1, keepdims=True)
        Pwm = Pw.mean(axis=0)
        W = d['winner']
        p_win = (Pwm * W).sum(axis=1)
        w_ll.append(-np.log(p_win + 1e-12))
        w_brier.append(((Pwm - W) ** 2).sum(axis=1))
        w_top1.append((Pwm.argmax(axis=1) == W.argmax(axis=1)).astype(float))
    return dict(a2_logloss=float(np.mean(np.concatenate(a2_ll))),
                a2_acc=float(np.mean(np.concatenate(a2_acc))),
                a3_logloss=float(np.mean(np.concatenate(a3_ll))),
                a3_acc=float(np.mean(np.concatenate(a3_acc))),
                win_logloss=float(np.mean(np.concatenate(w_ll))),
                win_brier=float(np.mean(np.concatenate(w_brier))),
                win_top1=float(np.mean(np.concatenate(w_top1))))


A2A = (-1.0, -1.0, -1.0)
T2 = 0.8
BM = (0.5, 0.3, 0.6)
A3A = (-1.0, -1.0, -1.0)
T3 = 0.8
BL = (0.4, 0.2, 0.5)
TRUE_B = np.array([*A2A, T2, *BM, *A3A, T3, *BL])


def neg_ll_b_fix(theta_rest, t2_fixed, data, draws, R):
    return neg_ll_b(np.insert(theta_rest, 3, t2_fixed), data, draws, R)


def grad_b_fix(theta_rest, t2_fixed, data, draws, R):
    g = grad_ll_b(np.insert(theta_rest, 3, t2_fixed), data, draws, R)
    return np.delete(g, 3)


OPT = {'maxiter': 1000, 'maxfun': 100000, 'ftol': 1e-14, 'gtol': 1e-8, 'maxls': 50}


def fit(theta0, data, draws, R):
    t0 = time.time()
    res = minimize(neg_ll_b, theta0, args=(data, draws, R), jac=grad_ll_b,
                   method='L-BFGS-B', options=OPT)
    gmax = np.max(np.abs(res.jac)) if getattr(res, 'jac', None) is not None else np.nan
    return res, gmax, time.time() - t0


# ----------------------------------------------------------------------------
# 观测统计（用于 Phase 4 后验预测对比）
# ----------------------------------------------------------------------------
def observed_stats(df):
    """从真实数据计算 A2/A3 频率、4x4 转移矩阵、16 路径夺冠率。"""
    a2_freq = np.bincount(df['A2'].values, minlength=4) / len(df)
    a3_freq = np.bincount(df['A3'].values, minlength=4) / len(df)
    trans = np.zeros((4, 4))
    for a2 in range(4):
        sub = df[df['A2'] == a2]
        if len(sub):
            for a3 in range(4):
                trans[a2, a3] = (sub['A3'] == a3).mean()
    path_win = {}
    for a2 in range(4):
        for a3 in range(4):
            sub = df[(df['A2'] == a2) & (df['A3'] == a3)]
            if len(sub):
                path_win[(a2, a3)] = (sub['winner'].mean(), len(sub))
    return dict(a2_freq=a2_freq.tolist(), a3_freq=a3_freq.tolist(),
                trans=trans.tolist(), path_win={f'{k[0]}{k[1]}': v for k, v in path_win.items()})


def simulate_stats(theta, sizes, rng, n_repl=50):
    """用参数 theta 模拟 n_repl 份真实数据规模的样本，返回各统计量的均值与 2.5/97.5 分位。"""
    A2f, A3f, TR, PW = [], [], [], {}
    for _ in range(n_repl):
        recs = simulate_b(theta, sizes, rng)
        df = pd.DataFrame(recs).explode(['A2', 'A3', 'winner']) if False else None
        # 手动聚合
        a2 = np.concatenate([r['A2'] for r in recs])
        a3 = np.concatenate([r['A3'] for r in recs])
        w = np.concatenate([r['winner'] for r in recs])
        A2f.append(np.bincount(a2, minlength=4) / len(a2))
        A3f.append(np.bincount(a3, minlength=4) / len(a3))
        tr = np.zeros((4, 4))
        for x in range(4):
            m = (a2 == x)
            if m.sum():
                for y in range(4):
                    tr[x, y] = ((a3 == y) & m).sum() / m.sum()
        TR.append(tr)
        for x in range(4):
            for y in range(4):
                m = (a2 == x) & (a3 == y)
                if m.sum():
                    PW.setdefault((x, y), []).append(w[m].mean())
    def agg(x):
        x = np.array(x)
        if x.ndim == 1:
            return dict(mean=float(x.mean()), lo=float(np.percentile(x, 2.5)),
                        hi=float(np.percentile(x, 97.5)))
        return dict(mean=x.mean(axis=0).tolist(),
                    lo=np.percentile(x, 2.5, axis=0).tolist(),
                    hi=np.percentile(x, 97.5, axis=0).tolist())
    return dict(a2_freq=agg(A2f), a3_freq=agg(A3f), trans=agg(TR),
                path_win={f'{k[0]}{k[1]}': agg(v) for k, v in PW.items()})


# ----------------------------------------------------------------------------
# Phase 1：一致性复现
# ----------------------------------------------------------------------------
def phase1(df, train_df, val_df, test_df, data_train, data_val, data_test):
    from statsmodels.discrete.conditional_models import ConditionalLogit
    out = {}
    # M1
    cols = ['any2', 'any3']
    model = ConditionalLogit(train_df['winner'], train_df[cols],
                             groups=train_df['contest_id']).fit(disp=0)
    out['M1_params'] = {k: float(v) for k, v in model.params.items()}
    out['M1_llf'] = float(model.llf)
    # McFadden R²：零模型对数似然 = -sum_c log(n_c)
    null_ll = -float(np.log(train_df.groupby('contest_id').size().values).sum())
    out['M1_McFadden'] = float(1 - model.llf / null_ll)

    # 800 场恢复（1 种子，从真值出发）——照抄果果 Step 5，得到 res_b800
    rng = np.random.default_rng(7)
    sizes = rng.integers(4, 11, size=800)
    recs = simulate_b(TRUE_B, sizes, rng)
    data_rec = build_from_recs(recs)
    draws_rec = make_draws_q(data_rec, 200, 123)
    resr, gmaxr, secr = fit(TRUE_B.copy(), data_rec, draws_rec, 200)
    out['recovery_800'] = dict(converged=bool(resr.success), negLL=float(resr.fun),
                               grad=float(gmaxr), sec=float(secr),
                               params={n: float(v) for n, v in zip(NAMES_B, resr.x)},
                               truth={n: float(v) for n, v in zip(NAMES_B, TRUE_B)})

    # B 训练集点估计（从恢复结果出发）——照抄果果 cell 15 的 theta0_train = res_b800.x
    draws_train = make_draws_q(data_train, 200, 789)
    res, gmax, sec = fit(resr.x.copy(), data_train, draws_train, 200)
    out['B_train'] = dict(converged=bool(res.success), negLL=float(res.fun),
                          grad=float(gmax), sec=float(sec),
                          params={n: float(v) for n, v in zip(NAMES_B, res.x)})

    # 全样本（从训练集估计出发）——照抄果果 cell 24
    data_full = build_from_df(df)
    draws_full = make_draws_q(data_full, 200, 789)
    resf, gmaxf, secf = fit(res.x.copy(), data_full, draws_full, 200)
    out['B_full'] = dict(converged=bool(resf.success), negLL=float(resf.fun),
                         grad=float(gmaxf), sec=float(secf),
                         params={n: float(v) for n, v in zip(NAMES_B, resf.x)})

    with open(os.path.join(OUT, 'phase1_repro.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return out


def load_train_est():
    """读取 phase1 复现出的 B 训练集点估计（果果口径 θ2≈0.006）。"""
    path = os.path.join(OUT, 'phase1_repro.json')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        rec = d['B_train']['params']
        return np.array([rec[n] for n in NAMES_B])
    raise FileNotFoundError('先运行 --phase phase1 生成 phase1_repro.json')


def load_full_est():
    """读取 phase1 复现出的 B 全样本点估计。"""
    path = os.path.join(OUT, 'phase1_repro.json')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        rec = d['B_full']['params']
        return np.array([rec[n] for n in NAMES_B])
    raise FileNotFoundError('先运行 --phase phase1 生成 phase1_repro.json')


# ----------------------------------------------------------------------------
# Phase 2：优化与数值诊断
# ----------------------------------------------------------------------------
def phase2(df, data_train):
    draws_train = make_draws_q(data_train, 200, 789)
    base = load_train_est()
    out = {}

    # 分散多起点
    rng = np.random.default_rng(20250101)
    starts = {
        'base': base.copy(),
        'true_sim': TRUE_B.copy(),
        'zeros': np.zeros(14),
        'neg_intercepts': np.array([-2]*3 + [0.0] + [0.0]*3 + [-2]*3 + [0.0] + [0.0]*3),
        'pos_intercepts': np.array([0.0]*3 + [0.5] + [0.5]*3 + [0.0]*3 + [0.5] + [0.5]*3),
    }
    for k in range(3):
        starts[f'rand{k}'] = rng.normal(0, 1.5, size=14)
        starts[f'rand{k}'][3] = rng.normal(0, 1.0)   # theta2
        starts[f'rand{k}'][10] = rng.normal(0, 1.0)  # theta3
    ms_rows = []
    for name, x0 in starts.items():
        r, gm, sec = fit(x0, data_train, draws_train, 200)
        ms_rows.append(dict(start=name, conv=bool(r.success), negLL=float(r.fun),
                            grad=float(gm), theta2=float(r.x[3]), bR=float(r.x[4]),
                            bV=float(r.x[5]), bB=float(r.x[6]),
                            theta3=float(r.x[10]), bR3=float(r.x[11]),
                            bV3=float(r.x[12]), bB3=float(r.x[13]), sec=float(sec)))
    ms = pd.DataFrame(ms_rows)
    ms.to_csv(os.path.join(OUT, 'phase2_multistart.csv'), index=False)
    out['multistart'] = ms_rows

    # R 敏感性：R=200/500（量化 MSL 蒙特卡洛噪声对 theta2 的影响）
    r_sens = {}
    for R in [200, 500]:
        dr = make_draws_q(data_train, R, 789)
        r, gm, sec = fit(base.copy(), data_train, dr, R)
        r_sens[str(R)] = dict(negLL=float(r.fun), grad=float(gm), sec=float(sec),
                              theta2=float(r.x[3]), b_mid=[float(r.x[4]), float(r.x[5]), float(r.x[6])])
    out['R_sensitivity'] = r_sens

    # 抽样种子敏感性：换 draw seed（789 之外，额外 2 个）
    seed_sens = {}
    for sd in [789, 111, 2222]:
        dr = make_draws_q(data_train, 200, sd)
        r, gm, sec = fit(base.copy(), data_train, dr, 200)
        seed_sens[str(sd)] = dict(negLL=float(r.fun), grad=float(gm),
                                  theta2=float(r.x[3]), b_mid=[float(r.x[4]), float(r.x[5]), float(r.x[6])])
    out['seed_sensitivity'] = seed_sens

    # theta2 近 0 的梯度与曲率（在无约束解处，沿 theta2 方向的剖面对数似然曲率）
    out['theta2_at_solution'] = dict(theta2=float(base[3]),
                                     grad_theta2=float(grad_ll_b(base, data_train, draws_train, 200)[3]))

    with open(os.path.join(OUT, 'phase2_numeric.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return out


# ----------------------------------------------------------------------------
# Phase 3：识别诊断
# ----------------------------------------------------------------------------
def hessian(theta, data, draws, R, eps=1e-4):
    n = len(theta)
    H = np.zeros((n, n))
    for i in range(n):
        xp = theta.copy(); xp[i] += eps
        xm = theta.copy(); xm[i] -= eps
        H[i] = (grad_ll_b(xp, data, draws, R) - grad_ll_b(xm, data, draws, R)) / (2 * eps)
    H = 0.5 * (H + H.T)
    return H


def hessian_diag(theta, data, draws, R):
    """报告特征谱、条件数、相关系数矩阵、最小特征方向载荷。"""
    H = hessian(theta, data, draws, R, eps=1e-4)
    eig = np.linalg.eigvalsh(H)
    # 相关系数 = cov/sqrt(diag) ，cov = pinv(H)
    cov = np.linalg.pinv(H)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    w, v = np.linalg.eigh(H)
    i_min = int(np.argmin(w))
    v_min = v[:, i_min]
    order = np.argsort(np.abs(v_min))[::-1]
    top_loadings = [(NAMES_B[j], float(v_min[j])) for j in order[:6]]
    return dict(eigvals=w.tolist(), cond=float(w.max() / max(w.min(), 1e-300)),
                corr=corr.tolist(), se=sd.tolist(),
                min_eig_direction=top_loadings)


def phase3(df, data_train):
    out = {}
    data_full = build_from_df(df)
    base_train = load_train_est()
    base_full = load_full_est()

    # 训练集与全样本两处的 Hessian
    for tag, data, th in [('train', data_train, base_train), ('full', data_full, base_full)]:
        draws = make_draws_q(data, 200, 789)
        out[f'hessian_{tag}'] = dict(theta={n: float(v) for n, v in zip(NAMES_B, th)},
                                     **hessian_diag(th, data, draws, 200))

    # 更细剖面（训练集，含负 theta2）
    draws_train = make_draws_q(data_train, 200, 789)
    grid = [-0.4, -0.2, 0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8]
    rows = []
    theta_rest0 = np.delete(base_train, 3).copy()
    for t2 in grid:
        rp = minimize(neg_ll_b_fix, theta_rest0, args=(t2, data_train, draws_train, 200),
                      jac=grad_b_fix, method='L-BFGS-B', options=OPT)
        est = np.insert(rp.x, 3, t2)
        rows.append(dict(theta2=t2, negLL=float(rp.fun), conv=bool(rp.success),
                         bR=float(est[4]), bV=float(est[5]), bB=float(est[6]),
                         bR3=float(est[11]), bV3=float(est[12]), bB3=float(est[13])))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'phase3_profile_train.csv'), index=False)
    out['profile_train_fine'] = rows

    with open(os.path.join(OUT, 'phase3_identification.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2)[:4000])
    return out


def phase3_recovery(n_contests=2000, n_seeds=5, R=200, seed0=30001, label='n2000'):
    """大样本多种子恢复：真值 TRUE_B 生成数据，从真值出发估计，报告 theta2/b_mid 偏差与方差。"""
    rows = []
    for s in range(n_seeds):
        seed = seed0 + s
        rng = np.random.default_rng(seed)
        sizes = rng.integers(4, 11, size=n_contests)
        recs = simulate_b(TRUE_B, sizes, rng)
        data = build_from_recs(recs)
        draws = make_draws_q(data, R, seed + 1000)
        res, gm, sec = fit(TRUE_B.copy(), data, draws, R)
        rows.append(dict(seed=seed, conv=bool(res.success), negLL=float(res.fun),
                         grad=float(gm), sec=float(sec),
                         theta2=float(res.x[3]), bR=float(res.x[4]),
                         bV=float(res.x[5]), bB=float(res.x[6])))
        print(f'  seed={seed} | conv={res.success} | theta2={res.x[3]:.3f} | '
              f'b_mid=({res.x[4]:.3f},{res.x[5]:.3f},{res.x[6]:.3f}) | {sec:.0f}s', flush=True)
    dfr = pd.DataFrame(rows)
    dfr.to_csv(os.path.join(OUT, f'phase3_recovery_{label}.csv'), index=False)
    summ = dict(n_contests=n_contests, n_seeds=n_seeds, R=R,
                theta2_mean=float(dfr['theta2'].mean()),
                theta2_sd=float(dfr['theta2'].std(ddof=1)),
                theta2_bias=float(dfr['theta2'].mean() - 0.8),
                bR_mean=float(dfr['bR'].mean()), bV_mean=float(dfr['bV'].mean()),
                bB_mean=float(dfr['bB'].mean()))
    print(json.dumps(summ, ensure_ascii=False, indent=2))
    return summ


# ----------------------------------------------------------------------------
# Phase 4：模型-数据吻合
# ----------------------------------------------------------------------------
def phase4(df, data_train):
    from statsmodels.discrete.conditional_models import ConditionalLogit
    # 用训练集估计参数（果果口径）
    theta = load_train_est()
    obs = observed_stats(df)
    # 用真实比赛规模结构做后验预测
    sizes = df.groupby('contest_id').size().values
    rng = np.random.default_rng(20251201)
    sim = simulate_stats(theta, sizes, rng, n_repl=50)
    out = dict(observed=obs, simulated=sim,
               B_train_params={n: float(v) for n, v in zip(NAMES_B, theta)})
    # A3 拟合：直接比较训练集内的 A3 预测准确率与边际频率
    # （用 eval_metrics_B 已有；此处补一个“A3 无条件频率 vs 条件预测”的对照）
    a3_marg = np.bincount(df['A3'].values, minlength=4) / len(df)
    out['A3_marginal'] = a3_marg.tolist()
    with open(os.path.join(OUT, 'phase4_posterior.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: out[k] for k in ['B_train_params', 'A3_marginal']}, ensure_ascii=False, indent=2))
    return out


# ----------------------------------------------------------------------------
# 主入口
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', default='phase1',
                    choices=['phase1', 'phase2', 'phase3', 'phase3_recovery', 'phase4'])
    ap.add_argument('--n_contests', type=int, default=2000)
    ap.add_argument('--n_seeds', type=int, default=5)
    ap.add_argument('--R', type=int, default=200)
    args = ap.parse_args()

    df = load_data()
    train_ids, val_ids, test_ids = make_split(df, seed=2024)
    train_df = df[df['contest_id'].isin(train_ids)].copy()
    val_df = df[df['contest_id'].isin(val_ids)].copy()
    test_df = df[df['contest_id'].isin(test_ids)].copy()
    data_train = build_from_df(train_df)
    data_val = build_from_df(val_df)
    data_test = build_from_df(test_df)
    print(f'划分: 训练={len(train_ids)} 验证={len(val_ids)} 测试={len(test_ids)} | '
          f'行数 {len(train_df)}/{len(val_df)}/{len(test_df)}')

    if args.phase == 'phase1':
        phase1(df, train_df, val_df, test_df, data_train, data_val, data_test)
    elif args.phase == 'phase2':
        phase2(df, data_train)
    elif args.phase == 'phase3':
        phase3(df, data_train)
    elif args.phase == 'phase3_recovery':
        phase3_recovery(args.n_contests, args.n_seeds, args.R)
    elif args.phase == 'phase4':
        phase4(df, data_train)


if __name__ == '__main__':
    main()
