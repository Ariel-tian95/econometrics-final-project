# -*- coding: utf-8 -*-
"""
方案1 B 数值积分精度收敛诊断（MSL 蒙特卡洛精度）。
完全复用 diagnose_b.py 的函数与果果 notebook 的模型设定，不改变任何概率设定。

核心方法：共同随机数（CRN）+ 嵌套对偶抽样。
  make_draws_q_nested(data, R_max, seed) 生成 R_max 组对偶抽样；take(master, R) 取前 R 组。
  于是"不同 R"用的是同一串随机数的前 R 个（嵌套），排除了抽样种子差异，只留积分精度差异。

诊断（--phase 选择）：
  A  objective/gradient/Hessian 随 R 收敛（低成本：固定 theta 只做函数求值）
  B  估计收敛：theta_hat(R) 随 R 如何变化；统一在 R_ref 高精度口径下评价各组
  C  固定模拟数据上的参数恢复：只变 R，分离"积分误差"与"样本随机性"
  D  预测稳定性：固定 theta 下 eval_metrics_B 随 R 的变化

记录每次运行的耗时与参数。
"""
import os
import sys
import time
import json
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import diagnose_b as D

OUT = os.path.dirname(os.path.abspath(__file__))
R_MASTER = 3200       # 主抽样规模（用于 CRN 嵌套与高精度参考）
R_REF = 3200          # 统一高精度评价口径
RS_EVAL = [100, 200, 400, 800, 1600, 3200]   # 目标函数收敛扫描
RS_HESS = [200, 800, 1600]                    # Hessian 特征值扫描
RS_FIT = [200, 400, 800, 1600]                # 估计收敛扫描
RS_REC = [200, 400, 800, 1600]                # 恢复扫描


def make_draws_q_nested(data, R_max, seed):
    """生成 R_max 组独立标准正态抽样（CRN 嵌套：不同 R 用同一串随机数的前 R 个）。

    说明：与果果 make_draws_q 的 `-rng.standard_normal(...)`（对独立新抽样取负，分布上等价于独立抽样）
    不同，这里用纯独立抽样，保证"前 R 个嵌套"严格共享同一随机数序列。对偶/准蒙特卡洛作为后续可选改进。
    """
    rng = np.random.default_rng(seed)
    out = {}
    for n, d in data.items():
        C = d['A2'].shape[0]
        out[n] = {'q': rng.standard_normal((R_max, C, n))}
    return out


def take(master, R):
    return {n: {'q': d['q'][:R]} for n, d in master.items()}


def fit(theta0, data, draws, R):
    t0 = time.time()
    res = minimize(D.neg_ll_b, theta0, args=(data, draws, R), jac=D.grad_ll_b,
                   method='L-BFGS-B', options=D.OPT)
    gmax = np.max(np.abs(res.jac)) if getattr(res, 'jac', None) is not None else np.nan
    return res, gmax, time.time() - t0


def hessian_eig(theta, data, draws, R, eps=1e-4):
    n = len(theta)
    H = np.zeros((n, n))
    for i in range(n):
        xp = theta.copy(); xp[i] += eps
        xm = theta.copy(); xm[i] -= eps
        H[i] = (D.grad_ll_b(xp, data, draws, R) - D.grad_ll_b(xm, data, draws, R)) / (2 * eps)
    H = 0.5 * (H + H.T)
    eig = np.linalg.eigvalsh(H)
    return float(eig.min()), float(eig.max())


# ----------------------------------------------------------------------------
def phase_A(df, train_df):
    """objective / gradient / Hessian 随 R 的收敛（固定 theta，只函数求值）。"""
    data_train = D.build_from_df(train_df)
    th_train = D.load_train_est()
    th_full = D.load_full_est()
    master = make_draws_q_nested(data_train, R_MASTER, 789)
    rows = []
    for R in RS_EVAL:
        dr = take(master, R)
        t0 = time.time()
        nll_t = D.neg_ll_b(th_train, data_train, dr, R)
        nll_f = D.neg_ll_b(th_full, data_train, dr, R)
        g_t = np.max(np.abs(D.grad_ll_b(th_train, data_train, dr, R)))
        g_f = np.max(np.abs(D.grad_ll_b(th_full, data_train, dr, R)))
        rows.append(dict(R=R, sec=round(time.time()-t0, 2),
                         nll_theta_train=round(nll_t, 4), nll_theta_full=round(nll_f, 4),
                         gmax_train=float(g_t), gmax_full=float(g_f)))
    dfr = pd.DataFrame(rows)
    dfr.to_csv(os.path.join(OUT, 'npA_objective.csv'), index=False)
    print('=== A. 目标函数/梯度随 R 收敛（训练集，CRN 嵌套） ===')
    print(dfr.to_string(index=False))

    # Hessian 最小特征值随 R（检验"非零特征值"是否来自 MC 噪声；只做训练集估计点）
    hrows = []
    for R in RS_HESS:
        dr = take(master, R)
        t0 = time.time()
        emin, emax = hessian_eig(th_train, data_train, dr, R)
        hrows.append(dict(R=R, eig_min=round(emin, 3), eig_max=round(emax, 1),
                          cond=round(emax/emin, 1), sec=round(time.time()-t0, 2)))
    hdf = pd.DataFrame(hrows)
    hdf.to_csv(os.path.join(OUT, 'npA_hessian.csv'), index=False)
    print('\n=== A. Hessian 最小特征值随 R（theta=训练估计，CRN 嵌套） ===')
    print(hdf.to_string(index=False))


# ----------------------------------------------------------------------------
def phase_B(df, train_df):
    """估计随 R 的收敛 + 统一高精度口径评价。"""
    data_train = D.build_from_df(train_df)
    th_full = D.load_full_est()
    master = make_draws_q_nested(data_train, R_MASTER, 789)
    ref = take(master, R_REF)   # 统一高精度参考
    rows = []
    for R in RS_FIT:
        dr = take(master, R)
        res, gmax, sec = fit(th_full.copy(), data_train, dr, R)
        # 用高精度参考口径评价该估计
        nll_ref = D.neg_ll_b(res.x, data_train, ref, R_REF)
        rows.append(dict(R=R, conv=bool(res.success), grad=float(gmax), sec=round(sec, 1),
                         theta2=round(float(res.x[3]), 4),
                         bR=round(float(res.x[4]), 4), bV=round(float(res.x[5]), 4),
                         bB=round(float(res.x[6]), 4),
                         nll_at_own_R=round(float(res.fun), 4),
                         nll_at_Rref=round(nll_ref, 4)))
        print(f'  R={R} | theta2={res.x[3]:.4f} | b_mid=({res.x[4]:.3f},{res.x[5]:.3f},{res.x[6]:.3f}) '
              f'| nll_ref={nll_ref:.3f} | {sec:.0f}s', flush=True)
    dfr = pd.DataFrame(rows)
    dfr.to_csv(os.path.join(OUT, 'npB_estimate_convergence.csv'), index=False)
    print('\n=== B. 估计随 R 收敛（起点=全样本估计，统一 R=%.0f 口径） ===' % R_REF)
    print(dfr.to_string(index=False))


# ----------------------------------------------------------------------------
def phase_C(n_contests=2000, data_seed=9999):
    """固定模拟数据（同一份），只变 R 做参数恢复：分离积分误差与样本随机性。"""
    rng = np.random.default_rng(data_seed)
    sizes = rng.integers(4, 11, size=n_contests)
    recs = D.simulate_b(D.TRUE_B, sizes, rng)
    data = D.build_from_recs(recs)
    master = make_draws_q_nested(data, R_MASTER, 70001)
    rows = []
    for R in RS_REC:
        dr = take(master, R)
        res, gmax, sec = fit(D.TRUE_B.copy(), data, dr, R)
        rows.append(dict(R=R, conv=bool(res.success), grad=float(gmax), sec=round(sec, 1),
                         theta2=round(float(res.x[3]), 4),
                         bR=round(float(res.x[4]), 4), bV=round(float(res.x[5]), 4),
                         bB=round(float(res.x[6]), 4)))
        print(f'  R={R} | theta2={res.x[3]:.4f} (真值 0.8) | b_mid=({res.x[4]:.3f},{res.x[5]:.3f},{res.x[6]:.3f}) '
              f'| {sec:.0f}s', flush=True)
    dfr = pd.DataFrame(rows)
    dfr.to_csv(os.path.join(OUT, 'npC_recovery_fixed_data.csv'), index=False)
    print('\n=== C. 固定模拟数据(seed=%d)上只变 R 的恢复（真值 theta2=0.8） ===' % data_seed)
    print(dfr.to_string(index=False))


# ----------------------------------------------------------------------------
def phase_D(df, train_df, val_df):
    """预测稳定性：固定 theta，eval_metrics_B 随 R 变化。"""
    data_val = D.build_from_df(val_df)
    th_train = D.load_train_est()
    rows = []
    for R in [200, 400, 800, 1600]:
        t0 = time.time()
        m = D.eval_metrics_B(data_val, th_train, R, 456)
        m['R'] = R
        m['sec'] = round(time.time() - t0, 1)
        rows.append(m)
    dfr = pd.DataFrame(rows)
    dfr.to_csv(os.path.join(OUT, 'npD_prediction.csv'), index=False)
    print('=== D. 预测指标随 R（验证集，固定 theta=训练估计） ===')
    print(dfr[['R', 'a2_logloss', 'a3_logloss', 'win_logloss', 'win_brier', 'win_top1', 'sec']].round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['A', 'B', 'C', 'D'], default='A')
    ap.add_argument('--n_contests', type=int, default=2000)
    ap.add_argument('--data_seed', type=int, default=9999)
    args = ap.parse_args()

    df = D.load_data()
    train_ids, val_ids, test_ids = D.make_split(df, seed=2024)
    train_df = df[df['contest_id'].isin(train_ids)].copy()
    val_df = df[df['contest_id'].isin(val_ids)].copy()
    test_df = df[df['contest_id'].isin(test_ids)].copy()

    if args.phase == 'A':
        phase_A(df, train_df)
    elif args.phase == 'B':
        phase_B(df, train_df)
    elif args.phase == 'C':
        phase_C(args.n_contests, args.data_seed)
    elif args.phase == 'D':
        phase_D(df, train_df, val_df)


if __name__ == '__main__':
    main()
