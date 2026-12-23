# -*- coding: utf-8 -*-
"""
补充计算：后验条件预测、策略频率基准/多数类基准、参数差值 Wald 检验。
运行方式（在方案1目录或任意目录均可）：
    python 补充计算_后验预测与检验.py
仅使用已保存的 R=800 训练集估计值，不重新估计结构模型。
"""
import os
import time
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm, chi2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print('运行前当前目录:', os.getcwd())
if '__file__' in globals():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
else:
    # 直接在 Jupyter/Notebook 单元格中粘贴运行时，__file__ 不存在
    BASE_DIR = os.getcwd()
    _cands = [os.getcwd(),
              r'g:\大学\课程\计量经济学\大作业\方案1',
              r'G:\大学\课程\计量经济学\大作业\方案1']
    for _cand in _cands:
        try:
            if os.path.exists(os.path.join(_cand, '..', '田果.xlsx')):
                BASE_DIR = _cand
                break
        except OSError:
            continue
os.chdir(BASE_DIR)
print('当前工作目录:', BASE_DIR)

# 新建独立输出文件夹，避免写入原有 figures 目录时受损坏/占用影响
OUT_DIR = os.path.join(BASE_DIR, '补充输出')
OUT_FIG = os.path.join(OUT_DIR, 'figures')
try:
    os.makedirs(OUT_FIG, exist_ok=True)
    print('输出目录:', OUT_DIR)
except OSError as e:
    print('创建补充输出目录失败:', repr(e))
    raise

LOG = []
def log(*args):
    s = ' '.join(str(a) for a in args)
    print(s)
    LOG.append(s)

# 输出图片保存到新建的 补充输出/figures 文件夹；保存失败时记录错误并继续计算
def savefig_safe(fig, name):
    path = os.path.join(OUT_FIG, name)
    try:
        fig.savefig(path, bbox_inches='tight')
        log('已更新 ' + path)
        return path
    except OSError as e:
        log('图片保存失败（继续计算）: ' + path + ' -> ' + repr(e))
        return None

def write_text_safe(name, text):
    path = os.path.join(OUT_DIR, name)
    try:
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text)
        log('结果已保存到 ' + path)
        return path
    except OSError as e:
        log('结果文件写入失败（不影响屏幕输出）: ' + path + ' -> ' + repr(e))
        return None

# ============================================================
# 0. 数据准备（与 实验代码汇总_恢复2.ipynb 的 Step 1 完全一致）
# ============================================================
DATA_PATH = None
for cand in ['../田果.xlsx', '田果.xlsx']:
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
for c, col in [('r2', 'redesign2'), ('v2', 'revise2'), ('b2', 'do-both2'),
               ('r3', 'redesign3'), ('v3', 'revise3'), ('b3', 'do-both3')]:
    df[c] = (df[col] == 1).astype(int)

KEYS = ['A2', 'A3', 'r2', 'v2', 'b2', 'r3', 'v3', 'b3', 'winner']

def build_from_df(frame):
    by_size = {}
    for _, g in frame.groupby('contest_id'):
        by_size.setdefault(len(g), []).append(g)
    return {n: {k: np.stack([g[k].values for g in gs]) for k in KEYS}
            for n, gs in by_size.items()}

all_ids = df['contest_id'].unique().copy()
rng_split = np.random.default_rng(2024)
rng_split.shuffle(all_ids)
n_all = len(all_ids)
n_train = int(round(0.6 * n_all))
n_val = int(round(0.2 * n_all))
train_ids = all_ids[:n_train]
val_ids = all_ids[n_train:n_train + n_val]
test_ids = all_ids[n_train + n_val:]

train_df = df[df['contest_id'].isin(train_ids)].copy()
val_df = df[df['contest_id'].isin(val_ids)].copy()
test_df = df[df['contest_id'].isin(test_ids)].copy()
data_train = build_from_df(train_df)
data_val = build_from_df(val_df)
data_test = build_from_df(test_df)

# ============================================================
# 1. 模型函数（与 实验代码汇总_恢复2.ipynb 的 Step 3 一致）
# ============================================================
NAMES_B = ['a21', 'a22', 'a23', 'theta2', 'bR', 'bV', 'bB',
           'a31', 'a32', 'a33', 'theta3', 'bR3', 'bV3', 'bB3']

def _lp(U, A):
    return np.take_along_axis(U, A[None, :, :, None], axis=-1).squeeze(-1) \
           - logsumexp(U, axis=-1)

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
        Pw = np.exp(q2 - q2.max(-1, keepdims=True))
        Pw /= Pw.sum(-1, keepdims=True)
        dw = d['winner'][None] - Pw

        Lr = (_lp(U2, d['A2']) + _lp(U3, d['A3'])).sum(-1) \
             + (q2 * d['winner'][None]).sum(-1) - logsumexp(q2, axis=-1)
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

# ============================================================
# 2. 已保存的 R=800 训练集估计值
# ============================================================
THETA_HAT = np.array([-1.1678, -1.1340, -1.1998, 0.9920,
                      0.4114, 0.2446, 0.4533,
                      -0.4259, -0.4365, -0.4520, 0.6221,
                      0.8944, 0.4071, 0.9008], dtype=float)

def _softmax_axis0(logw):
    return np.exp(logw - logsumexp(logw, axis=0, keepdims=True))

def _predict_groups(data_eval, theta_b, R_pred, seed):
    """A3 条件于已观察 A2；冠军条件于已观察 A2、A3。A2 保留先验边际预测。"""
    draws = make_draws_q(data_eval, R_pred, seed)
    (a21, a22, a23, t2, bR, bV, bB,
     a31, a32, a33, t3, bR3, bV3, bB3) = theta_b
    groups = []
    for n, d in data_eval.items():
        C = d['A2'].shape[0]
        q = draws[n]['q'][:, :C, :]

        U2 = np.stack([np.zeros_like(q), a21 + t2 * q,
                       a22 + t2 * q, a23 + t2 * q], axis=-1)
        P2 = np.exp(U2 - U2.max(-1, keepdims=True))
        P2 /= P2.sum(-1, keepdims=True)
        P2m = P2.mean(axis=0)
        lp2 = _lp(U2, d['A2'])

        q1 = q + bR * d['r2'][None] + bV * d['v2'][None] + bB * d['b2'][None]
        U3 = np.stack([np.zeros_like(q1), a31 + t3 * q1,
                       a32 + t3 * q1, a33 + t3 * q1], axis=-1)
        P3 = np.exp(U3 - U3.max(-1, keepdims=True))
        P3 /= P3.sum(-1, keepdims=True)
        lp3 = _lp(U3, d['A3'])
        w2 = _softmax_axis0(lp2)  # (R, C, n)
        P3m = np.einsum('rci,rcik->cik', w2, P3)  # (C, n, 4)

        q2 = q1 + bR3 * d['r3'][None] + bV3 * d['v3'][None] + bB3 * d['b3'][None]
        Pw = np.exp(q2 - q2.max(-1, keepdims=True))
        Pw /= Pw.sum(-1, keepdims=True)
        loglik_joint = (lp2 + lp3).sum(axis=-1)  # (R, C)
        wt = _softmax_axis0(loglik_joint)       # (R, C)
        Pwm = np.einsum('rc,rci->ci', wt, Pw)   # (C, n)

        ess_a3 = (1.0 / np.sum(w2 * w2, axis=0)).ravel()
        ess_win = 1.0 / np.sum(wt * wt, axis=0)
        groups.append(dict(d=d, P2m=P2m, P3m=P3m, Pwm=Pwm,
                           ess_a3=ess_a3, ess_win=ess_win))
    return groups

def posterior_predictions_B(data_eval, theta_b, R_pred, seed):
    groups = _predict_groups(data_eval, theta_b, R_pred, seed)
    out = dict(A2=[], P2=[], A3=[], P3=[], W=[], Pw=[])
    for g in groups:
        d = g['d']
        out['A2'].append(d['A2'].ravel())
        out['P2'].append(g['P2m'].reshape(-1, 4))
        out['A3'].append(d['A3'].ravel())
        out['P3'].append(g['P3m'].reshape(-1, 4))
        out['W'].append(d['winner'].ravel())
        out['Pw'].append(g['Pwm'].ravel())
    return {k: np.concatenate(v, axis=0) for k, v in out.items()}

def eval_metrics_B_post(data_eval, theta_b, R_pred, seed):
    groups = _predict_groups(data_eval, theta_b, R_pred, seed)
    a2_ll, a2_acc, a3_ll, a3_acc, w_ll, w_brier, w_top1 = [], [], [], [], [], [], []
    ess_a3_all, ess_win_all = [], []
    for g in groups:
        d = g['d']
        P2m, P3m, Pwm = g['P2m'], g['P3m'], g['Pwm']

        A2 = d['A2']
        p2 = np.take_along_axis(P2m, A2[:, :, None], axis=-1).squeeze(-1)
        a2_ll.append((-np.log(p2 + 1e-12)).ravel())
        a2_acc.append((P2m.argmax(axis=-1) == A2).astype(float).ravel())

        A3 = d['A3']
        p3 = np.take_along_axis(P3m, A3[:, :, None], axis=-1).squeeze(-1)
        a3_ll.append((-np.log(p3 + 1e-12)).ravel())
        a3_acc.append((P3m.argmax(axis=-1) == A3).astype(float).ravel())

        W = d['winner']
        p_win = (Pwm * W).sum(axis=1)
        w_ll.append(-np.log(p_win + 1e-12))
        w_brier.append(((Pwm - W) ** 2).sum(axis=1))
        w_top1.append((Pwm.argmax(axis=1) == W.argmax(axis=1)).astype(float))
        ess_a3_all.append(g['ess_a3'])
        ess_win_all.append(g['ess_win'])

    res = dict(a2_logloss=float(np.mean(np.concatenate(a2_ll))),
               a2_acc=float(np.mean(np.concatenate(a2_acc))),
               a3_logloss=float(np.mean(np.concatenate(a3_ll))),
               a3_acc=float(np.mean(np.concatenate(a3_acc))),
               win_logloss=float(np.mean(np.concatenate(w_ll))),
               win_brier=float(np.mean(np.concatenate(w_brier))),
               win_top1=float(np.mean(np.concatenate(w_top1))))
    ess = dict(a3_mean=float(np.mean(np.concatenate(ess_a3_all))),
               win_mean=float(np.mean(np.concatenate(ess_win_all))),
               win_min=float(np.min(np.concatenate(ess_win_all))))
    return res, ess

# ============================================================
# 3. 后验预测指标
# ============================================================
R_PRED_POST = 2000
m_b_val, ess_val = eval_metrics_B_post(data_val, THETA_HAT, R_PRED_POST, 456)
m_b_test, ess_test = eval_metrics_B_post(data_test, THETA_HAT, R_PRED_POST, 789)
log('=' * 72)
log('后验条件预测（R_pred=%d）' % R_PRED_POST)
for nm, mm, ee in [('验证集', m_b_val, ess_val), ('测试集', m_b_test, ess_test)]:
    log(nm + ': ' + str({k: round(v, 4) for k, v in mm.items()}))
    log('  ESS A3均值=%.1f | 冠军后验权重均值=%.1f | 冠军最小=%.1f' %
        (ee['a3_mean'], ee['win_mean'], ee['win_min']))

r_val = {'a2_logloss': 1.3863, 'a2_acc': 0.25, 'a3_logloss': 1.3863, 'a3_acc': 0.25,
         'win_logloss': 1.8719, 'win_brier': 0.8391, 'win_top1': 0.1609}
r_test = {'a2_logloss': 1.3863, 'a2_acc': 0.25, 'a3_logloss': 1.3863, 'a3_acc': 0.25,
          'win_logloss': 1.8874, 'win_brier': 0.8413, 'win_top1': 0.1587}
m1_val = {'win_logloss': 1.6832, 'win_brier': 0.7867, 'win_top1': 0.2625}
m1_test = {'win_logloss': 1.7593, 'win_brier': 0.8086, 'win_top1': 0.2350}

# ============================================================
# 4. 训练集频率基准与多数类基准
# ============================================================
def _flat(data, key):
    return np.concatenate([d[key].ravel() for d in data.values()])

def _fixed_prob_metrics(data, key, row):
    y = _flat(data, key)
    row = np.asarray(row, dtype=float)
    ll = float(-np.mean(np.log(np.clip(row[y], 1e-12, 1))))
    acc = float(np.mean(np.argmax(row) == y))
    return ll, acc

train_freq = {k: np.bincount(_flat(data_train, k), minlength=4).astype(float)
              / len(_flat(data_train, k)) for k in ['A2', 'A3']}
log('=' * 72)
log('训练集类别频率: ' + str({k: np.round(v, 4).tolist() for k, v in train_freq.items()}))
base_rows = []
for key in ['A2', 'A3']:
    freq = train_freq[key]
    for nm, data_eval in [('验证集', data_val), ('测试集', data_test)]:
        ll_f, acc_f = _fixed_prob_metrics(data_eval, key, freq)
        y = _flat(data_eval, key)
        acc_m = float(np.mean(y == 0))
        log('%s %s | 训练频率: logloss=%.4f acc=%.4f | 多数类(不动): acc=%.4f, logloss=%s' %
            (nm, key, ll_f, acc_f, acc_m, 'inf' if np.any(y > 0) else '0'))
        base_rows.append(dict(data=nm, target=key, freq_logloss=ll_f,
                              freq_acc=acc_f, majority_acc=acc_m))
log(pd.DataFrame(base_rows).round(4).to_string(index=False))

# ============================================================
# 5. 预测数组与图表
# ============================================================
pred_val = posterior_predictions_B(data_val, THETA_HAT, R_PRED_POST, 456)
pred_test = posterior_predictions_B(data_test, THETA_HAT, R_PRED_POST, 789)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 110
plt.rcParams['savefig.dpi'] = 180

# ---- 图 4：预测表现对比 ----
def _annotate_bars(ax, bars, fmt='%.3f', fs=7):
    for b in bars:
        h = b.get_height()
        if np.isfinite(h):
            ax.text(b.get_x() + b.get_width() / 2, h, fmt % h,
                    ha='center', va='bottom', fontsize=fs)

fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
labels_data = ['验证集', '测试集']
x = np.arange(2)
width = 0.34
ax = axes[0, 0]
b1 = ax.bar(x - width / 2, [r_val['a2_logloss'], r_test['a2_logloss']],
            width, label='随机', color='#9E9E9E', alpha=0.85)
b2 = ax.bar(x + width / 2, [m_b_val['a2_logloss'], m_b_test['a2_logloss']],
            width, label='结构模型', color='#4C78A8', alpha=0.9)
_annotate_bars(ax, b1); _annotate_bars(ax, b2)
ax.set_xticks(x); ax.set_xticklabels(labels_data)
ax.set_ylabel('log loss'); ax.set_title('中期选择 A2：log loss')
ax.set_ylim(0, max(b1[0].get_height(), b2[0].get_height()) * 1.18)
ax.grid(axis='y', alpha=0.25); ax.legend(frameon=False)

ax = axes[0, 1]
b1 = ax.bar(x - width / 2, [r_val['a3_logloss'], r_test['a3_logloss']],
            width, label='随机', color='#9E9E9E', alpha=0.85)
b2 = ax.bar(x + width / 2, [m_b_val['a3_logloss'], m_b_test['a3_logloss']],
            width, label='结构模型', color='#4C78A8', alpha=0.9)
_annotate_bars(ax, b1); _annotate_bars(ax, b2)
ax.set_xticks(x); ax.set_xticklabels(labels_data)
ax.set_ylabel('log loss'); ax.set_title('后期选择 A3：log loss')
ax.set_ylim(0, max(b1[0].get_height(), b2[0].get_height()) * 1.18)
ax.grid(axis='y', alpha=0.25); ax.legend(frameon=False)

ax = axes[1, 0]
width3 = 0.26
vals = [[r_val['win_logloss'], r_test['win_logloss']],
        [m1_val['win_logloss'], m1_test['win_logloss']],
        [m_b_val['win_logloss'], m_b_test['win_logloss']]]
colors = ['#9E9E9E', '#F58518', '#4C78A8']
names = ['随机', '基准模型', '结构模型']
for j in range(3):
    bars = ax.bar(x + (j - 1) * width3, vals[j], width3,
                  label=names[j], color=colors[j], alpha=0.88)
    _annotate_bars(ax, bars)
ax.set_xticks(x); ax.set_xticklabels(labels_data)
ax.set_ylabel('log loss'); ax.set_title('冠军预测：log loss')
ax.set_ylim(0, max(max(v) for v in vals) * 1.16)
ax.grid(axis='y', alpha=0.25); ax.legend(frameon=False)

ax = axes[1, 1]
vals = [[r_val['win_top1'], r_test['win_top1']],
        [m1_val['win_top1'], m1_test['win_top1']],
        [m_b_val['win_top1'], m_b_test['win_top1']]]
for j in range(3):
    bars = ax.bar(x + (j - 1) * width3, vals[j], width3,
                  label=names[j], color=colors[j], alpha=0.88)
    _annotate_bars(ax, bars)
ax.set_xticks(x); ax.set_xticklabels(labels_data)
ax.set_ylabel('Top-1 命中率'); ax.set_title('冠军预测：Top-1')
ax.set_ylim(0, max(max(v) for v in vals) * 1.22)
ax.grid(axis='y', alpha=0.25); ax.legend(frameon=False)
fig.suptitle('样本外预测表现对比', fontsize=13)
fig.tight_layout()
savefig_safe(fig, 'fig4_prediction_comparison.png')
plt.close(fig)

# ---- 图 9：策略边际分布拟合 ----
labels = ['不动', '只重做', '只精进', '两个都做']
fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
x4 = np.arange(4); w = 0.36
for rr, (nm, pred) in enumerate([('验证集', pred_val), ('测试集', pred_test)]):
    for cc, key in enumerate(['A2', 'A3']):
        ax = axes[rr, cc]
        y = pred[key]
        obs = np.bincount(y, minlength=4) / len(y)
        ppr = pred['P' + key[1]].mean(axis=0)
        b1 = ax.bar(x4 - w / 2, obs, w, label='实际比例', color='#4C78A8', alpha=.88)
        b2 = ax.bar(x4 + w / 2, ppr, w, label='模型预测比例', color='#F58518', alpha=.88)
        for bars in (b1, b2):
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 0.008,
                        '%.1f%%' % (100 * h), ha='center', va='bottom', fontsize=7.5)
        ax.axhline(0.25, color='#888888', ls='--', lw=1, label='均匀基准 25%')
        ax.set_xticks(x4); ax.set_xticklabels(labels)
        ax.set_ylim(0, 0.62); ax.set_ylabel('比例')
        ax.set_title('%s %s' % (nm, '中期 A2' if key == 'A2' else '后期 A3'))
        ax.grid(axis='y', alpha=.25); ax.legend(frameon=False, fontsize=7.5, loc='upper right')
fig.suptitle('策略选择的实际比例与模型预测比例', fontsize=13)
fig.tight_layout()
savefig_safe(fig, 'fig5_strategy_marginal_fit.png')
plt.close(fig)

# ---- 图 10：冠军校准 ----
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
for ax, pred, name in [(axes[0], pred_val, '验证集'), (axes[1], pred_test, '测试集')]:
    p = pred['Pw'].ravel()
    y = pred['W'].ravel()
    edges = np.quantile(p, np.linspace(0, 1, 6))
    edges = np.unique(edges)
    xs, ys, ns = [], [], []
    for i in range(len(edges) - 1):
        mask = (p >= edges[i]) & (p <= edges[i + 1] if i == len(edges) - 2 else p < edges[i + 1])
        if mask.sum() > 0:
            xs.append(p[mask].mean()); ys.append(y[mask].mean()); ns.append(mask.sum())
    ax.plot([0, max(p.max(), 0.5)], [0, max(p.max(), 0.5)], 'k--', lw=1, label='45° 参考线')
    ax.plot(xs, ys, 'o-', color='#4C78A8', lw=1.8, ms=6, label='结构模型')
    for xi, yi, ni in zip(xs, ys, ns):
        ax.annotate('n=%d' % ni, (xi, yi), textcoords='offset points', xytext=(4, -10), fontsize=7)
    ax.set_xlabel('平均预测夺冠概率'); ax.set_ylabel('实际夺冠比例')
    ax.set_title(name + '：冠军预测校准'); ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    ax.set_xlim(0, max(0.45, max(p.max(), max(xs)) * 1.15))
    ax.set_ylim(0, max(0.45, max(ys) * 1.25))
fig.suptitle('冠军预测校准曲线（按预测概率五等分）', fontsize=13)
fig.tight_layout()
savefig_safe(fig, 'fig6_winner_calibration.png')
plt.close(fig)

# ---- 图 11：预测概率直方图 ----
P2 = np.asarray(pred_val['P2']); P3 = np.asarray(pred_val['P3'])
A2 = np.asarray(pred_val['A2']); A3 = np.asarray(pred_val['A3'])
Pw = np.asarray(pred_val['Pw']).ravel(); W = np.asarray(pred_val['W']).ravel()
p2_obs = P2[np.arange(len(A2)), A2]
p3_obs = P3[np.arange(len(A3)), A3]
p_win_actual = Pw[W == 1]
fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0))
items = [(axes[0, 0], p2_obs, '中期 A2：真实所选项的预测概率', '#4C78A8'),
         (axes[0, 1], p3_obs, '后期 A3：真实所选项的预测概率', '#54A24B'),
         (axes[1, 0], p_win_actual, '冠军：真实冠军的预测概率', '#F58518'),
         (axes[1, 1], Pw, '冠军：全体选手的预测夺冠概率', '#B2799A')]
for ax, vals, title, color in items:
    vals = np.asarray(vals, dtype=float)
    ax.hist(vals, bins=20, color=color, alpha=0.75, edgecolor='white')
    ax.axvline(vals.mean(), color='black', ls='--', lw=1.5, label='均值 %.3f' % vals.mean())
    ax.set_title(title, fontsize=10); ax.set_xlabel('预测概率'); ax.set_ylabel('样本数')
    ax.grid(axis='y', alpha=0.25); ax.legend(frameon=False, fontsize=8)
fig.suptitle('预测概率直方图（验证集，结构模型）', fontsize=13)
fig.tight_layout()
savefig_safe(fig, 'fig11_pred_prob_hist.png')
plt.close(fig)

# ============================================================
# 6. 参数差值 Wald 检验（需重新计算 Hessian，约 3–5 分钟）
# ============================================================
RUN_DIFF_TEST = True
log('=' * 72)
if RUN_DIFF_TEST:
    R_TRAIN_DIFF = 800
    draws_train_diff = make_draws_q(data_train, R_TRAIN_DIFF, 789)
    theta_hat = THETA_HAT.copy()
    eps = 1e-4
    n_par = len(theta_hat)
    H = np.zeros((n_par, n_par))
    log('正在计算 Hessian 以进行参数差值检验（约 3–5 分钟）...')
    t0 = time.time()
    for i in range(n_par):
        xp = theta_hat.copy(); xp[i] += eps
        xm = theta_hat.copy(); xm[i] -= eps
        gp = grad_ll_b(xp, data_train, draws_train_diff, R_TRAIN_DIFF)
        gm = grad_ll_b(xm, data_train, draws_train_diff, R_TRAIN_DIFF)
        H[i] = (gp - gm) / (2 * eps)
    H = 0.5 * (H + H.T)
    cov = np.linalg.pinv(H)
    log('Hessian 用时 %.1f 秒' % (time.time() - t0))

    def wald_pair(i, j):
        diff = theta_hat[i] - theta_hat[j]
        var = cov[i, i] + cov[j, j] - 2 * cov[i, j]
        se = np.sqrt(max(var, 1e-20))
        z = diff / se
        p = 2 * norm.sf(abs(z))
        return diff, se, z, p

    pairs = [('bR', 'bV', 4, 5), ('bR', 'bB', 4, 6), ('bV', 'bB', 5, 6),
             ('bR3', 'bV3', 11, 12), ('bR3', 'bB3', 11, 13), ('bV3', 'bB3', 12, 13)]
    log('参数差值 Wald 检验:')
    diff_rows = []
    for n1, n2, i, j in pairs:
        d0, se0, z0, p0 = wald_pair(i, j)
        diff_rows.append(dict(diff=n1 + '-' + n2, est=d0, se=se0, z=z0, p=p0))
        log('%-9s diff=%+.4f | SE=%.4f | z=%+.2f | p=%.4f' %
            (n1 + '-' + n2, d0, se0, z0, p0))
    log(pd.DataFrame(diff_rows).round(4).to_string(index=False))

    def wald_joint_equal(idxs):
        Cmat = np.zeros((len(idxs) - 1, n_par))
        for rr in range(len(idxs) - 1):
            Cmat[rr, idxs[0]] = 1.0
            Cmat[rr, idxs[rr + 1]] = -1.0
        dvec = Cmat @ theta_hat
        V = Cmat @ cov @ Cmat.T
        W = float(dvec @ np.linalg.pinv(V) @ dvec)
        p = float(chi2.sf(W, df=len(idxs) - 1))
        return W, p
    for nm, idxs in [('b_mid 三者相等', [4, 5, 6]), ('b_late 三者相等', [11, 12, 13])]:
        W, p = wald_joint_equal(idxs)
        log('%s: chi2=%.2f, df=%d, p=%.4f' % (nm, W, len(idxs) - 1, p))
else:
    log('RUN_DIFF_TEST=False：未进行参数差值检验。')

write_text_safe('补充计算结果.txt', '\n'.join(LOG) + '\n')
print('\n全部完成。')
