import glob
import json

path = glob.glob(r'g:/大学/课程/计量经济学/大作业/实验2*.ipynb')[0]
nb = json.load(open(path, encoding='utf-8'))
cells = nb['cells']

grad_src = '''def grad_ll(theta, data, draws, R):
    """负对数似然的解析梯度（score 的相反数）。"""
    (beta1, a21, a22, a23, theta2, bR, bV, bB,
     a31, a32, a33, theta3, bR3, bV3, bB3, w1, w2) = theta
    total = np.zeros(len(theta))
    for n, d in data.items():
        C = d['A2'].shape[0]
        u = draws[n]['u'][:, :C, :]
        e2 = draws[n]['e2'][:, :C, :]

        q = u
        s2 = beta1 * q + e2

        U2 = np.stack([np.zeros_like(s2), a21 + theta2 * s2,
                       a22 + theta2 * s2, a23 + theta2 * s2], axis=-1)
        P2 = np.exp(U2 - U2.max(axis=-1, keepdims=True))
        P2 /= P2.sum(axis=-1, keepdims=True)
        delta2 = np.eye(4)[d['A2']][None] - P2
        S2 = delta2[..., 1:].sum(axis=-1)

        q1 = q + bR * d['r2'][None] + bV * d['v2'][None] + bB * d['b2'][None]
        U3 = np.stack([np.zeros_like(q1), a31 + theta3 * q1,
                       a32 + theta3 * q1, a33 + theta3 * q1], axis=-1)
        P3 = np.exp(U3 - U3.max(axis=-1, keepdims=True))
        P3 /= P3.sum(axis=-1, keepdims=True)
        delta3 = np.eye(4)[d['A3']][None] - P3
        S3 = delta3[..., 1:].sum(axis=-1)

        q2 = q1 + bR3 * d['r3'][None] + bV3 * d['v3'][None] + bB3 * d['b3'][None]
        s3 = w1 * q2 + w2 * s2
        Pw = np.exp(s3 - s3.max(axis=-1, keepdims=True))
        Pw /= Pw.sum(axis=-1, keepdims=True)
        dw = d['winner'][None] - Pw

        lp2 = np.take_along_axis(U2, d['A2'][None, :, :, None], axis=-1).squeeze(-1) \\
              - logsumexp(U2, axis=-1)
        lp3 = np.take_along_axis(U3, d['A3'][None, :, :, None], axis=-1).squeeze(-1) \\
              - logsumexp(U3, axis=-1)
        Lr = (lp2 + lp3).sum(axis=-1) + (s3 * d['winner'][None]).sum(axis=-1) \\
             - logsumexp(s3, axis=-1)
        W = np.exp(Lr - logsumexp(Lr, axis=0)[None, :])

        g = {}
        g['a21'] = delta2[..., 1].sum(axis=-1)
        g['a22'] = delta2[..., 2].sum(axis=-1)
        g['a23'] = delta2[..., 3].sum(axis=-1)
        g['theta2'] = (s2 * S2).sum(axis=-1)
        g['a31'] = delta3[..., 1].sum(axis=-1)
        g['a32'] = delta3[..., 2].sum(axis=-1)
        g['a33'] = delta3[..., 3].sum(axis=-1)
        g['theta3'] = (q1 * S3).sum(axis=-1)
        g['beta1'] = (q * (theta2 * S2 + w2 * dw)).sum(axis=-1)
        g['bR'] = ((theta3 * S3 + w1 * dw) * d['r2'][None]).sum(axis=-1)
        g['bV'] = ((theta3 * S3 + w1 * dw) * d['v2'][None]).sum(axis=-1)
        g['bB'] = ((theta3 * S3 + w1 * dw) * d['b2'][None]).sum(axis=-1)
        g['bR3'] = (w1 * dw * d['r3'][None]).sum(axis=-1)
        g['bV3'] = (w1 * dw * d['v3'][None]).sum(axis=-1)
        g['bB3'] = (w1 * dw * d['b3'][None]).sum(axis=-1)
        g['w1'] = (dw * q2).sum(axis=-1)
        g['w2'] = (dw * s2).sum(axis=-1)

        for k, name in enumerate(NAMES):
            total[k] += (W * g[name]).sum()
    return -total
'''

check_src = '''# 检验：解析梯度 vs 数值梯度
g_an = grad_ll(TRUE, data_sim, draws_sim, R_SIM)
g_num = np.zeros_like(g_an)
h = 1e-5
for i in range(len(g_an)):
    tp = TRUE.copy(); tp[i] += h
    tm = TRUE.copy(); tm[i] -= h
    g_num[i] = (neg_ll(tp, data_sim, draws_sim, R_SIM)
                - neg_ll(tm, data_sim, draws_sim, R_SIM)) / (2 * h)
print('解析梯度与数值梯度的最大绝对误差: %.2e' % np.max(np.abs(g_an - g_num)))
'''

md_grad = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## 解析梯度（score）\n",
        "\n",
        "对式 (4.15) 逐项求导，得到解析 score。用它替代数值差分：优化更快、数值误差更小。\n",
        "推导见报告稿 §4.4.5，各参数得分见式 (4.16)–(4.20)。\n"
    ]
}

grad_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": grad_src.splitlines(keepends=True),
}

check_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": check_src.splitlines(keepends=True),
}

idx_neg = next(i for i, c in enumerate(cells) if 'def make_draws' in ''.join(c.get('source', [])))
idx_sim = next(i for i, c in enumerate(cells) if 'data_sim = build_from_recs' in ''.join(c.get('source', [])))

new_cells = []
for i, c in enumerate(cells):
    new_cells.append(c)
    if i == idx_neg:
        new_cells.append(md_grad)
        new_cells.append(grad_cell)
    if i == idx_sim:
        new_cells.append(check_cell)

for c in new_cells:
    if c['cell_type'] != 'code':
        continue
    src = ''.join(c['source'])
    if 'res = minimize(neg_ll' in src or 'res_real = minimize(neg_ll' in src:
        out = []
        for line in c['source']:
            out.append(line)
            if 'args=(data_sim, draws_sim, R_SIM),' in line or 'args=(data_sub, draws_sub, R_REAL),' in line:
                indent = line[:len(line) - len(line.lstrip())]
                out.append(indent + 'jac=grad_ll,\n')
        c['source'] = out

nb['cells'] = new_cells
json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('updated:', path)
print('cells:', len(nb['cells']), 'code:', sum(c['cell_type'] == 'code' for c in nb['cells']))
