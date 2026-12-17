import glob
import json

path = [p for p in glob.glob(r'g:/大学/课程/计量经济学/大作业/*.ipynb') if 'M4' in p][0]
nb = json.load(open(path, encoding='utf-8'))
cells = nb['cells']


def find(marker):
    for i, c in enumerate(cells):
        if marker in ''.join(c.get('source', [])):
            return i
    raise ValueError(marker)


unpack_src = '''def unpack(x):
    """无约束 x -> 自然参数：beta1 = exp(x0)，其余不变。"""
    beta1 = np.exp(x[0])
    return np.concatenate([[beta1], x[1:]])


def neg_ll_x(x, data, draws, R):
    return neg_ll(unpack(x), data, draws, R)


def grad_ll_x(x, data, draws, R):
    th = unpack(x)
    g = grad_ll(th, data, draws, R)
    g[0] *= th[0]  # d beta1 / d x0 = beta1
    return g
'''

recovery_src = '''# 重参数化：beta1 = exp(x0) > 0；其余参数不再设硬边界
x0_u = TRUE.copy()
x0_u[0] = np.log(TRUE[0])

t0 = time.time()
res = minimize(neg_ll_x, x0_u, args=(data_sim, draws_sim, R_SIM),
               jac=grad_ll_x, method='L-BFGS-B',
               options={'maxiter': 100, 'maxfun': 2500, 'disp': True})
theta_hat = unpack(res.x)
print('耗时 %.1f 秒' % (time.time() - t0))
print('收敛:', res.success, '|', res.message)
print('负对数似然: %.2f' % res.fun)
print('梯度范数(inf): %.2e' % np.max(np.abs(grad_ll_x(res.x, data_sim, draws_sim, R_SIM))))
'''

comp_src = '''comp = pd.DataFrame({
    '参数': NAMES,
    '真值': TRUE,
    '估计': theta_hat,
    '偏差': theta_hat - TRUE,
}).round(3)
comp
'''

diag_src = '''# 边界与识别诊断
print('beta1 = %.4f（真值 %.3f）' % (theta_hat[0], TRUE[0]))
print('最大梯度分量: %.2e' % np.max(np.abs(grad_ll_x(res.x, data_sim, draws_sim, R_SIM))))
if theta_hat[0] < 1e-3:
    print('警告：beta1 接近 0，可能弱识别')
for name, val in zip(NAMES, theta_hat):
    if abs(val) > 4:
        print('警告：%s = %.2f，接近边界或发散' % (name, val))
'''

real_src = '''# 抽样 400 场，保持规模结构
rng1 = np.random.default_rng(2024)
all_c = df['contest_id'].unique()
pick = rng1.choice(all_c, size=400, replace=False)
df_sub = df[df['contest_id'].isin(pick)].copy()
data_sub = build_from_df(df_sub)
R_REAL = 40
draws_sub = make_draws(data_sub, R_REAL, seed=456)

x0_real = np.array([1.0, -1.0, -1.0, -1.0, 0.8, 0.5, 0.3, 0.6,
                    -1.0, -1.0, -1.0, 0.8, 0.4, 0.2, 0.5, 1.0, 0.3])
x0_real_u = x0_real.copy()
x0_real_u[0] = np.log(x0_real[0])

t0 = time.time()
res_real = minimize(neg_ll_x, x0_real_u, args=(data_sub, draws_sub, R_REAL),
                    jac=grad_ll_x, method='L-BFGS-B',
                    options={'maxiter': 60, 'maxfun': 1500, 'disp': True})
theta_real = unpack(res_real.x)
print('耗时 %.1f 秒' % (time.time() - t0))
print('收敛:', res_real.success, '|', res_real.message)
print('梯度范数(inf): %.2e' % np.max(np.abs(grad_ll_x(res_real.x, data_sub, draws_sub, R_REAL))))

pd.DataFrame({'参数': NAMES, '估计': theta_real}).round(3)
'''


def code_cell(src):
    return {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': src.splitlines(keepends=True),
    }


i_grad = find('def grad_ll')
i_rec = find('res = minimize(neg_ll')
i_comp = find('comp = pd.DataFrame')
i_real = find('res_real = minimize(neg_ll')

assert i_grad < i_rec < i_comp < i_real

new_cells = []
for i, c in enumerate(cells):
    if i == i_grad:
        new_cells.append(c)
        new_cells.append(code_cell(unpack_src))
    elif i == i_rec:
        new_cells.append(code_cell(recovery_src))
    elif i == i_comp:
        new_cells.append(code_cell(comp_src))
        new_cells.append(code_cell(diag_src))
    elif i == i_real:
        new_cells.append(code_cell(real_src))
    else:
        new_cells.append(c)

nb['cells'] = new_cells
json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('updated:', path)
print('cells:', len(nb['cells']), 'code:', sum(c['cell_type'] == 'code' for c in nb['cells']))
