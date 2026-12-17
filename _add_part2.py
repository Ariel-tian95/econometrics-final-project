import glob
import json

files = glob.glob('*.ipynb')
fsum = files[0]
nb = json.load(open(fsum, encoding='utf-8'))
cells = nb['cells']

md_m2m3 = '''## 实验 2：M2/M3 策略选择与转移

**目的**：回答“谁更可能选哪种策略”和“这次选了什么、下次还选吗”。

**定位**：缩减形式。只用可观测因素，不引入中期潜变量（因为中期星级不可观测）。因此本节只能看相关，不能检验“中期表现是否影响策略”。

**运行顺序**：从下一格开始，逐格运行。
'''

md_hist = '''### 1. 构造历史变量

用 `contest_id` 近似时间顺序（假设编号按时间递增）。对每个选手，计算此前场次的胜率、策略使用率和参赛次数。首次参赛用总体均值填补。
'''

code_hist = '''# 假设 contest_id 近似时间顺序
d = df.copy()
if 'A2' not in d.columns:
    d['A2'] = np.select([d['do-both2'] == 1, d['redesign2'] == 1, d['revise2'] == 1], [3, 1, 2], 0)
if 'A3' not in d.columns:
    d['A3'] = np.select([d['do-both3'] == 1, d['redesign3'] == 1, d['revise3'] == 1], [3, 1, 2], 0)
d['any2'] = (d['A2'] > 0).astype(int)
d['any3'] = (d['A3'] > 0).astype(int)
d['size'] = d.groupby('contest_id')['contest_id'].transform('size')

d = d.sort_values(['solver_id', 'contest_id']).copy()
d['n_prior'] = d.groupby('solver_id').cumcount()
d['prior_win'] = d.groupby('solver_id')['winner'].cumsum() - d['winner']
d['prior_any'] = d.groupby('solver_id')['any2'].cumsum() - d['any2']
d['hist_win'] = d['prior_win'] / d['n_prior'].replace(0, np.nan)
d['hist_any'] = d['prior_any'] / d['n_prior'].replace(0, np.nan)
d['hist_win'] = d['hist_win'].fillna(d['winner'].mean())
d['hist_any'] = d['hist_any'].fillna(d['any2'].mean())

d[['solver_id', 'contest_id', 'n_prior', 'hist_win', 'hist_any']].head(10)
'''

md_m2 = '''### 2. M2：多项 Logit 策略选择

因变量：A2 ∈ {0,1,2,3}（基准 = 0 不动）。解释变量：比赛规模、出场位置、历史胜率、历史策略率、参赛次数。
'''

code_m2 = '''import statsmodels.api as sm
from statsmodels.discrete.discrete_model import MNLogit

X = sm.add_constant(d[['size', 'contest_obs', 'hist_win', 'hist_any', 'n_prior']])
y = d['A2']

try:
    m2 = MNLogit(y, X).fit(disp=0, cov_type='cluster', cov_kwds={'groups': d['contest_id']})
    print('使用聚类稳健标准误')
except Exception as e:
    m2 = MNLogit(y, X).fit(disp=0)
    print('聚类不可用，使用普通标准误:', e)

print('对数似然 %.2f | McFadden R2 %.4f | AIC %.1f' % (m2.llf, m2.prsquared, m2.aic))
'''

md_rrr = '''### 3. M2 结果：相对风险比

相对风险比 = exp(系数)，以“不动”为基准。大于 1 表示相对于不动，更可能选该策略。
'''

code_rrr = '''print('相对风险比（基准：不动）')
print(np.exp(m2.params).round(3))
print()
print('p 值')
print(m2.pvalues.round(3))
'''

md_m3 = '''### 4. M3：策略转移

先看 4×4 转移矩阵和独立性检验；再用多项 Logit 看 A2 是否在控制可观测因素后仍预测 A3。
'''

code_m3 = '''d['cat2'] = np.select([d['A2'] == 3, d['A2'] == 1, d['A2'] == 2], ['两个都做', '只重做', '只精进'], default='不动')
d['cat3'] = np.select([d['A3'] == 3, d['A3'] == 1, d['A3'] == 2], ['两个都做', '只重做', '只精进'], default='不动')
order = ['不动', '只重做', '只精进', '两个都做']

tab = pd.crosstab(d['cat2'], d['cat3'])
print('计数表')
print(tab)
print()
print('行百分比')
print(pd.crosstab(d['cat2'], d['cat3'], normalize='index').reindex(index=order, columns=order).round(3))
print()

from scipy.stats import chi2_contingency
chi2, p, dof, _ = chi2_contingency(tab)
print('独立性检验: chi2=%.2f, df=%d, p=%.3e' % (chi2, dof, p))
'''

md_m3_logit = '''### 5. M3：控制可观测因素后的转移

用多项 Logit 估计 A3，解释变量包括 A2 的三个哑变量和可观测控制。基准组：A2=0（不动）、A3=0（不动）。
'''

code_m3_logit = '''A2d = pd.get_dummies(d['A2'], prefix='A2', drop_first=True).astype(int)
X3 = pd.concat([A2d, d[['size', 'contest_obs', 'hist_win', 'hist_any', 'n_prior']]], axis=1)
X3 = sm.add_constant(X3)

try:
    m3 = MNLogit(d['A3'], X3).fit(disp=0, cov_type='cluster', cov_kwds={'groups': d['contest_id']})
    print('使用聚类稳健标准误')
except Exception as e:
    m3 = MNLogit(d['A3'], X3).fit(disp=0)
    print('聚类不可用，使用普通标准误:', e)

print('对数似然 %.2f | McFadden R2 %.4f | AIC %.1f' % (m3.llf, m3.prsquared, m3.aic))
print()
print('相对风险比（基准：A2=0, A3=0）')
print(np.exp(m3.params).round(3))
'''

md_end = '''### 6. 解读与局限

- M2/M3 是缩减形式，不能识别“中期星级 → 策略”的因果链。
- `hist_win` 是能力代理，不是中期分。
- 转移矩阵的独立性检验若显著，只说明 A2 与 A3 相关，不说明因果。
- 下一步：Part 3 模拟数据，验证 M4 的似然。
'''


def md_cell(src):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': src.splitlines(keepends=True)}


def code_cell(src):
    return {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': src.splitlines(keepends=True),
    }


part2 = [
    md_cell(md_m2m3),
    md_cell(md_hist),
    code_cell(code_hist),
    md_cell(md_m2),
    code_cell(code_m2),
    md_cell(md_rrr),
    code_cell(code_rrr),
    md_cell(md_m3),
    code_cell(code_m3),
    md_cell(md_m3_logit),
    code_cell(code_m3_logit),
    md_cell(md_end),
]

if any('## 实验 2：M2/M3' in ''.join(c.get('source', [])) for c in cells):
    print('Part 2 already present, skip')
else:
    idx = None
    for i, c in enumerate(cells):
        s = ''.join(c.get('source', []))
        if s.startswith('## 实验 2') and 'M4' in s:
            idx = i
            break
    if idx is None:
        raise SystemExit('M4 title not found')
    for j, c in enumerate(part2):
        c['id'] = 'part2-%d' % j
    cells = cells[:idx] + part2 + cells[idx:]
    # 顺延 M4 的编号
    for c in cells:
        s = ''.join(c.get('source', []))
        if s.startswith('## 实验 2') and 'M4' in s:
            c['source'] = [s.replace('## 实验 2', '## 实验 3', 1)]
            break
    nb['cells'] = cells
    json.dump(nb, open(fsum, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('part 2 inserted; total cells', len(cells))
