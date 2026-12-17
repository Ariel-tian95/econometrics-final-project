import glob
import json

path = glob.glob('*.ipynb')[0]
nb = json.load(open(path, encoding='utf-8'))

# 1. 实验 2 的历史变量格：把 d 交还给 df
for c in nb['cells']:
    src = ''.join(c.get('source', []))
    if 'hist_win' in src and 'd = df.copy()' in src:
        c['source'] = [
            line.replace(
                "d[['solver_id', 'contest_id', 'n_prior', 'hist_win', 'hist_any']].head(10)\n",
                "df = d  # 让后续实验承接这些列\n\nd[['solver_id', 'contest_id', 'n_prior', 'hist_win', 'hist_any']].head(10)\n"
            )
            for line in c['source']
        ]
        break

# 2. M4 数据格：不再重新读文件，改为承接 df
new_m4 = '''# 承接前面实验的 df，不重新读取文件
if 'A2' not in df.columns:
    df['A2'] = np.select([df['do-both2'] == 1, df['redesign2'] == 1, df['revise2'] == 1], [3, 1, 2], 0)
if 'A3' not in df.columns:
    df['A3'] = np.select([df['do-both3'] == 1, df['redesign3'] == 1, df['revise3'] == 1], [3, 1, 2], 0)
for c, col in [('r2', 'redesign2'), ('v2', 'revise2'), ('b2', 'do-both2'),
               ('r3', 'redesign3'), ('v3', 'revise3'), ('b3', 'do-both3')]:
    if c not in df.columns:
        df[c] = (df[col] == 1).astype(int)
if 'size' not in df.columns:
    df['size'] = df.groupby('contest_id')['contest_id'].transform('size')

def build_from_df(frame):
    by_size = {}
    for _, g in frame.groupby('contest_id'):
        by_size.setdefault(len(g), []).append(g)
    data = {}
    keys = ['A2', 'A3', 'r2', 'v2', 'b2', 'r3', 'v3', 'b3', 'winner']
    for n, gs in by_size.items():
        data[n] = {k: np.stack([g[k].values for g in gs]) for k in keys}
    return data

data_real = build_from_df(df)
print('比赛数:', sum(d['A2'].shape[0] for d in data_real.values()))
print('各规模场数:', {n: d['A2'].shape[0] for n, d in sorted(data_real.items())})
'''

for c in nb['cells']:
    src = ''.join(c.get('source', []))
    if 'def build_from_df' in src and "pd.read_excel" in src:
        c['source'] = new_m4.splitlines(keepends=True)
        break

# 3. 聚类不可用时，改用 HC1 稳健标准误
for c in nb['cells']:
    if c['cell_type'] != 'code':
        continue
    src = ''.join(c.get('source', []))
    if '聚类不可用' in src:
        c['source'] = [
            line.replace("fit(disp=0)\n", "fit(disp=0, cov_type='HC1')\n")
                .replace('使用普通标准误', '改用 HC1 稳健标准误')
            for line in c['source']
        ]

json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('done:', path)
