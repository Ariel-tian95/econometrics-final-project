import glob
import json

path = glob.glob('*恢复*.ipynb')[0]
nb = json.load(open(path, encoding='utf-8'))

new = '''def ame(model, var):
    """切换单个选手的 var 从 0 到 1，其对自身夺冠概率的平均影响。"""
    beta = model.params[var]
    total, count = 0.0, 0
    for _, g in df.groupby('contest_id'):
        xb = g[['any2', 'any3']].values @ model.params.values
        cur = g[var].values
        for i in range(len(g)):
            x1 = xb.copy(); x1[i] += beta * (1 - cur[i])
            x0 = xb.copy(); x0[i] += beta * (0 - cur[i])
            p1 = np.exp(x1 - x1.max()); p1 = p1 / p1.sum()
            p0 = np.exp(x0 - x0.max()); p0 = p0 / p0.sum()
            total += p1[i] - p0[i]
            count += 1
    return total / count

for v in ['any2', 'any3']:
    val = ame(m1, v)
    print('%s 的平均边际效应：%.4f（约 %.2f 个百分点）' % (v, val, 100 * val))
'''

for c in nb['cells']:
    if 'def ame(model, var)' in ''.join(c.get('source', [])):
        c['source'] = new.splitlines(keepends=True)
        c['outputs'] = []
        break

json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('AME cell fixed')
