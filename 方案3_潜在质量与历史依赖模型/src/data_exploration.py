"""python contest_eda.py 田果.xlsx > results.md   (UTF-8)"""
import sys, hashlib, platform
from pathlib import Path
import pandas as pd
import numpy as np
import openpyxl

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def table(header, rows):
    print('\n|'+header+'|')
    print('|'+'---|'*(header.count('|')+1))
    for row in rows:
        print('|'+'|'.join(map(str,row))+'|')
    print()

file=Path(sys.argv[1])
digest=hashlib.sha256(file.read_bytes()).hexdigest()
check(digest=='4bc1c942dd760d07d793eb7f0547a34d9ed382d8a933cdd521cc429a0d894aa0','输入文件与实验版本不同')
x=pd.read_excel(file,sheet_name='1',engine='openpyxl')
check(x.shape==(13917,12) and not x.isna().any().any(),'维度或缺失异常')
check(not x.duplicated(['contest_id','solver_id']).any(),'场内重复选手')
x=x.sort_values(['contest_id','solver_id']).reset_index(drop=True)
c,ci=np.unique(x.contest_id,return_inverse=True)
s,si=np.unique(x.solver_id,return_inverse=True)
n=np.bincount(ci)
m=np.bincount(si)
check(np.array_equal(n[ci],x.contest_obs_total),'人数不符')
check(np.array_equal(x.sort_values(['contest_id','contest_obs']).contest_obs,
                        np.concatenate([np.arange(1,k+1) for k in n])),'场内序号异常')
check(x.winner.isin([0,1]).all() and x.event.eq(0).all(),'结果或事件字段异常')
w=x.winner.to_numpy(dtype=np.int64)
check(np.all(np.bincount(ci,weights=w)==1),'冠军数异常')
names=['不动','重做','精进','都做']
def decode(t):
    a=x[[v+str(t) for v in ('redesign','revise','do-both')]]
    check(a.isin([0,1]).all().all() and a.sum(axis=1).le(1).all(),'策略编码异常')
    return a.to_numpy(dtype=np.int64)@np.arange(1,4)
a,b=decode(2),decode(3)
path=a*4+b
N=len(x)
F=lambda v:f'{100*v:.2f}%'
print('### 数据与校验\n')
print('SHA256',digest,'\n\nPython',platform.python_version(),'pandas',pd.__version__,'NumPy',np.__version__,'openpyxl',openpyxl.__version__)
print(f'\n{N} 条，{len(c)} 场，{len(s)} 人。缺失、场内重复选手、策略编码冲突、人数或序号异常、非单冠军场次均为 0。event 全为 0。')
print('参赛次数分位数（最小、25%、中位、75%、最大）',np.percentile(m,[0,25,50,75,100]),'，平均',m.mean(),'。')
print('\n### 比赛规模与行动比例\n')
print('每场平均人数',n.mean(),'，中位数',np.median(n),'。行动指当期至少选一种操作。')
table('人数|场数|记录数|中期行动|后期行动|平均胜率',[(k,sum(n==k),sum(n[ci]==k),F((a[n[ci]==k]>0).mean()),F((b[n[ci]==k]>0).mean()),F(1/k)) for k in np.unique(n)])
print('### 分期选择与转移\n')
T=np.bincount(path,minlength=16).reshape(4,4)
check(np.array_equal(T,pd.crosstab(a,b).values),'交叉表不一致')
table('策略|中期次数|中期占比|后期次数|后期占比',[(v,T[i].sum(),F(T[i].sum()/N),T[:,i].sum(),F(T[:,i].sum()/N)) for i,v in enumerate(names)])
table('中期 / 后期|'+'|'.join(names),[[v]+[f'{k} ({F(k/T[i].sum())})' for k in T[i]] for i,v in enumerate(names)])
# 先按场汇总，再对场次整组重抽，保留同场依赖
seed=20261218
rng=np.random.default_rng(seed)
G=np.column_stack([np.bincount(ci,weights=z) for z in (a>0,(a>0)&(b>0),a==0,(a==0)&(b>0))])
def gap(g):
    u,v,y,z=g.T
    return v/u-z/y
boot=np.concatenate([gap(G[rng.integers(len(c),size=(100,len(c)))].sum(axis=1)) for _ in range(50)])
print('后期行动率差（中期行动组减未行动组，百分点）',round(100*gap(G.sum(0)),2),'，按场重抽 5000 次的 95% 百分位区间',np.round(np.percentile(boot,[2.5,97.5])*100,2),'。')
print('\n### 路径与夺冠\n')
wins=np.bincount(path[w==1],minlength=16)
base=np.bincount(path,weights=1/n[ci],minlength=16)
check(wins.sum()==len(c) and np.isclose(base.sum(),len(c),rtol=0,atol=1e-8),'胜场合计错误')
table('中期→后期|参赛|冠军|胜率|同场等机会胜率|差值（百分点）',[(names[i//4]+'→'+names[i%4],k,wins[i],F(wins[i]/k),F(base[i]/k),f'{100*(wins[i]-base[i])/k:+.2f}') for i,k in enumerate(T.ravel())])
# 无序记录对。计数使用 int64，避免逐行构造大矩阵
def pairs(z):
    return (z*(z-1)//2).sum()
def same(group,z,K):
    return pairs(np.bincount(group*K+z))
print('### 同场选手的策略相似度\n')
rows=[]
for label,z,K in [('中期',a,4),('后期',b,4),('路径',path,16)]:
    expected=0.
    for k in np.unique(n):
        vals=z[n[ci]==k]
        expected+=pairs(n[n==k])*pairs(np.bincount(vals))/(len(vals)*(len(vals)-1)/2)
    hit=same(ci,z,K)
    rows.append([label,hit,pairs(n),F(hit/pairs(n)),F(expected/pairs(n)),f'{100*(hit-expected)/pairs(n):+.3f}'])
table('比较|相同对数|总对数|实测|同规模随机配对|差值（百分点）',rows)
print('### 同一选手跨场表现\n')
print('零冠人数',sum(np.bincount(si,weights=w)==0),'，最高冠军数',int(np.bincount(si,weights=w).max()),'。')
# 固定每人的出场场次，场内同时打乱策略路径和结果的归属
def counts(idx):
    g=si[idx]
    return [same(g,a,4),same(g,b,4),same(g,path,16),pairs(np.bincount(g[w==1]))]
obs=counts(np.arange(N))
blocks=[np.flatnonzero(n==k)[:,None] for k in np.unique(n)]
blocks=[(np.cumsum(n)-n)[h]+np.arange(n[h[0,0]]) for h in blocks]
rng=np.random.default_rng(seed+1)
sim=[]
for _ in range(3000):
    idx=np.arange(N)
    for h in blocks:
        idx[h]=rng.permuted(h,axis=1)
    sim.append(counts(idx))
sim=np.asarray(sim)
print('同人跨场记录对共',pairs(m),'对。')
table('比较|实测对数|实测比例|置换平均比例|置换对数中间 95%|模拟均值标准误（对）',[(v,obs[i],F(obs[i]/pairs(m)),F(col.mean()/pairs(m)),str(np.percentile(col,[2.5,97.5],method='nearest').tolist()),round(col.std(ddof=1)/np.sqrt(len(col)),2)) for i,(v,col) in enumerate(zip(['中期相同','后期相同','路径相同','两场均胜'],sim.T))])
print('### 对行动率差的复核\n')
u,v,y,z=G.sum(0)
print(f'中期行动者后期行动 {v:.0f}/{u:.0f} = {F(v/u)}，未行动者 {z:.0f}/{y:.0f} = {F(z/y)}。')
H=np.column_stack([np.bincount(si,weights=q) for q in (a>0,(a>0)&(b>0),a==0,(a==0)&(b>0))])
rng=np.random.default_rng(seed+2)
boot2=np.concatenate([gap(H[rng.integers(len(s),size=(100,len(s)))].sum(axis=1)) for _ in range(50)])
print('按人重抽 5000 次的 95% 百分位区间（百分点）',np.round(np.percentile(boot2,[2.5,97.5])*100,2),'。')
# 独立核对置换索引与按人配对统计
check(np.array_equal(np.sort(idx),np.arange(N)) and np.array_equal(ci[idx],ci),'置换跨场')
for key,values in enumerate([a,b,path,w]):
    tmp=pd.DataFrame({'id':si,'value':values})
    if key==3:
        tmp=tmp[tmp.value==1]
    check(pairs(tmp.groupby(['id','value']).size().to_numpy())==obs[key],'配对计数不一致')
print('置换边界与按人分组交叉复核均通过。')
