from simulation import ROOT,OUT,MODELS,np,pd
from replicate import A
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

p=argparse.ArgumentParser()
p.add_argument("--preview",type=Path)
preview=p.parse_args().preview
dest=preview or ROOT/"figures"
dest.mkdir(exist_ok=True)
fonts={f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family":next(f for f in ["Microsoft YaHei","Noto Sans CJK SC","SimHei","SimSun"] if f in fonts),
                    "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,
                    "axes.edgecolor":"#B8CAD5","text.color":"#132F48","font.size":10,
                    "axes.titleweight":"bold","axes.titlepad":8,"axes.axisbelow":True})
blue,green,rust,gray="#233F67","#008374","#C34A27","#7793AD"
cn=["不行动","重做","精进","都做"]
def save(fig,key):
    fig.savefig(dest/(key+".png"),dpi=70 if preview else 180,bbox_inches="tight",pad_inches=.18)
    plt.close(fig)
def read(n):
    return pd.read_csv(OUT/(n+".csv"))
def title(fig,t):
    fig.suptitle(t,weight="bold",fontsize=14,ha="left",x=.01)
def row(n,size,t):
    fig,axs=plt.subplots(1,n,figsize=size,layout="constrained")
    title(fig,t)
    return fig,axs

rec=read("recovery_estimates")
fig,axs=row(3,(11,4.1),"S3 参数恢复   /   每点一次估计，橙色横线为真值")
for ax,k,t in zip(axs,["mu_RB","mu_V","history"],["重做和都做   μRB","精进   μV","历史项   γ"]):
    for i,sc in enumerate(["fitted","low"]):
        b=rec.query("parameter==@k and scenario==@sc")
        ax.scatter(i+np.linspace(-.18,.18,len(b)),b.estimate,s=12,c=blue if i==0 else green,alpha=.68)
        ax.hlines(b.truth.iloc[0],i-.27,i+.27,color=rust,lw=2)
    ax.set(xticks=[0,1],xticklabels=["基准","低增益"],xlim=(-.5,1.5))
    ax.set_title(t,loc="left")
    ax.grid(axis="y",alpha=.2)
save(fig,"recovery")

df=read("predictive").query("model=='S3'")
fig,axs=row(2,(10,4),"两阶段转移概率   /   行表示中期行动，列表示后期行动")
for ax,key,label in zip(axs,["observed","mean"],["验证集","S3 模拟均值"]):
    z=df.query("stat=='transition'")[key].values.reshape(4,4)
    ax.imshow(z,vmin=.16,vmax=.43,cmap="Blues",aspect="auto")
    for (i,j),v in np.ndenumerate(z):
        ax.text(j,i,f"{v:.1%}",ha="center",va="center",color="white" if v>.30 else blue,fontsize=12)
    ax.set(xticks=range(4),xticklabels=cn,yticks=range(4),yticklabels=cn)
    ax.set_title(label,loc="left")
save(fig,"transition")

fig,axs=row(2,(11,6),"S3 验证集复核   /   线为 95% 模拟区间，菱形为实际值")
for ax,stat,t in zip(axs,["share","win"],["两期策略占比","路径夺冠率（中期 → 后期）"]):
    b=df[df.stat==stat]
    labs=[("中期 · " if z.stage=="mid" else "后期 · ")+cn[A.index(z.group)] if stat=="share"
          else " → ".join(cn[A.index(x)] for x in z.group) for z in b.itertuples()]
    y=np.arange(len(b))
    ax.hlines(y,b.low,b.high,color=gray,lw=2)
    ax.scatter(b["mean"],y,c=blue,s=25,label="模拟均值")
    ax.scatter(b.observed,y,c=np.where(b.inside==1,green,rust),s=34,marker="D",zorder=3)
    ax.set(yticks=y,yticklabels=labs,ylim=(len(b)-.4,-.6))
    ax.set_title(t,loc="left")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x",alpha=.15)
    ax.legend(frameon=False,loc="upper right" if stat=="win" else "lower right")
save(fig,"paths")

fig,axes=plt.subplots(2,4,figsize=(12,5.9),layout="constrained",sharex=True,sharey=True)
title(fig,"相对夺冠优势   /   线为 S3 均值，阴影为 95% 模拟区间，点为实际值")
for stage,axs in zip(["mid","late"],axes):
    for a,ax,name in zip(A,axs,cn):
        b=df.query("stage==@stage and stat=='lift' and group==@a")
        x=b["size"].values
        ax.fill_between(x,b.low.values,b.high.values,color=gray,alpha=.22)
        ax.plot(x,b["mean"],color=blue,lw=2)
        ax.scatter(x,b.observed,c=np.where(b.inside==1,green,rust),s=24,zorder=4)
        ax.axhline(1,ls="--",c=gray,lw=1)
        ax.set_title(("中期" if stage=="mid" else "后期")+" · "+name,loc="left")
        ax.set_xticks(x)
        if stage=="late": ax.set_xlabel("每场人数")
    axs[0].set_ylabel("胜率 / 随机胜率")
save(fig,"lift")

fig,axs=row(2,(11,4.7),"单人替换行动   /   相对同阶段不行动的夺冠概率变化及 95% 参数区间")
ci=read("replacement_ci")
for ax,stage,t in zip(axs,["mid_response","late"],["替换中期，后期重新选择","替换后期，中期保持不变"]):
    for j,a in enumerate(A[1:]):
        z=ci.query("stage==@stage and action==@a").set_index("model").loc[MODELS]
        ax.errorbar(100*z.integral,np.arange(4)+(j-1)*.20,xerr=196*z.parameter_se,fmt=["o","s","^"][j],
                    c=[blue,green,rust][j],label=cn[j+1],capsize=3,ms=5)
    ax.set(yticks=range(4),yticklabels=MODELS,ylim=(3.9,-.5),xlabel="百分点",xlim=(-.25,23))
    ax.axvline(0,c=gray)
    ax.grid(axis="x",alpha=.18)
    ax.set_title(t,loc="left")
    ax.legend(frameon=False,loc="lower center",ncol=3)
save(fig,"replacement")
