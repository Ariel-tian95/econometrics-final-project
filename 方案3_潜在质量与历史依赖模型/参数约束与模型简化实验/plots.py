"""Comparison plots. A preview can be rendered in a separate folder."""
from spec import np,pd,OUT,ROOT,FLAGS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import argparse
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("--preview",type=Path)
preview=parser.parse_args().preview
dest=preview or ROOT/"figures"
dest.mkdir(exist_ok=True)
fonts={f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family":next(f for f in ["Microsoft YaHei","Noto Sans CJK SC","SimHei","SimSun"] if f in fonts),
                     "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#B8CAD5","text.color":"#132F48","font.size":10,
                     "axes.titleweight":"bold","axes.labelcolor":"#34526A","axes.titlepad":10})
blue,green,rust,gray="#224A73","#008473","#BB4A25","#7590A5"
def save(fig,key):
    fig.savefig(dest/(key+".png"),dpi=68 if preview else 180,bbox_inches="tight",pad_inches=.2)
    plt.close(fig)
def read(k):
    return pd.read_csv(OUT/(k+".csv"))
def group(n,size,title):
    fig,axs=plt.subplots(1,n,figsize=size,layout="constrained")
    fig.suptitle(title,weight="bold",fontsize=14,ha="left",x=.01)
    return fig,axs
def style(ax,keys,title):
    ax.set_title(title,loc="left")
    ax.set(yticks=range(len(keys)),yticklabels=keys,ylim=(len(keys)-.5,-.5))
    ax.grid(axis="x",alpha=.18)
    ax.axvline(0,color=gray,lw=.85)
def color(k):
    return green if k=="S3" else rust if k=="S5" else blue
s=read("summary").set_index("model")
p=read("paired").query("ref=='S0'").set_index("model")
fig,axs=group(3,(11,4),"拟合与验证   /   相对 S0 的变化，越低越好")
for j,key in enumerate(["AIC","BIC","joint"]):
    ax=axs[j]
    style(ax,list(s.index),["训练 AIC 差","训练 BIC 差","验证联合 NLL 差 × 1000（±1 SE）"][j])
    for i,k in enumerate(s.index):
        v=s.loc[k,key]-s.loc["S0",key]
        if j<2:
            ax.hlines(i,0,v,color=color(k),lw=2)
            ax.scatter(v,i,c=color(k),zorder=4)
            ax.annotate(f"{v:.2f}",(v,i),xytext=(8 if v>=0 else -8,0),textcoords="offset points",
                        va="center",ha="left" if v>=0 else "right",color=color(k))
        else:
            ax.errorbar(1000*v,i,xerr=0 if i==0 else 1000*p.loc[k,"joint_se"],fmt="o",color=color(k),capsize=4)
    if j==0: ax.set_xlim(-4.7,3)
    if j==1: ax.set_xlim(-31,6)
save(fig,"comparison")

params=read("parameters")
fig,axs=group(4,(12,4),"参数估计与 95% 区间   /   共享的增益在对应两列重复展示")
for ax,n,label in zip(axs,["history","mu_R","mu_V","mu_B"],["历史项 γ","重做 μR","精进 μV","都做 μB"]):
    style(ax,list(FLAGS),label)
    for i,k in enumerate(FLAGS):
        name="mu_RB" if "G" in FLAGS[k] and n in ("mu_R","mu_B") else n
        r=params.query("model==@k and name==@name").iloc[0]
        ax.errorbar(r.value,i,xerr=1.96*r.se,fmt="o",color=color(k),capsize=4)
    if n=="history": ax.set_xlim(.42,1.05)
save(fig,"intervals")

profile=read("slope_profile")
fig,axs=group(2,(10,3.9),"固定后期斜率并重估其余参数   /   重做和都做共享增益")
for ax in axs:
    ax.axvline(0,color=gray,lw=1,ls="--")
    ax.grid(alpha=.16)
    ax.set_xlabel("后期共同质量斜率 θ3")
axs[0].set_title("两倍训练对数似然损失（相对 S1）",loc="left")
axs[0].plot(profile.slope,profile.D,"o-",color=blue)
axs[1].set_title("其余参数随斜率的变化",loc="left")
for key,label,c in [("gamma","γ",blue),("mu_RB","μR = μB",green),("mu_V","μV",rust)]:
    axs[1].plot(profile.slope,profile[key],"o-",label=label,c=c)
axs[1].legend(frameon=False,loc="lower left",ncol=3)
save(fig,"tradeoff")

mat=read("matrices")
fig,axs=group(3,(12,4.4),"自由参数相关性   /   仅展示质量斜率、增益与历史项")
labels=dict(theta2_R="θ2R",theta2_V="θ2V",theta2_B="θ2B",theta2_shared="θ2",
            theta3_shared="θ3",mu_R="μR",mu_V="μV",mu_B="μB",mu_RB="μRB",history="γ")
for ax,k in zip(axs,["S0","S3","S5"]):
    sub=mat.query("model==@k").pivot(index="p",columns="q",values="corr")
    keys=[n for n in labels if n in sub]
    R=sub.loc[keys,keys].values
    im=ax.imshow(R,vmin=-1,vmax=1,cmap="RdBu_r")
    for (i,j),v in np.ndenumerate(R):
        ax.text(j,i,f"{v+0.0:.2f}" if abs(v)>.005 else "0.00",fontsize=7.5 if k=="S0" else 9,color="white" if abs(v)>.55 else "#142D41",ha="center",va="center")
    ticks=[labels[n] for n in keys]
    ax.set(xticks=range(len(keys)),yticks=range(len(keys)),xticklabels=ticks,yticklabels=ticks)
    ax.set_title(k,loc="left")
fig.colorbar(im,ax=axs,shrink=.74)
save(fig,"correlation")
