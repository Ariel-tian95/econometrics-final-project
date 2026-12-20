from quality import np,pd,OUT,HERE,MODELS
from effects import changes
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

dest=HERE/"figures"
dest.mkdir(exist_ok=True)
fonts={f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family":next(f for f in ["Microsoft YaHei","Noto Sans CJK SC","SimHei","SimSun"] if f in fonts),
                     "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#B8CAD5","text.color":"#132F48","font.size":10,
                     "axes.titleweight":"bold","axes.labelcolor":"#34526A","axes.titlepad":10})
blue,green,rust,gray="#234B77","#008270","#C25129","#70839A"
def save(fig,key):
    fig.savefig(dest/(key+".png"),dpi=180,bbox_inches="tight",pad_inches=.18)
    plt.close(fig)
def read(key):
    return pd.read_csv(OUT/(key+".csv"))
def title(fig,s):
    fig.suptitle(s,weight="bold",fontsize=14,x=.02,y=1.05 if len(fig.axes)==4 else 1.13,ha="left")

s=read("summary").iloc[:4]
pair=read("paired").query("ref=='Q0'").iloc[:3]
fig,axs=plt.subplots(1,3,figsize=(11,3.3),layout="constrained")
title(fig,"训练集与验证集    /    相对 Q0 的差异")
for ax,col,t in zip(axs,["AIC","BIC","joint"],["训练 AIC 差","训练 BIC 差","验证联合 NLL 差（±1 SE）"]):
    d=(s[col]-s[col].iloc[0]).values
    ax.axvline(0,c=gray,lw=.8)
    ax.set_title(t,loc="left")
    for i,v in enumerate(d):
        ax.errorbar(v,i,xerr=None if col!="joint" or not i else pair.joint_se.iloc[i-1],
                    fmt="o",color=[blue,green,blue,green][i],capsize=4)
        if col!="joint":
            ax.text(v+d.max()*.06,i,f"{v:.2f}",va="center")
    ax.set(yticks=range(4),yticklabels=MODELS,ylim=(3.5,-.5))
    if col!="joint":
        ax.set_xlim(-d.max()*.08,d.max()*1.35)
    else:
        ax.ticklabel_format(style="sci",axis="x",scilimits=(-3,-3))
    ax.grid(axis="x",alpha=.15)
save(fig,"fit")

best=read("best").to_dict("records")
q=np.linspace(-2,2,161)
fig,axs=plt.subplots(1,2,figsize=(10,3.7),sharey=True,layout="constrained")
title(fig,"最终保留作品的预期质量变化    /    极大似然估计")
for ax,row,t in zip(axs,best,["Q0 与 Q2   保留最佳","Q1 与 Q3   直接覆盖"]):
    ax.set_title(t,loc="left")
    for action,l,c,marker,offset in zip(["R","V","B","none"],["重做","精进","都做","不行动"],[blue,green,rust,gray],["o","s","^","D"],[0,0,20,0]):
        v=[changes(row,z,action)["delta"] for z in q]
        ax.plot(q,v,label=l,color=c,lw=1.6,marker=marker,markevery=(offset,40),ms=4)
    ax.set(xlabel="当前质量 Q",ylim=(-.06,1.11),xticks=range(-2,3))
    ax.grid(alpha=.12)
    ax.legend(ncol=2,frameon=False,loc="lower center",bbox_to_anchor=(.5,.095))
axs[0].set_ylabel("期望增量")
save(fig,"gains")

fig,axs=plt.subplots(1,2,figsize=(10,3.8),sharey=True,layout="constrained")
title(fig,"重做后超过原作品的概率    /    实线为估计，虚线为区间下限情景")
for ax,key,t in zip(axs,["Q2","Q3"],["Q2   保留最佳","Q3   直接覆盖"]):
    rows=read(key+"_profile")
    low=read("rho_intervals").set_index("model").loc[key,"lower"]
    alt=rows.iloc[(rows.rho-low).abs().argmin()]
    opt=best[MODELS.index(key)]
    for row,style,c in [(opt,"-",blue),(alt,"--",rust)]:
        ax.plot(q,[changes(row,z,"R")["up"] for z in q],ls=style,color=c,lw=2.2,label=f"ρ = {row['rho']:.3f}")
    ax.set(xlabel="当前质量 Q",xticks=range(-2,3),ylim=(.48,1))
    ax.set_title(t,loc="left")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False,loc="lower left")
    ax.grid(alpha=.18)
save(fig,"success")

fig,axs=plt.subplots(1,2,figsize=(10.5,3.9),layout="constrained")
title(fig,"重做继承系数的剖面似然    /    纵轴为两倍总对数似然损失")
for ax,key in zip(axs,["Q2","Q3"]):
    p=read(key+"_profile")
    opt=p.groupby("rho").deviance.min()
    low=read("rho_intervals").set_index("model").loc[key,"lower"]
    ax.axvspan(low,1,color=green,alpha=.10)
    ax.axhline(3.84146,c=rust,ls="--",label="内部候选值的 95% 阈值")
    ax.plot(opt.index,opt.values,color=blue,lw=2,marker="o",ms=3,label="各点最佳解")
    if key=="Q2":
        bad=p[p.start=="ascending"]
        ax.scatter(bad.rho,bad.deviance,marker="x",color=gray,label="升序扫描")
    ax.set_title(f"{key}    95% 区间 [{low:.3f}, 1]",loc="left")
    ax.set(xlabel="重做继承系数 ρ",xlim=(-.02,1.02))
    ax.legend(frameon=True,framealpha=1,edgecolor="none",fontsize=8,loc="upper right" if key=="Q3" else "lower left",bbox_to_anchor=(1.,1.) if key=="Q3" else (0.,.00))
    ax.grid(alpha=.12)
save(fig,"profile")

mat=read("matrices")
fig,axs=plt.subplots(2,2,figsize=(10,8),layout="constrained")
title(fig,"关键参数估计的相关性    /    Q2、Q3 固定边界上的 ρ")
keys=["theta2_R","theta2_V","theta2_B","theta3_shared","mu_R","mu_V","mu_B","history"]
ticks=["θ2R","θ2V","θ2B","θ3","μR","μV","μB","γ"]
for ax,key in zip(axs.flat,MODELS):
    R=mat[mat.model==key].pivot(index="p",columns="q",values="corr").loc[keys,keys].values
    im=ax.imshow(R,vmin=-1,vmax=1,cmap="RdBu_r",aspect="auto")
    for (i,j),v in np.ndenumerate(R):
        ax.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=8,color="white" if abs(v)>.55 else "#142D41")
    ax.set(xticks=range(8),yticks=range(8),xticklabels=ticks,yticklabels=ticks)
    ax.set_title(key,loc="left")
fig.colorbar(im,ax=axs,shrink=.72)
save(fig,"correlations")
