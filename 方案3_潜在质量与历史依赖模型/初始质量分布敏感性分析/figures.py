from common import np,pd,OUT,ROOT
from engine import DIST
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

dest = ROOT/"figures"
dest.mkdir(exist_ok=True)
fonts = {f.name for f in font_manager.fontManager.ttflist}
for font in ["Microsoft YaHei","Noto Sans CJK SC","SimHei","SimSun"]:
    if font in fonts:
        plt.rcParams["font.family"] = font
        break
plt.rcParams.update({"axes.unicode_minus":False,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.edgecolor":"#b5c5ce",
                     "font.size":11,"text.color":"#183147","xtick.color":"#38556b",
                     "ytick.color":"#38556b","axes.titleweight":"bold"})
labels = ["标准正态","Logistic","Student t (5)","Beta(2,5)","Beta(5,2)"]
colors = ["#183e66","#00877b","#bf540b","#7357ac","#b72d5e"]
s = pd.read_csv(OUT/"summary.csv")
def group(k):
    return s[s.k==k].set_index("dist").loc[list(DIST)]
a,b = group(14),group(13)
y = np.arange(5)

def save(fig,name):
    fig.savefig(dest/(name+".png"),dpi=180,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)

fig,ax = plt.subplots(figsize=(10,4.6))
x = np.linspace(-5,5,2501)
for d,l,c,style in zip(DIST.values(),labels,colors,["-","--","-.",":",(0,(5,1,1,1))]):
    ax.plot(x,d.pdf(x),label=l,color=c,lw=2.4,ls=style)
ax.set_title("初始质量的五种分布   /   均值 0，方差 1",loc="left",pad=15)
ax.set(xlim=(-5,5),ylim=(0,.54),xlabel="标准化初始质量",ylabel="概率密度")
ax.grid(axis="y",alpha=.2)
ax.legend(frameon=False,loc="upper right")
save(fig,"density")

fig,ax = plt.subplots(figsize=(10,4))
for i,r in enumerate(a.itertuples()):
    ax.errorbar(r.gamma,i,xerr=1.96*r.se,fmt="o",color=colors[i],lw=2.3,capsize=5,ms=7)
    ax.text(1.19,i,f"{r.gamma:.3f}   [{r.low:.3f}, {r.high:.3f}]",va="center")
ax.axvline(0,color="#899aa5",ls="--")
ax.set(yticks=y,yticklabels=labels,xlim=(-.03,1.72),ylim=(4.5,-.5),xticks=np.arange(0,1.21,.2))
ax.set_title("历史依赖系数 γ   /   点估计与 95% Wald 区间",loc="left",pad=16)
ax.grid(axis="x",alpha=.15)
save(fig,"gamma")

fig,axes = plt.subplots(2,2,figsize=(12,6.2))
for ax,col,title in zip(axes.flat,["joint","strategy","win","brier"],
                         ["联合 NLL / 场","两期策略 Log Loss / 人次","冠军 Log Loss / 场","冠军 Brier / 场"]):
    ax.hlines(y,a[col],b[col],color="#c7d3da",lw=2)
    for group_,color,marker,label in [(a,colors[1],"o","有 γ（14 参数）"),(b,colors[2],"D","无 γ（13 参数）")]:
        ax.scatter(group_[col],y,color=color,marker=marker,s=45,label=label,zorder=3)
    ax.set(yticks=y,yticklabels=labels,ylim=(4.6,-.6))
    ax.set_title(title,loc="left",fontsize=12,pad=7)
    ax.grid(axis="x",alpha=.17)
    ax.ticklabel_format(axis="x",useOffset=False,style="plain")
    ax.locator_params(axis="x",nbins=5)
fig.subplots_adjust(top=.82,wspace=.38,hspace=.5)
fig.suptitle("验证集 400 场    /    各项损失越低越好",x=.035,y=.97,ha="left",weight="bold")
fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper right",ncol=2,frameon=False,bbox_to_anchor=(.94,.99))
save(fig,"validation")
