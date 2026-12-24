"""Figure 2 : exactitude par version (moyenne des 3 SLM, et 7B), Direct / CoT / Decomp. Usage : python make_fig2.py merged.jsonl out.pdf"""
import json, sys, collections
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
SL=["qwen2.5-1.5b","qwen2.5-3b","phi3.5-mini"]; L=["en","tn_ar","tunizi","cs"]; LN=["EN","TN-Arab","Tunizi","TN-FR"]
C=[("closed","Closed-book"),("direct","Direct"),("cot","CoT"),("decomp","Decomp.")]
def acc(models,c,l):
    v=[r["label"]=="correct" for r in rows if r["model"] in models and r["condition"]==c and r["lang"]==l]
    return 100*sum(v)/len(v) if v else float("nan")
cols=["#c9c9c9","#4c72b0","#8fa9d4","#dd8452"]
fig,axs=plt.subplots(1,2,figsize=(6.4,2.3),sharey=True)
for ax,(models,title) in zip(axs,[(SL,"Three SLMs (mean)"),(["qwen2.5-7b"],"Qwen2.5-7B (4-bit)")]):
    w=0.2
    for j,((c,cn),col) in enumerate(zip(C,cols)):
        ys=[acc(models,c,l) for l in L]
        ax.bar([i+(j-1.5)*w for i in range(4)],ys,w,label=cn,color=col,edgecolor="none")
    ax.set_xticks(range(4)); ax.set_xticklabels(LN,fontsize=8); ax.set_title(title,fontsize=9)
    ax.tick_params(axis="y",labelsize=8); ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",lw=0.4,alpha=0.5); ax.set_axisbelow(True)
axs[0].set_ylabel("Accuracy (%)",fontsize=8)
axs[1].legend(fontsize=7,frameon=False,loc="upper right")
plt.tight_layout(); plt.savefig(sys.argv[2],bbox_inches="tight")
print("ok")
