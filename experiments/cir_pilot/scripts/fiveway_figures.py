"""Render the controlled five-candidate examples and the paired Qwen depth intervention."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/fiveway_replacement_20261125"
OUT=ROOT/"results/实物替换五选一_20261125"
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"savefig.facecolor":"white"})
COLORS=("#136e67","#c77042","#435a9c")
WORDS={"banana":"香蕉","orange":"橙子","book":"书","cell phone":"手机","toothbrush":"牙刷","spoon":"勺子",
       "dog":"狗","cat":"猫","cup":"杯子","bottle":"瓶子","cow":"牛","horse":"马","bicycle":"自行车","motorcycle":"摩托车",
       "laptop":"笔记本电脑","keyboard":"键盘","sandwich":"三明治","pizza":"披萨","bird":"鸟","giraffe":"长颈鹿",
       "suitcase":"行李箱","backpack":"双肩包","clock":"钟","vase":"花瓶","truck":"货车","car":"汽车","elephant":"大象",
       "zebra":"斑马","teddy bear":"玩具熊"}


def read(path):
    return json.loads(path.read_bytes())


def case_figure():
    rows=read(DATA/"queries.json")
    answers=read(DATA/"answers.json")
    pred=read(OUT/"predictions.json")["rows"]
    details=read(OUT/"paired_outcomes.json")
    plans={p["scene"]:p for kind in ("generated","composite") for p in read(DATA/f"{kind}_pool.json")}
    pool=[]
    for r in rows:
        if r["source"] not in ("generated","composite"):
            continue
        result=details[r["source"]+"/explicit"]["query_results"][r["qid"]]
        pool.append((r, result["qwen"]["top"],result["joint"]["top"]))
    selected=[]
    for check,title in ((lambda old,new:old not in ("gold","tie") and new=="gold","局部核验纠正了首选"),
                        (lambda old,new:old=="gold" and new!="gold","局部核验使首选退化"),
                        (lambda old,new:new!="gold","局部核验后仍选错"),
                        (lambda old,new:old==new=="gold","两种核验都选对")):
        hit=next((r for r,old,new in pool if check(old,new) and r["scene"] not in {x[0]["scene"] for x in selected}),None)
        if hit:
            selected.append((hit,title))
        if len(selected)==2:
            break
    figure=plt.figure(figsize=(13.5,3.25*len(selected)+.8))
    grid=figure.add_gridspec(2*len(selected),6,height_ratios=[val for _ in selected for val in (.15,1)],
                             left=.025,right=.98,top=.92,bottom=.09,hspace=.27,wspace=.12)
    for group,(r,title) in enumerate(selected):
        q=r["qid"]
        p=plans[r["scene"]]
        a=answers[q]
        side=(("左边","右边") if p["axis"]=="horizontal" else ("上方","下方"))[a["side"]]
        source="生成场景" if r["source"]=="generated" else "实拍素材合成"
        label=figure.add_subplot(grid[2*group,:])
        label.axis("off")
        label.text(0,.6,f'{title}    ·    把{side}的{WORDS[p["old"]]}换成{WORDS[p["new"]]}',fontsize=15,
                   fontweight="bold",va="center",color="#1e3538")
        label.text(1,.6,f'{source}    {r["scene"]}',fontsize=11,ha="right",va="center",color="#526567")
        roles=("reference","gold","wrong_side","addition","wrong_noun","both_wrong")
        captions=("参考图","正确替换","换错位置","只添加","位置对、物体错","位置和物体都错")
        for j,(role,caption) in enumerate(zip(roles,captions,strict=True)):
            ax=figure.add_subplot(grid[2*group+1,j])
            name=r["reference"] if j==0 else a[role]
            folder="generated" if r["source"]=="generated" else "composites"
            with Image.open(DATA/folder/name) as pic:
                ax.imshow(pic.convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(caption,fontsize=11,color="#35494b",pad=5)
            if j:
                ix=r["candidates"].index(name)
                ranks=[]
                for m in ("qwen","joint"):
                    vals=pred[q]["scores"][m]
                    pos=1+sum(v>vals[ix]+1e-9 for v in vals)
                    tie=sum(abs(v-vals[ix])<=1e-9 for v in vals)>1
                    ranks.append(f'{"并" if tie else ""}{pos}')
                ax.set_xlabel(f'原核验 {ranks[0]}   局部 {ranks[1]}',fontsize=10,
                              color=COLORS[0] if ranks[1]=="1" else "#526062",labelpad=4)
            for sp in ax.spines.values():
                sp.set_color(COLORS[0] if j==1 else "#d8dddd")
                sp.set_linewidth(2 if j==1 else .7)
    figure.text(.025,.026,"图下数字为五张候选中的名次。每组的两个问题使用相同候选。展示按错误类型排列，模型输入顺序按场景打乱。",fontsize=10,color="#536568")
    figure.savefig(OUT/"五选一原图对照.png",dpi=165,bbox_inches="tight",pad_inches=.16)
    plt.close(figure)


def depth_figure():
    groups=read(OUT/"direction_states.json")["groups"]
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    left,right=axes
    g=groups["composite"]
    for role,label,c in zip(("wrong_side","addition","wrong_noun"),("换错位置","只添加","位置对、物体错"),COLORS,strict=True):
        left.plot(range(1,29),[v["wins"][role] for v in g["readouts"]],label=label,color=c,linewidth=2)
    left.set(title="正确候选在第几层开始得分更高？",xlabel="Qwen 语言解码块",ylabel="正确候选严格胜出的题数（共 28 题）",
             xlim=(1,28),ylim=(-.6,28.8),xticks=[1,4,8,12,16,20,24,28],yticks=[0,7,14,21,28])
    left.legend(loc="best",fontsize=9,frameon=False)
    for source,label,c in (("composite","实拍素材合成",COLORS[0]),("generated","生成场景",COLORS[1])):
        rec=groups[source]["interventions"]
        rates=[]
        for k in (8,16,24,28):
            v=rec[str(k)]
            total=v["closer_to_donor"]+v["closer_to_recipient"]+v["equidistant"]
            rates.append(100*v["closer_to_donor"]/total if total else float("nan"))
        right.plot((8,16,24,28),rates,"o-",label=label,color=c,linewidth=2)
    right.set(title="换入相反指令的状态，最终打分跟不跟？",xlabel="交换最后一个提问位置状态的解码块",ylabel="最终分数更接近相反指令的输入比例（%）",
              xlim=(7,29),ylim=(-4,104),xticks=[8,16,24,28],yticks=[0,25,50,75,100])
    right.legend(loc="best",fontsize=9,frameon=False)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        ax.title.set_fontsize(13)
    fig.subplots_adjust(left=.077,right=.97,top=.88,bottom=.25,wspace=.32)
    fig.text(.077,.065,"左图用同一个最终输出头读取各层，相等不计胜。右图只含两个位置相反的候选，排除两条指令原本同分的输入。\n第 28 块直接连接输出头，交换后复现另一条指令的分数，用于核对实验实现。",fontsize=10,color="#536568")
    fig.savefig(OUT/"方向信号逐层.png",dpi=175,bbox_inches="tight",pad_inches=.18)
    plt.close(fig)


if __name__=="__main__":
    {"cases":case_figure,"depth":depth_figure}[sys.argv[1]]()
