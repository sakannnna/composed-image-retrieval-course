"""Render source/variant examples and reproducibly select a real gain and loss."""
import argparse
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/natural_synthetic_20261125"
FASHION = ROOT / "data/fashioniq_dress_val"
OUT = ROOT / "results/合成训练对照_20261125"


def read(path):
    return json.loads(path.read_bytes())


def photo(ax, path):
    with Image.open(path) as im:
        ax.imshow(im.convert("RGB"))
    ax.set_axis_off()


def training_figure():
    cases = [(244681, "停车计时器旁的车", "红车，引擎盖两条白纹", "红车，引擎盖纯红"),
             (370993, "草地上的长颈鹿", "同一草地上有两只长颈鹿", "同一草地上有一只斑马"),
             (518739, "客厅中的壁炉", "木柴正在燃烧", "木柴未点燃")]
    fig, axes = plt.subplots(3, 3, figsize=(10, 8.1))
    fig.subplots_adjust(left=.03, right=.97, bottom=.04, top=.88, wspace=.08, hspace=.22)
    fig.suptitle("同一张图库原图，两条修改指令", y=.976, weight="bold", fontsize=20)
    for col, title in enumerate(("图库参考图", "生成候选一", "生成候选二")):
        fig.text(.18 + .32*col, .914, title, ha="center", fontsize=13, color="#365164")
    for i, (family, ref, a, b) in enumerate(cases):
        paths = [DATA/"references"/f"{family}.jpg", DATA/"edits"/f"{family}_a.png", DATA/"edits"/f"{family}_b.png"]
        for ax, path, caption in zip(axes[i], paths, (ref, a, b)):
            photo(ax, path)
            ax.text(.5, -.04, caption, transform=ax.transAxes, ha="center", va="top", fontsize=10.5)
    fig.savefig(OUT / "生成训练例图.png", dpi=165, facecolor="white")
    plt.close(fig)


def real_cases():
    seeds = read(OUT/"protocol.json")["training"]["seeds"]
    order = read(OUT/"query_order.json")["fashion"]
    rows = read(FASHION/"cap.dress.val.json")
    ranks = {arm: [read(OUT/str(s)/f"fashion_{arm}.json")["ranks"] for s in seeds] for arm in "AB"}
    cases = []
    for gained, name in [(True,"进入前十"), (False,"跌出前十")]:
        for ix in sorted(range(len(order)), key=lambda i: order[i]):
            a, b = [[v[ix] for v in ranks[arm]] for arm in "AB"]
            if all((y <= 10) == gained and (x <= 10) != gained for x,y in zip(a,b)):
                cases.append((name, order[ix], a, b))
                break
    if not cases:
        return
    fig = plt.figure(figsize=(10.5, 1.4 + 2.9*len(cases)))
    grid = fig.add_gridspec(len(cases),3,width_ratios=(1,1,1.8), left=.04,right=.98,
                            bottom=.07,top=.83,wspace=.16,hspace=.35)
    fig.suptitle("加入生成训练图后，哪些真实商品的名次跨过了前十？", y=.97, fontsize=17, weight="bold")
    for cx, name in enumerate(("参考商品","标注的目标商品","真实查询与目标名次")):
        fig.text([.15,.41,.73][cx], .866, name, ha="center", color="#365164", fontsize=11.5)
    for i, (name, ix, a, b) in enumerate(cases):
        row = rows[ix]
        for j, asin in enumerate([row["candidate"], row["target"]]):
            photo(fig.add_subplot(grid[i,j]), FASHION/"images"/f"{asin}.jpg")
        axis = fig.add_subplot(grid[i,2])
        axis.set_axis_off()
        axis.text(0,.97,f"{name}  ·  官方序号 {ix}", va="top",fontsize=13.5,weight="bold")
        captions = "\n".join(textwrap.fill(c.strip(), 44) for c in row["captions"])
        axis.text(0,.75,captions, va="top", fontsize=10.5, linespacing=1.35)
        axis.text(0,.23,"复用旧题    " + "  /  ".join(map(str,a)) +
                  "\n加入生成图   " + "  /  ".join(map(str,b)), va="top", fontsize=11, linespacing=1.5)
    fig.text(.04,.02,"每类取三个种子方向一致且官方序号最小的一题。每行三个名次按固定种子顺序排列，名次越小越好。",fontsize=8.5)
    fig.savefig(OUT/"真实商品名次对照.png",dpi=165,facecolor="white")
    plt.close(fig)
    (OUT/"illustrated_queries.json").write_text(json.dumps([{"change":n,"official_index":q,"A":a,"B":b}
        for n,q,a,b in cases], ensure_ascii=False,indent=2)+"\n", encoding="utf-8")


def binding_figure():
    folder = OUT/"交叉小样"
    d = read(folder/"diagnostic.json")
    rows = d["queries"][:2]
    choices = rows[0]["choices"]
    selected = []
    for i,r in enumerate(rows):
        assert r["choices"] == choices and r["group"] == "image_0"
        model_choices = {r["correct"] if v["margins"][i]>0 else 1-r["correct"] for v in d["runs"].values()}
        assert len(model_choices) == 1 and all(v["margins"][i] != 0 for v in d["runs"].values())
        selected.append("甲乙"[model_choices.pop()])
    fig, axes = plt.subplots(1,4,figsize=(10.4,4.2))
    fig.subplots_adjust(left=.04,right=.96,top=.77,bottom=.25,wspace=.1)
    fig.suptitle("两次都问“把红杯换成青苹果，蓝杯留在原处”",y=.96,fontsize=17,weight="bold")
    for ax,n,label in zip(axes, [r["reference"] for r in rows]+choices, ("参考一","参考二","共用候选甲","共用候选乙")):
        photo(ax,folder/(n+".png"))
        ax.set_title(label,fontsize=12,color="#365164",pad=6)
    for i in range(2):
        gold="甲乙"[rows[i]["correct"]]
        fig.text(.28+.45*i,.14,f"参考{'一二'[i]}     正确答案 {gold}     模型选择 {selected[i]}",
                 ha="center",fontsize=13,weight="bold")
    fig.text(.5,.036,"原版 LinCIR 和六份微调权重在这两问中作出相同选择。",ha="center",fontsize=10)
    fig.savefig(folder/"杯子交换位置对照.png",dpi=165,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=("training","real","binding"))
    which = parser.parse_args().figure
    plt.rcParams["font.family"] = "Microsoft YaHei"
    {"training":training_figure, "real":real_cases, "binding":binding_figure}[which]()
