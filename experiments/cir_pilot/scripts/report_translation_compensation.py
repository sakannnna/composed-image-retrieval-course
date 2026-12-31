"""Report the prespecified translation-compensation experiment from its saved rankings."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from evaluate_translation_compensation import DEST, read


def fmt_percent(k,n):
    return f"{100*k/n:.1f}%" if n else "—"


def report():
    sets={name:read(DEST/f"{name}.json") for name in ("dev","holdout")}
    for key,size in (("dev",96),("holdout",413)):
        assert sets[key]["n"]==size
        for stage,summary in sets[key]["levels"].items():
            assert summary["gains"]-summary["losses"]==summary["r1"][1]-summary["r1"][0]
            assert summary["candidate_occurrences"]["observations"]==10*size
            assert summary["unique_candidate_pairs"]["observations"]==sets[key]["unique_image_pairs"]
    h=sets["holdout"]
    lines=["# 能否从图像自己估计错位，再计算改动位置？","",
        "参考图与候选图即使来自同一背景，轻微平移也会让无关边缘进入差异图。我们保持原视觉模型与方位规则，增加一个可拒绝的平移估计步骤。同一查询的十张候选、原模型分数和全部排序条件与此前压力实验一致。",
        "", "## 首位命中","",
        "| 查询集 | 两轴偏移 | 未补偿 | 补偿后 | 新命中 / 新退化 | 配对差值（百分点）与 95% 区间 |",
        "|---|---:|---:|---:|---:|---:|"]
    for split,label in (("dev","开发"),("holdout","留出")):
        stats=sets[split]
        for level,s in stats["levels"].items():
            a,b=s["r1"];di=s["interval"];l,u=di["paired_cluster_bootstrap_95_percentile_interval"]
            lines.append(f"| {label} {stats['n']} 条 | {level}% | {a}/{stats['n']}（{fmt_percent(a,stats['n'])}） | {b}/{stats['n']}（{fmt_percent(b,stats['n'])}） | {s['gains']} / {s['losses']} | {di['difference_percentage_points']:+.2f} [{l:+.2f}, {u:+.2f}] |")
    lines.extend(["","原始双图核验在开发、留出的方位查询中分别首位命中 27/96 和 130/413。上表比较在同一固定几何规则上有、无这项补偿；对每个留出查询均核对了未补偿时的 0%、2%、5% 名次，复现前轮结果。描述区间基于 74 个留出来源家族的 10,000 次成对重采样。","",
                  "可以进一步跟踪原本命中、因人工错位而失去首位的同一批查询。"])
    for level in ("2","5"):
        lost=[r["ranks"] for r in h["rows"] if r["ranks"]["0"]["untreated"]==1 and r["ranks"][level]["untreated"]!=1]
        repaired=sum(r[level]["corrected"]==1 for r in lost)
        lines.append(f"- {level}% 错位损失的 {len(lost)} 条中，自动估计平移后有 {repaired} 条重新排对首位，修复比例 {fmt_percent(repaired,len(lost))}。")
    lines.extend(["","## 接受了多少次位移估计？","",
        f"留出集共有 {h['unique_image_pairs']:,} 个不同的参考图–候选图组合，重复用于 4,130 个逐候选判断。下表按不同组合计数；最后一列按 413 条查询计数。",
        "","| 两轴偏移 | 已应用非零位移 | 两轴都精确还原注入位移 | 两轴误差均不超过 1 像素 | 至少一张候选应用补偿的查询 |",
        "|---:|---:|---:|---:|---:|"])
    for level,s in h["levels"].items():
        d=s["unique_candidate_pairs"];accepted=d.get("accepted",0);n=d["observations"]
        ex=d.get("accepted_exact",0);near=d.get("accepted_within_one_px",0)
        exact_display=f"{ex}/{accepted}（{fmt_percent(ex,accepted)}）" if accepted else "无非零估计"
        near_display=f"{near}/{accepted}（{fmt_percent(near,accepted)}）" if accepted else "无非零估计"
        lines.append(f"| {level}% | {accepted}/{n}（{fmt_percent(accepted,n)}） | {exact_display} | {near_display} | {s['query_coverage']}/413 |")
    lines+=["", "位移恢复比例的分母是接受的非零估计。如果输入本来含有视角或构图差异，估计会受到原有差异的影响；注入位移只代表人工施加的扰动。针对未接受的候选沿用原几何分数。",
        "", "## 估计步骤与实验边界","",
        "1. 用 128×128 的灰度图估计相位相关峰值。峰值不突出、估计过大或峰值为零时，沿用原几何分数。",
        "2. 在初始估计附近验证整数像素位移。只在共同内部区域比较匹配误差，并截断很大的灰度差，降低局部编辑对背景对齐的影响。要求平均误差至少下降 2 个灰度级、相对下降至少 25%，且新误差不超过 12，才应用补偿。",
        "3. 对校准后的共同可见区域计算变化重心。缺失区域不补边，也不参与差异。重心映回原候选坐标的约定与未补偿支路相同。预测函数只接收两张可见图像，标签、文件名、注入位移及档位仅在模拟和评估环节使用。",
        "",f"先通过 5 个已知位移的合成编辑例及 2 个拒绝对照，固定参数后依次完整运行开发与留出。开发耗时 {sets['dev']['wall_seconds']/60:.1f} 分钟，留出耗时 {h['wall_seconds']/60:.1f} 分钟，均为 CPU 端。以往已经观察过这批留出查询。本实验只向几何支路注入平移，未扰动视觉模型分数；真实视角、缩放与非刚性变形仍需独立评价。",
        "","[检索结果图](对齐补偿_首位命中.png) · [长颈鹿与猴子的实际差异图](真实样例_错位与补偿.png) · [固定方案](固定方案.json) · [合成测试](合成对照.json) · [开发逐查询名次](dev.json) · [留出逐查询名次](holdout.json) · [实验代码](../../scripts/evaluate_translation_compensation.py)"]
    (DEST/"对齐补偿结果.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    font=Path("C:/Windows/Fonts/msyh.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(str(font));plt.rcParams["font.family"]=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams["axes.unicode_minus"]=False
    fig,ax=plt.subplots(figsize=(9.4,5.1));fig.subplots_adjust(left=.12,right=.82,bottom=.21,top=.77)
    fig.patch.set_facecolor("#faf9f6");ax.set_facecolor("#faf9f6")
    fig.text(.075,.91,"参考图与候选图错开后，能找回多少正确结果？",fontsize=18,weight="bold",color="#1f3533")
    fig.text(.078,.84,"MA-CIR 留出集 413 条方位查询 · 每条查询保持相同模型分数与十张候选",fontsize=10.5,color="#4d6560")
    for idx,col,label,sty in ((0,"#a26148","未补偿","--"),(1,"#167467","像素估计补偿","-")):
        x=[0,2,5];y=[h["levels"][str(k)]["r1"][idx] for k in x]
        ax.plot(x,y,sty,marker="o",markersize=7,color=col,lw=2.4,label=label)
        for xv,yv in zip(x,y):
            if xv==0 and idx==0 and abs(h["levels"]["0"]["r1"][0]-h["levels"]["0"]["r1"][1])<4:
                continue
            ax.annotate(str(yv),(xv,yv),xytext=(0,9 if idx else -16),textcoords="offset points",ha="center",color=col,weight="bold",fontsize=10)
    ax.axhline(130,color="#6d8180",lw=1,ls=":");ax.text(5.08,130,"原双图核验 130",va="center",fontsize=10,color="#536c68")
    ax.set_ylim(118,max(244,max(v["r1"][1] for v in h["levels"].values())+15));ax.set_xlim(-.25,5.04)
    ax.set_xticks([0,2,5],["0%","2%","5%"]);ax.set_xlabel("按图宽和图高同时平移",fontsize=10.5);ax.set_ylabel("首位命中的查询数",fontsize=10.5)
    ax.grid(axis="y",color="#dde4de",alpha=.7);ax.spines[["top","right"]].set_visible(False);ax.spines[["bottom","left"]].set_color("#b8c7c1")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,-.37),ncol=2,frameon=False)
    fig.savefig(DEST/"对齐补偿_首位命中.png",dpi=140,facecolor=fig.get_facecolor());plt.close(fig)


if __name__=="__main__":
    report()
