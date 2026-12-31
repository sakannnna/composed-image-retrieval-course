"""Presentation figures with the actual candidates and saved ranks."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from PIL import Image

from score_directional_change import OUT, OLD, DATA, RESULTS, read


FONT = Path("C:/Windows/Fonts/msyh.ttc")
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
INK = "#183238"
MUTED = "#455d61"
TEAL = "#087363"
PAPER = "#f8f7f3"
RED = "#9a4c36"


def text(fig, x, y, value, size=16, color=INK, **kwargs):
    fig.text(x, y, value, fontsize=size, color=color, va="center", **kwargs)


def canvas(title, subtitle):
    fig = plt.figure(figsize=(14, 7.875), facecolor=PAPER)
    text(fig, 0.055, 0.905, title, 34, weight="bold")
    text(fig, 0.057, 0.813, subtitle, 17, MUTED)
    return fig


def photo(fig, left, filename, label):
    width, bottom, height = .273, .319, .403
    text(fig, left, .754, label, 16, weight="bold")
    fig.add_artist(Rectangle((left, bottom), width, height, transform=fig.transFigure,
                             facecolor="#e9eae4", edgecolor="none", zorder=0))
    ax = fig.add_axes([left, bottom, width, height], zorder=1)
    with Image.open(DATA / filename) as image:
        ax.imshow(image.convert("RGB"), interpolation="antialiased")
    ax.set_axis_off()


def caption(fig, left, title, detail, color):
    text(fig, left, .228, title, 19, color, weight="bold")
    text(fig, left, .166, detail, 14)


def save_figure(fig, filename):
    fig.savefig(OUT / filename, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def case_figures():
    geo = {r["qid"]:r for r in read(OUT / "directional_holdout.json")["rows"]}
    pair = next(r for r in read(RESULTS / "去参考图50对_20261118/paired_model_results.json")["pairs"] if r["pair_id"]=="P016")
    human = read(RESULTS / "去参考图50对_20261118/human_review_results.json")["pairs"]
    assert next(r for r in human if r["pair_id"] == "P016")["category"] == "clear_agrees_with_official"
    decisions = {}
    for mode in ("original", "position"):
        winners = []
        for q in pair["query_ids"]:
            choices = {c["image"]:c[mode] for c in geo[q]["top10_scores_when_active"]}
            winners.append(max(pair["targets"], key=choices.get))
        decisions[mode] = winners
    assert decisions["original"] == [pair["targets"][1]] * 2 and decisions["position"] == pair["targets"]
    fig = canvas("指令从「左边」换成「右边」，结果会变吗？", "两条指令都要求把一只鸟换成电视。两位组员独立看图，对两条指令都选中了数据集指定的图片。")
    for left, name, label in zip((.055,.363,.671), [pair["reference_image"], *pair["targets"]], ("参考图","候选 A","候选 B")):
        photo(fig, left, name, label)
    caption(fig, .055, "原双图核验", "两句都选 B，左边那句选错。", MUTED)
    caption(fig, .520, "加入变化方位后", "左边选 A，右边选 B。", TEAL)
    text(fig, .055, .068, "MA-CIR 留出 · 人工复核 P016 · 这里只比较两张候选。完整候选排序中，左指令的目标从第 3 升至第 1，右指令仍排第 2。", 12, MUTED)
    save_figure(fig, "答辩案例_左右换电视.png")

    q = next(r for r in read(OLD / "baselines/macir_heldout/lincir_rankings.json") if r["query_id"] == 647)
    result = geo[q["query_id"]]
    assert result["ranks"]["original"] == 1 and result["ranks"]["position"] == 3
    top = max(result["top10_scores_when_active"], key=lambda c:c["position"])
    fig = canvas("右侧确实变了，为什么还是选错？", "原指令为“Clear the right fruit”，要求移除右边的水果。两张候选的变化都在画面右侧。")
    for left, name, label in zip((.055,.363,.671), (q["reference_image"], q["target_image"], top["image"]),
                                 ("参考图","原核验首位 · 标注目标","加入方位后的首位")):
        photo(fig, left, name, label)
    caption(fig, .055, "原核验选对", "标注目标移除了右边的菠萝。", TEAL)
    caption(fig, .520, "加方位后选错", "右侧新添的菠萝更靠边，标注目标退到第 3。", RED)
    note = "MA-CIR 留出 · 查询 647 · 这是 11 条首位误伤之一。判断“改了哪里”之后，仍要核验执行的是增加、移除，还是替换。"
    if (OUT/"edge_holdout.json").is_file():
        row=next(r for r in read(OUT/"edge_holdout.json")["rows"] if r["qid"]==647)
        assert row["ranks"]["edge"]==1
        note = "MA-CIR 留出 · 查询 647 · 加入轮廓增减项后，被移除菠萝的目标图重新升到第一。该补充实验由这类失误启发。"
    text(fig, .055, .068, note, 12, MUTED)
    save_figure(fig, "答辩反例_右侧菠萝.png")


def plot_heldout():
    scores = read(OUT / "directional_holdout.json")["summary"]
    ablation = read(OUT / "方位子集_单独位置与融合.json")["holdout"]
    section, total = scores["directional"], scores["whole"]
    fig = canvas("方位线索能把正确图片排到第一吗？", "在已观察的 MA-CIR 留出集上，先固定候选与规则，再逐条比较。同一批 413 条方位查询使用相同分母。")
    left, width = .277, .423
    methods = [("反向加分",section["methods"]["reverse"]["R@1"]["hits"],"#ad7465"),
               ("原双图核验",section["methods"]["original"]["R@1"]["hits"],"#7b9191"),
               ("只用变化方位",ablation["counts"]["geometry_only"]["R@1"],"#488b81"),
               ("原核验＋变化方位",section["methods"]["position"]["R@1"]["hits"],TEAL)]
    n = section["n"]
    for i,(label,count,col) in enumerate(methods):
        y = .677-i*.090
        text(fig, .253, y, label, 17, ha="right")
        fig.add_artist(Rectangle((left,y-.021),width,.041, transform=fig.transFigure, facecolor="#e4e9e4", edgecolor="none"))
        fig.add_artist(Rectangle((left,y-.021),width*count/n,.041, transform=fig.transFigure, facecolor=col, edgecolor="none"))
        text(fig, .728, y, f"{count/n*100:.1f}%　（{count} / {n}）", 17, col, weight="bold")
    text(fig, .055, .233, f"完整 {total['n']:,} 条查询     {total['methods']['original']['R@1']['hits']/total['n']:.2%} → {total['methods']['position']['R@1']['hits']/total['n']:.2%}", 22, TEAL, weight="bold")
    text(fig, .055, .154, "118 条原来选错、加入后选对，11 条反过来。未匹配到单一方位的查询沿用原排序。", 16)
    text(fig, .055, .065, "首位命中率 R@1 · 变化方位来自参考图与候选的像素差异 · 仅对原初检前十重排 · 已有留出集，未做新的盲测", 12, MUTED)
    save_figure(fig, "答辩结果_方位规则留出.png")


def plot_factorial():
    ablations=read(OUT/"两项线索_完整消融.json")
    fig=canvas("位置信息与操作信息各贡献了多少？","每次从相同的双图核验分数出发，在原检索前十中重排。表中为标注目标排在第一名的查询比例。")
    columns=[(.054,"方法"),(.49,"开发集 292 条"),(.721,"留出集 1,621 条")]
    for x,label in columns:
        text(fig,x,.705,label,17,MUTED,weight="bold")
    labels={"original":"原双图核验","direction_only":"加变化位置","operation_only":"加轮廓增减","both":"同时加入两项"}
    for i,(method,label) in enumerate(labels.items()):
        y=.609-i*.101
        if method=="both":
            fig.add_artist(Rectangle((.04,y-.039),.91,.081,transform=fig.transFigure, facecolor="#e0ece7",edgecolor="none"))
        color=TEAL if method=="both" else INK
        text(fig,.055,y,label,19,color,weight="bold" if method=="both" else "normal")
        for x,split in ((.49,"dev"),(.721,"holdout")):
            total=ablations[split]["n"];n=ablations[split]["counts"][method]["R@1"]
            text(fig,x,y,f"{100*n/total:.2f}%  ·  {n} 条",16,color)
    text(fig,.055,.16,"位置项衡量变化偏向哪一侧；操作项用局部轮廓变多或变少近似添加与移除。两项均按指令触发。",15)
    text(fig,.055,.076,"MA-CIR · 两组无重复来源家族 · 使用既有留出集 · 操作项由查看方位误伤后提出 · 两项均复用原模型分数，无新增模型推理",11.5,MUTED)
    save_figure(fig,"答辩结果_两项线索消融.png")


if __name__ == "__main__":
    case_figures()
    plot_heldout()
    if (OUT/"两项线索_完整消融.json").is_file():
        plot_factorial()
