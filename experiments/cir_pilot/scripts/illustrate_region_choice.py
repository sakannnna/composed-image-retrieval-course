"""Draw scored examples from the exact candidates, windows and predictions."""
import math
import json
from pathlib import Path
import sqlite3
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from region_choice import IMAGE_DIR, OUT, PREVIOUS, digest, load_blind, prior_feature_file
from score_directional_change import read, save


FONT = Path("C:/Windows/Fonts/msyh.ttc")
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(FONT)).get_name()
INK, MUTED, PAPER = "#172D33", "#465F63", "#FBFAF5"
GOLD, GREEN = "#E7823A", "#00776B"


def write(fig, x, y, message, size, color=INK, **kwargs):
    fig.text(x, y, message, fontsize=size, color=color, va="center", **kwargs)


def photo(fig, left, bottom, width, height, name, boxes=(), mask=None):
    with Image.open(IMAGE_DIR / name) as image:
        picture = image.convert("RGB")
    if mask is not None:
        xyxy = [(math.floor if i < 2 else math.ceil)(v * picture.size[i % 2]) for i, v in enumerate(mask)]
        picture.paste((123, 117, 104), tuple(xyxy))
    ax = fig.add_axes((left, bottom, width, height))
    ax.imshow(picture)
    w, h = picture.size
    for b, color, style in boxes:
        x, y, x1, y1 = b
        # Image coordinates use pixel centers, so x*w-.5 is the true left boundary.
        ax.add_patch(Rectangle((x*w-.5, y*h-.5), (x1-x)*w, (y1-y)*h, fill=False,
                               linewidth=2.3, edgecolor="white", linestyle=style))
        ax.add_patch(Rectangle((x*w-.5, y*h-.5), (x1-x)*w, (y1-y)*h, fill=False,
                               linewidth=1.65, edgecolor=color, linestyle=style))
    ax.set_xlim(-.5, w-.5)
    ax.set_ylim(h-.5, -.5)
    ax.set_axis_off()


def bowling():
    ix, roles, prompts = load_blind("fisd")
    i = ix["query_ids"].index(17)
    with np.load(OUT / "regions_fisd.npz") as data, np.load(OUT / "scores_fisd.npz") as s:
        pos = int(s["target_index"][i])
        ref = ix["references"][i]
        slots = [pos, 1 - pos]
        candidates = [ix["candidates"][i][j] for j in slots]
        old = np.asarray(ix["boxes_xyxy_norm"][i])[slots]
        new = data["boxes"][i, slots]
        cosines = data["outside_cos"][i, slots]
        margins = [s["metric_" + m][i] for m in ("pixel", "noun", "outside")]
        evidence = {}
        cache = PREVIOUS.parents[1] / "cache" / ("region_views_" + digest(OUT/"protocol.json")[:16] + ".sqlite")
        assert cache.is_file()
        database = sqlite3.connect(cache.as_uri() + "?mode=ro", uri=True)
        try:
            for label, slot in zip(("target", "distractor"), slots):
                choice = int(data["choice_noun"][i, slot])
                if choice:
                    vectors = []
                    for name in (ref, ix["candidates"][i][slot]):
                        key = json.dumps([name], ensure_ascii=False, separators=(",", ":"))
                        stored = database.execute("SELECT vector FROM views WHERE key=?", (key,)).fetchone()[0]
                        vectors.append(np.frombuffer(stored, np.float32).reshape(10, 768)[choice-1])
                    before, after = vectors
                else:
                    with np.load(prior_feature_file("fisd")) as previous:
                        before, after = (previous[k][i, slot] for k in ("local_ref", "local_candidate"))
                old_word, new_word = (prompts[roles[i][k]] for k in ("old", "new"))
                disappearance = 10 * float((before @ old_word) - (after @ old_word))
                appearance = 10 * float((after @ new_word) - (before @ new_word))
                local = float(data["local_noun"][i, slot])
                assert abs((disappearance + appearance) / 2 - local) < .00001
                evidence[label] = {"choice": choice, "normalized_box": data["boxes"][i, slot].tolist(),
                                   "disappearance_times10": disappearance, "appearance_times10": appearance,
                                   "mean_local": local, "outside_cosine": float(data["outside_cos"][i, slot])}
        finally:
            database.close()
        save(OUT / "保龄球分项.json", {"qid": 17, "candidates": evidence,
             "target_minus_distractor": {m: float(s["metric_"+m][i]) for m in ("pixel","noun","outside","full_context")}})
    fig = plt.figure(figsize=(13.4, 7.6), facecolor=PAPER)
    write(fig, .034, .936, "把保龄球换成足球，哪张图更符合指令？", 26, weight="bold")
    write(fig, .035, .868, "与同一张参考图比较，两张候选里都有足球。", 14, MUTED)
    columns = (.032, .266, .500)
    for j, (x, name, label) in enumerate(zip(columns, [ref, *candidates], ["参考图", "标注目标 · 球馆", "困难负例 · 街道"])):
        write(fig, x, .789, label, 15, weight="bold")
        boxes = () if j == 0 else [(old[j-1], GOLD, "--"), (new[j-1], GREEN, "-")]
        photo(fig, x, .382, .215, .373, name, boxes)
    for x, label, color, style in [(.263, "像素差选框", GOLD, "--"), (.505, "对象词选框", GREEN, "-")]:
        fig.add_artist(Line2D([x, x + .031], [.343, .343], transform=fig.transFigure,
                              linewidth=2.8, color=color, linestyle=style))
        write(fig, x + .039, .343, label, 11)
    write(fig, .754, .789, "目标分减去干扰分", 15, weight="bold")
    for j, (name, value) in enumerate(zip(["像素差选框", "对象词选框", "再检查框外场景"], margins)):
        y = .691 - j*.113
        write(fig, .756, y, name, 12.3)
        write(fig, .961, y, f"{value:+.2f}", 18, GREEN if value > 0 else "#91462A", ha="right", weight="bold")
    write(fig, .755, .344, "大于零时目标胜出", 11, MUTED)
    fig.add_artist(Line2D([.034, .963], [.294, .294], transform=fig.transFigure, linewidth=.8, color="#BCC9C5"))
    write(fig, .035, .237, "只看框外", 17, weight="bold")
    write(fig, .035, .173, "灰块遮住各自选中的位置。", 11.5, MUTED)
    write(fig, .035, .116, "每对小图左侧均为参考图。", 11.5, MUTED)
    for j, x in enumerate((.30, .644)):
        photo(fig, x, .085, .082, .145, ref, mask=new[j])
        photo(fig, x+.087, .085, .082, .145, candidates[j], mask=new[j])
        write(fig, x+.182, .199, ["球馆", "街道"][j], 13, weight="bold")
        write(fig, x+.182, .134, f"{cosines[j]:.3f}", 16, GREEN, weight="bold")
    write(fig, .035, .038, "FISD change 第 17 题。小图旁为框外图像的 CLIP 余弦相似度。", 9.5, MUTED)
    fig.savefig(OUT / "保龄球_实际选框.png", dpi=155, facecolor=PAPER)
    plt.close(fig)


def both_directions():
    comparison = read(OUT / "comparison_holdout.json")["comparisons"]["outside_vs_pixel"]
    if not comparison["gained_ids"] or not comparison["lost_ids"]:
        return
    ix, roles, _ = load_blind("holdout")
    qids = [min(comparison[k], key=int) for k in ("gained_ids", "lost_ids")]
    fig = plt.figure(figsize=(13.2, 8.5), facecolor=PAPER)
    write(fig, .035, .947, "同一套规则，为什么既会纠正也会误伤？", 25, weight="bold")
    write(fig, .035, .891, "MA-CIR 已观察留出集 · 每类取编号最小的一题 · 两种方法接收相同的十张图", 12, MUTED)
    with np.load(OUT / "scores_holdout.npz") as s, np.load(OUT / "regions_holdout.npz") as data:
        for row, qid in enumerate(qids):
            i = ix["query_ids"].index(qid)
            target = s["target_index"][i]
            old, new = (int(np.argmax(s["score_" + m][i])) for m in ("pixel", "outside"))
            assert (new == target if row == 0 else old == target)
            y = .797 - .387*row
            write(fig, .035, y, ["纠正一题", "新增误伤"][row], 18, GREEN if row == 0 else "#91462A", weight="bold")
            write(fig, .035, y-.058, "查询 " + str(qid), 10.5, MUTED)
            write(fig, .035, y-.145, fill(roles[i]["instruction"], width=34), 12, linespacing=1.5)
            ref, head = ix["references"][i], ix["candidates"][i]
            for j, (slot, title) in enumerate(((None, "参考图"), (old, "原方法首位"), (new, "新方法首位"))):
                x = .30 + .228*j
                label = title if slot is None else title + (" · 命中" if slot == target else " · 未命中")
                write(fig, x, y, label, 13, weight="bold")
                boxes = []
                if slot is not None:
                    b = (ix["boxes_xyxy_norm"][i][slot] if j == 1 else data["boxes"][i, slot])
                    boxes = [(b, GOLD if j == 1 else GREEN, "--" if j == 1 else "-")]
                photo(fig, x, y-.323, .206, .287, ref if slot is None else head[slot], boxes)
    write(fig, .035, .046, "橙色虚框为像素差选框，绿色实框为对象词选框。新方法同时加入框外相似度。命中按 MA-CIR 指定目标计。", 10, MUTED)
    fig.savefig(OUT / "留出集_纠正与误伤.png", dpi=148, facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    bowling()
    if (OUT / "comparison_holdout.json").exists():
        both_directions()
