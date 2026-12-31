"""Render three manually reviewed probe cases without altering source images."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "方案试跑_20261118"
review = json.loads((OUT / "case_review.json").read_text(encoding="utf-8"))
images = Path(review["image_directory"])
regular = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
bold = FontProperties(fname="C:/Windows/Fonts/msyhbd.ttc")
fig = plt.figure(figsize=(12.8, 14), facecolor="#f3f5f8")
ink, muted, green, red = "#182b3b", "#667581", "#167e62", "#ad4c3e"


def text(x, y, value, size=12, color=ink, weight=False, **kwargs):
    fig.text(x, y, value, fontproperties=bold if weight else regular,
             fontsize=size, color=color, **kwargs)


text(.045, .965, "候选核验：能纠正修改，也会看漏关系", 23, weight=True)
text(.045, .939, "MA-CIR · LinCIR 召回前 10 张 → 小型 VLM 逐张核验 → 按语义分重排", 11.5, muted)
xs, width = [.045, .365, .685], .27
for x, title, sub in zip(xs, ["参考图", "LinCIR 首位", "纯 VLM 重排首位"],
                         ["输入图片 + 下方修改要求", "核验前", "同一批候选；没有生成新图片"]):
    text(x + width / 2, .905, title, 14, weight=True, ha="center")
    text(x + width / 2, .888, sub, 9.5, muted, ha="center")

details = {
    1461: ("删除红色的那个", "改善：指定目标第 5 → 1 名",
           "原首位保留两只罐并改了颜色；核验后真正移除了左侧红罐。"),
    1158: ("删除右边的那个", "改善：指定目标第 2 → 1 名",
           "原首位反而多了一颗球；核验后只保留左球，执行了删除与左右条件。"),
    1293: ("把站在凳上、竖握滑板的人换成坐着的人", "退化：指定目标第 1 → 3 名",
           "新首位只在草地上加了坐着的人，仍保留原站立人物；把“替换”误当成“添加”。"),
}
for index, case in enumerate(review["cases"]):
    top = .863 - index * .269
    bottom = top - .224
    demand, outcome, comment = details[case["query_id"]]
    color = green if case["outcome"] == "gain" else red
    text(.045, top, f"#{case['query_id']}  ·  {demand}", 12.3, weight=True)
    text(.955, top, outcome, 11, color, weight=True, ha="right")
    for col, key in enumerate(["reference_image", "baseline_top1_image", "reranked_top1_image"]):
        is_target = key != "reference_image" and case[key] == case["target_image"]
        frame = green if is_target else "#c3cbd3"
        label = "参考图 · 检索输入" if col == 0 else ("官方指定目标" if is_target else "未标为目标")
        card = FancyBboxPatch((xs[col], bottom), width, .208,
                              boxstyle="round,pad=0.003,rounding_size=0.005",
                              linewidth=1.6 if is_target else 1.0,
                              edgecolor=frame, facecolor="white",
                              transform=fig.transFigure, zorder=0)
        fig.add_artist(card)
        ax = fig.add_axes([xs[col] + .008, bottom + .026, width - .016, .174])
        with Image.open(images / case[key]) as raw:
            # EXIF orientation only; no crop, recoloring, annotation or AI modification.
            pic = ImageOps.exif_transpose(raw).convert("RGB")
            ax.imshow(pic)
        ax.set_axis_off()
        text(xs[col] + width / 2, bottom + .008, label, 10,
             green if is_target else muted, weight=is_target, ha="center")
    text(.045, bottom - .022, comment, 11, muted)

text(.045, .043, "25 条开发案例，人工挑选，不代表总体。这里展示 2 个改善与 1 个退化。", 10, ink, weight=True)
text(.045, .025, "绿色框为官方指定目标；“未标为目标”不等同于已证实不相关。排名由数据集目标计算，人工观察不替代指标。", 9.2, muted)
text(.045, .009, "纯 VLM 排序：semantic_score 降序，同分保留原排名；此图未混合 LinCIR 排名先验。", 8.8, muted)
fig.savefig(OUT / "case_comparison.png", dpi=160, facecolor=fig.get_facecolor())
plt.close(fig)
print(OUT / "case_comparison.png")
