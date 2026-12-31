"""Plot completed full-development results; uses the existing system Matplotlib."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/方案改进_20261118"


def main():
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    rows = summary["results_by_scope"]["full292"]
    assert rows and all(r["n"] == 292 for r in rows)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    background, ink, green, orange = "#f7f5ef", "#18313c", "#268174", "#c66340"
    count = len(rows)
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, max(6.8, count * .53 + 2.3)),
                                     gridspec_kw={"width_ratios": [1.1, 1]}, facecolor=background)
    labels = [r["label"] for r in rows]
    ys = list(range(count))
    for ax in (left, right):
        ax.set_facecolor(background)
        ax.set_yticks(ys)
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.15)
        ax.tick_params(axis="both", length=0)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
    left.barh(ys, [r["R@1"] for r in rows], color=ink, height=.62)
    left.set_yticklabels(labels, fontsize=10)
    left.set_xlim(0, max(45, max(r["R@1"] for r in rows) + 8))
    left.set_xlabel("首位命中率 R@1（%）", labelpad=12)
    left.set_title("整体效果", loc="left", pad=16, fontweight="bold")
    for y, r in enumerate(rows):
        left.text(r["R@1"] + .5, y, f'{r["R@1"]:.2f}', va="center", fontsize=10)
    right.barh(ys, [r["gains"] for r in rows], color=green, height=.62, label="纠正原首位")
    right.barh(ys, [-r["losses"] for r in rows], color=orange, height=.62, label="误伤原首位")
    right.set_yticklabels([])
    right.axvline(0, color="#8c989b", lw=.8)
    right.set_xlim(-max(r["losses"] for r in rows) - 12, max(r["gains"] for r in rows) + 14)
    right.set_xlabel("相对 LinCIR 的查询数（条）", labelpad=12)
    right.set_title("减少误伤时，也要看丢了多少收益", loc="left", pad=16, fontweight="bold")
    for y, r in enumerate(rows):
        if r["gains"]:
            right.text(r["gains"] + 1, y, f'+{r["gains"]}', va="center", fontsize=10, color=green)
        if r["losses"]:
            right.text(-r["losses"] - 1, y, f'−{r["losses"]}', ha="right", va="center", fontsize=10, color=orange)
    right.legend(loc="upper right", frameon=False, fontsize=10)
    fig.suptitle("完整 292 条开发查询：效果与误伤的取舍", x=.035, ha="left", fontsize=21, fontweight="bold", color=ink)
    fig.text(.035, .035, "各方案使用相同 LinCIR 前10候选；未评价留出集。阈值与提示词均为开发探索，不能当作正式测试结果。",
             fontsize=10, color="#65767f")
    fig.tight_layout(rect=[.015, .075, .99, .94], w_pad=3)
    fig.savefig(OUT / "refinement_comparison.png", dpi=170, facecolor=background)
    fig.savefig(OUT / "refinement_comparison.svg", facecolor=background)
    plt.close(fig)
    print("Saved refinement_comparison.png and .svg", count, "methods")


if __name__ == "__main__":
    main()
