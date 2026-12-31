"""Standalone figure for the four completed, frozen validation configurations."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results/固定验证_20261118"


def main():
    report = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    bg, ink, teal = "#f7f5ef", "#18313c", "#268174"
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.8), facecolor=bg)
    labels = ["LinCIR", "原始视觉重排", "保守重排 0.5", "操作提示重排"]
    methods = ["lincir", "direct_pure", "gap0p50", "edit_pure"]
    # The report uses a distinct key for the operation-prompt comparison.
    specs = [("macir-heldout", "MA-CIR · 1,621 条固定留出", ["R@1", "R@5"], ["首位命中 R@1", "前五命中 R@5"]),
             ("circo-val", "CIRCO · 220 条公开验证", ["mAP@5", "mAP@10"], ["mAP@5", "mAP@10"])]
    for ax, (dataset, title, metrics, metric_labels) in zip(axes, specs):
        data = report["datasets"][dataset]
        assert data["all_four_complete"], f"Wait for all four configurations: {dataset}"
        available = data["methods"]
        edit_key = next(k for k in ("edit_pure", "direct_edit_pure", "direct-edit_pure") if k in available)
        keys = methods[:-1] + [edit_key]
        ax.set_facecolor(bg)
        y = np.arange(4)
        for j, (metric, legend, color) in enumerate(zip(metrics, metric_labels, (ink, teal))):
            values = [available[k][metric] for k in keys]
            yy = y + (j - .5) * .31
            ax.barh(yy, values, height=.28, color=color, label=legend)
            for position, value in zip(yy, values):
                ax.text(value + .5, position, f"{value:.2f}", va="center", fontsize=10, color=color)
        peak = max(available[k][m] for k in keys for m in metrics)
        ax.set_xlim(0, peak * 1.18)
        ax.set_yticks(y, labels, fontsize=10)
        ax.invert_yaxis()
        ax.set_xlabel("%", loc="right")
        ax.set_title(title, loc="left", fontsize=15, fontweight="bold", color=ink, pad=38)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=ink, alpha=.09)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)
    fig.suptitle("固定配置以后，收益能否延续？", x=.035, y=.98, ha="left", fontsize=23, fontweight="bold", color=ink)
    fig.text(.035, .895, "同一初检方法、同一前十候选；提示词和回退门槛在本轮推理前固定。", fontsize=11, color="#65767f")
    fig.text(.035, .035, "两图的评价指标不同，不跨数据集比较数值大小。CIRCO 是此前已观察的公开验证集，属于迁移检查。", fontsize=10, color="#65767f")
    fig.tight_layout(rect=(.015, .075, .995, .87), w_pad=3)
    for extension in ("png", "svg"):
        fig.savefig(OUT / f"validation_comparison.{extension}", dpi=170, facecolor=bg)
    plt.close(fig)
    print("Saved validation_comparison.png / .svg")


if __name__ == "__main__":
    main()
