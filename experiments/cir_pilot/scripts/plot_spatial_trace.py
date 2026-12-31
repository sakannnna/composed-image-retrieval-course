"""Plot the held-out readouts and paired rankings for the keep-position queries."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results/空间关系逐层诊断_20261125"


def main():
    for name in ("msyh.ttc","msyhbd.ttc"):
        file = Path("C:/Windows/Fonts")/name
        if file.is_file():
            font_manager.fontManager.addfont(str(file))
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                         "axes.edgecolor":"#b3c1c3","xtick.color":"#263c42","ytick.color":"#466165"})
    data = json.loads((OUT/"layer_results.json").read_bytes())
    local = json.loads((OUT/"local_routes.json").read_bytes())["axes"]
    fig,(left,right) = plt.subplots(1,2,figsize=(12.2,5.25),dpi=150)
    fig.subplots_adjust(left=.065,right=.984,bottom=.24,top=.73,wspace=.22)
    fig.text(.06,.91,"位置线索怎样进入最后的排名",fontsize=21,color="#162d34",weight="bold")
    fig.text(.06,.83,"What’sUp 实拍  /  换物后保留参考位置  /  每种关系 103 组，每组含两个相反方向",color="#466165",fontsize=11)
    for ax in (left,right):
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#e2e9e8",lw=.8)
        ax.set_ylim(0,117)
        ax.set_yticks([0,25,50,75,100])
        ax.tick_params(axis="both",length=0,pad=7)
    left.set_title("从参考图的各阶段能读对多少组？",loc="left",fontweight="bold",fontsize=12,color="#243f46",pad=8)
    right.set_title("实际比较两张候选时能排对多少组？",loc="left",fontweight="bold",fontsize=12,color="#243f46",pad=8)
    axes = (("horizontal","家具左右","#006e72","o"),("support","家具上面／下面","#a9542e","s"))
    for i,(axis,label,color,mark) in enumerate(axes):
        src = local[axis]["source_position"]
        stages = data[axis]["preserve"]["query_stages"]
        y = [src["local"]["both"],src["entire"]["both"],stages["phi_6"]["both"],stages["query"]["both"]]
        left.plot(range(4),y,c=color,marker=mark,lw=2.2,ms=6,label=label,zorder=3)
        for j,v in enumerate(y):
            dy = -14 if i==1 and j==0 else 6
            left.annotate(str(v),(j,v),xytext=(0,dy),textcoords="offset points",ha="center",fontsize=9,color=color)
        y = [data[axis]["preserve"]["native"]["both"],local[axis]["both_query_ranks"]["composed_entire"]["both"],
             local[axis]["both_query_ranks"]["local_local"]["both"]]
        pos = np.arange(3)+(i-.5)*.32
        right.bar(pos,y,color=color,width=.29)
        for x,v in zip(pos,y):
            right.text(x,v+2,str(v),ha="center",va="bottom",color=color,fontsize=10)
    left.set_xlim(-.20,3.18)
    left.set_xticks(range(4),["局部图块","整图向量","单个视觉词","图文查询"])
    right.set_xticks(range(3),["原整图\n相似度","从最终向量\n单独读位置","从两张图的\n局部图块读位置"])
    fig.legend(*left.get_legend_handles_labels(),loc="lower left",bbox_to_anchor=(.056,.085),
               frameon=False,ncols=2,columnspacing=2,fontsize=10)
    fig.text(.061,.045,"线性读出按物体名称留出。右图后两种比较已知关系轴，每组的两张候选含同一目标物和家具。",color="#496267",fontsize=9)
    fig.savefig(OUT/"位置线索与排名.png",facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
