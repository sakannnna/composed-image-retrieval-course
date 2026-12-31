"""Compare the frozen methods with separate denominators and metrics in each panel."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from pathlib import Path
from prepare_semantic_change import OUT, read

def main():
    f=Path("C:/Windows/Fonts/msyh.ttc")
    if f.exists():
        font_manager.fontManager.addfont(str(f));plt.rcParams["font.family"]=font_manager.FontProperties(fname=f).get_name()
    hold=read(OUT/"score_holdout.json")["summary"]["all"]["methods"]
    ext=read(OUT/"score_fisd.json")["summary"]["all"]["methods"]
    rows=[("base","原方位与轮廓","#899492"),("global","加全图语义变化","#6c8d99"),("local","加局部语义变化","#297d77"),
          ("trained","全图、局部联合校准","#176153")]
    fig=plt.figure(figsize=(13.2,6.6),facecolor="#faf9f5")
    fig.text(.055,.92,"编辑语义能否改善检索选择？",fontsize=28,weight="bold",color="#1b3033")
    fig.text(.055,.84,"同一批候选，同一个双图基线。两个面板分别评价完整查询的首位命中和困难图对的严格胜出。",fontsize=13,color="#475958")
    fig.text(.28,.73,"MA-CIR 留出集",fontsize=19,weight="bold",color="#1b3033")
    fig.text(.65,.73,"FISD 外部 change 集",fontsize=19,weight="bold",color="#1b3033")
    fig.text(.28,.67,"首位命中数 / 全部 1,621 条",fontsize=12,color="#526663")
    fig.text(.65,.67,"目标严格胜过困难负例 / 全部 200 组",fontsize=12,color="#526663")
    for i,(m,label,col) in enumerate(rows):
        y=.566-i*.111
        fig.text(.055,y,label,fontsize=14,color="#183934",va="center")
        for x,count,total in ((.28,hold[m]["r1"],1621),(.65,ext[m]["strict_wins"],200)):
            fig.add_artist(plt.Rectangle((x,y-.009),.13,.019,transform=fig.transFigure,color="#dce4df",lw=0))
            fig.add_artist(plt.Rectangle((x,y-.009),.13*count/total,.019,transform=fig.transFigure,color=col,lw=0))
            fig.text(x+.144,y,f"{100*count/total:.1f}%  ({count})",va="center",fontsize=13,color=col,weight="bold")
    fig.text(.055,.103,"联合校准只在 MA-CIR 开发集学习两个权重。FISD 每组候选含一张指定目标、一张官方困难负例，同分保留在分母。",fontsize=11,color="#526663")
    fig.savefig(OUT/"局部语义_两套数据.png",dpi=135,facecolor=fig.get_facecolor())
    plt.close(fig)

if __name__=="__main__":main()
