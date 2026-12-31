"""Show the first strictly corrected and newly regressed FISD change pairs after scoring."""
from pathlib import Path
from textwrap import wrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import Rectangle
from PIL import Image

from prepare_semantic_change import OUT, read, save


def main():
    if Path("C:/Windows/Fonts/msyh.ttc").exists():
        font="C:/Windows/Fonts/msyh.ttc";fontManager.addfont(font)
        plt.rcParams["font.family"]=FontProperties(fname=font).get_name()
    score=read(OUT/"score_fisd.json")["margins_target_minus_distractor"]
    records=read(OUT/"fisd_blind_manifest.json")["rows"]
    labels=read(OUT/"fisd_answers.json")
    ix=read(OUT/"embeddings_fisd_index.json")
    assert ix["query_ids"]==[r["query_id"] for r in records]
    choices={}
    for category,condition in (("纠正",lambda old,new:old<=0<new),("退化",lambda old,new:new<=0<old)):
        matching=[i for i,(a,b) in enumerate(zip(score["base"],score["local"])) if condition(a,b)]
        if not matching:continue
        i=matching[0]; r=records[i]; qid=r["query_id"];target=labels[i]["positive_index"]
        choices[category]={"qid":qid,"matches":len(matching)}
        fig=plt.figure(figsize=(13,7.0),facecolor="#f8f7f3")
        col="#057569" if category=="纠正" else "#9c5034"
        def txt(x,y,s,size,color="#203638",**kw):
            fig.text(x,y,s,fontsize=size,color=color,va="center",**kw)
        txt(.045,.919,"加入局部语义后"+("，目标排到前面" if category=="纠正" else "，干扰图超过了目标"),27,weight="bold")
        lines=wrap(r["relative_caption"],width=108)
        txt(.047,.806,"\n".join(lines),14)
        imgs=[r["reference_path"],r["candidate_paths"][target],r["candidate_paths"][1-target]]
        for j,(path,label) in enumerate(zip(imgs,["参考图","指定目标","官方困难负例"])):
            left=.047+j*.319
            txt(left,.704,label,16,weight="bold")
            ax=fig.add_axes([left,.236,.283,.410])
            with Image.open(path) as im:
                im=im.convert("RGB");w,h=im.size;ax.imshow(im)
            if j:
                b=ix["boxes_xyxy_norm"][i][target if j==1 else 1-target]
                ax.add_patch(Rectangle((b[0]*w,b[1]*h),(b[2]-b[0])*w,(b[3]-b[1])*h,fill=False,edgecolor="#23d0ae",linewidth=3))
            ax.axis("off")
        txt(.047,.148,"目标分减去干扰分",15)
        txt(.253,.148,f"原方法 {score['base'][i]:+.2f}       加局部语义 {score['local'][i]:+.2f}",19,col,weight="bold")
        txt(.047,.06,f"FISD change · 查询 {qid} · 正值表示目标胜出。绿框为模型读取的局部区域。取按原编号最早的{category}例。",10,"#51605e")
        fig.savefig(OUT/f"外部案例_{category}.png",dpi=140,facecolor=fig.get_facecolor());plt.close(fig)
    save(OUT/"fisd_example_selection.json",choices)


if __name__=="__main__":
    main()
