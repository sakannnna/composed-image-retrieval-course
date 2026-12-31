"""Render the first eligible development query irrespective of its retrieval outcome."""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image

from evaluate_translation_compensation import DATA, DEST, OUT, OVERLAY_SPEC, RESULTS, crop_views, estimate, offset_signs, read, scaled
from change_overlay import prepare_overlay


def main():
    from pathlib import Path
    font=Path("C:/Windows/Fonts/msyh.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(str(font));plt.rcParams["font.family"]=font_manager.FontProperties(fname=font).get_name()
    keys={r["qid"]:r for r in read(OUT/"directional_dev.json")["rows"]}
    q=next(q for q in sorted(read(RESULTS/"development/lincir_rankings.json"),key=lambda r:r["query_id"])
           if keys[q["query_id"]]["direction"] and q["target_rank"]<=10)
    rid,cid=q["reference_image"],q["target_image"]
    with Image.open(DATA/cid) as im:
        w,h=im.size
    scale=min(1.,math.sqrt(OVERLAY_SPEC["work_pixel_limit"]/(w*h)))
    shape=max(1,int(w*scale)), max(1,int(h*scale))
    ra,ca=scaled(rid,shape),scaled(cid,shape)
    shift=tuple(s*round(n*.05) for s,n in zip(offset_signs(rid,cid),shape))
    ref,cand,cx,cy=crop_views(ra,ca,*shift)
    dx,dy,decision=estimate(ref,cand)
    original,_=prepare_overlay(ra,ca)
    uncorrected,_=prepare_overlay(ref,cand)
    a,b,mx,my=crop_views(ref,cand,-dx,-dy)
    corrected,_=prepare_overlay(a,b)
    def field(layer,x,y):
        values=np.full((shape[1],shape[0]),np.nan,dtype=float)
        values[y:y+layer.height,x:x+layer.width]=np.asarray(layer)/96
        return values
    fig,axs=plt.subplots(2,3,figsize=(10.5,6.9))
    fig.patch.set_facecolor("#faf9f6")
    fig.subplots_adjust(left=.035,right=.965,bottom=.11,top=.82,wspace=.055,hspace=.20)
    fig.text(.035,.93,"同一背景错开后，怎样把修改的位置找回来？",fontsize=20,color="#1d3635",weight="bold")
    fig.text(.035,.86,f"MA-CIR 开发查询 {q['query_id']}  ·  指令意译：把左边的长颈鹿换成猴子",fontsize=12,color="#45605a")
    cmap=plt.colormaps["magma"].copy();cmap.set_bad("#c7cac7")
    for ax,label,content in zip(axs.ravel(),("参考图","候选图","相位相关估计","对齐原图的差异","注入 5% 双轴平移","用估计位移补偿后"),
                                (ra,ca,None,field(original,0,0),field(uncorrected,cx,cy),field(corrected,cx+mx,cy+my))):
        ax.set_title(label,fontsize=12,loc="left",color="#213a37",pad=5)
        if content is None:
            ax.text(.03,.65,f"水平 {dx:+d} px\n垂直 {dy:+d} px",transform=ax.transAxes,va="center",fontsize=19,color="#177061")
            ax.text(.03,.17,"位移通过残差检查" if decision=="accepted" else "估计未通过检查",transform=ax.transAxes,fontsize=10,color="#405451")
        elif isinstance(content,Image.Image):
            ax.imshow(content)
        else:
            ax.imshow(content,cmap=cmap,vmin=0,vmax=1)
        ax.set_axis_off()
    fig.text(.035,.045,"亮色表示参考与候选差异较大，灰色是共同视野外区域。取开发集中编号最小、含方位词且标注目标被召回的查询。",fontsize=10,color="#415b54")
    fig.savefig(DEST/"真实样例_错位与补偿.png",dpi=140,facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__=="__main__":
    main()
