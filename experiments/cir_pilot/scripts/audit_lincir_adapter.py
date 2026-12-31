"""Locate the gains of the trained retriever using cached queries and fixed image IDs."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from train_lincir_adapter import OUT, HOLD, RESULTS, ROOT, gallery_data
from score_directional_change import read, save


def family(name):
    return name.split("_edit_")[0] if "_edit_" in name else Path(name).stem


def paired_choices(scores, pairs, target):
    out = {"both":0, "same_choice":0, "both_wrong":0, "tie":0}
    for a,b in pairs:
        x,y=target[a],target[b]
        left=np.sign(scores[a,x]-scores[a,y])
        right=np.sign(scores[b,y]-scores[b,x])
        if left == 0 or right == 0:
            out["tie"]+=1
        elif left != right:
            out["same_choice"]+=1
        else:
            out["both" if left>0 else "both_wrong"]+=1
    return out


def illustrate(examples):
    canvas=Image.new("RGB",(1470,876),"#faf9f5")
    draw=ImageDraw.Draw(canvas)
    def label(position,text,size,color="#1e3539",bold=False):
        face=ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",size)
        draw.text(position,text,font=face,fill=color)
    label((40,23),"同一句指令，微调前后搜出的第一张图",38,bold=True)
    label((42,82),"MA-CIR 完整图库  ·  每类取查询编号最小的一题  ·  展示实际检索到的图片",21)
    for n,(kind,caption,tag) in enumerate((("gained","在左边加上狗","纠正"),("lost","移除左边的面包","误伤"))):
        q=examples[kind]
        y=142+345*n
        label((42,y),tag+"  /  "+str(q["qid"]),26,"#086e58" if n==0 else "#95492d",True)
        label((42,y+58),caption,23)
        label((42,y+110),q["caption"],17)
        for j,k in enumerate(("reference","old","new")):
            x=310+378*j
            head={"reference":"参考图","old":"原版首位","new":"微调后首位"}[k]
            if k!="reference":
                head+=" · "+("命中" if q[k]==q["target"] else "未命中")
            label((x,y),head,23,bold=True)
            with Image.open(ROOT/"data/MACIR_dataset/images"/q[k]) as img:
                tile=ImageOps.contain(img.convert("RGB"),(351,263),Image.Resampling.LANCZOS)
            canvas.paste(tile,(x+(351-tile.width)//2,y+45+(263-tile.height)//2))
    label((42,825),"微调版使用同图编辑负例。命中按数据集指定目标计算，两行分别展示原本排错和原本排对的查询。",19)
    canvas.save(OUT/"全图库检索对照.png")


def main():
    torch.set_num_threads(3)
    names,raw=gallery_data()
    gallery=torch.nn.functional.normalize(raw.float(),dim=-1)
    family_ids=np.array([family(x) for x in names])
    named={name:i for i,name in enumerate(names)}
    rows=read(HOLD/"lincir_rankings.json")
    ids={r["query_id"]:i for i,r in enumerate(rows)}
    reference=np.array([named[r["reference_image"]] for r in rows])
    target=np.array([named[r["target_image"]] for r in rows])
    n=len(rows)
    prior=read(RESULTS/"语义变化_20261123/同参考换指令_新增语义.json")
    pairs=[(ids[a],ids[b]) for a,b in (r["qid_pair"] for r in prior["pairs"])]
    by_text=defaultdict(list)
    for i,r in enumerate(rows):
        by_text[" ".join(r["relative_caption"].casefold().split()).strip(". ")].append(i)
    reverse=[(a,b) for g in by_text.values() for a,b in combinations(g,2)
             if reference[a]!=reference[b] and target[a]!=target[b] and target[a]!=reference[b] and target[b]!=reference[a]]
    same=family_ids[None,:]==family_ids[reference,None]
    same[np.arange(n),reference]=False
    eligible=same[np.arange(n),target] & (same.sum(1)>=2)
    result={"eligible_same_family":int(eligible.sum()),"same_reference_pairs":len(pairs),"same_text_pairs":len(reverse),"methods":{}}
    tops={}
    rank=read(OUT/"ma_holdout.json")["ranks"]
    vectors=torch.load(OUT/"holdout_query_vectors.pt",map_location="cpu",weights_only=True)
    for mode, query in vectors.items():
        score=(query @ gallery.T).numpy()
        score[np.arange(n),reference]=-np.inf
        top=score.argmax(1)
        tops[mode]=top
        assert np.array_equal(top==target,np.array(rank[mode])==1)
        local=np.where(same,score,-np.inf).argmax(1)
        result["methods"][mode]={"top1_correct_family":int((family_ids[top]==family_ids[target]).sum()),
             "correct_among_same_source_images":int(((local==target)&eligible).sum()),
             "swap_instruction":paired_choices(score,pairs,target),"swap_reference":paired_choices(score,reverse,target)}
    old,new=tops["original"],tops["sibling"]
    result["examples"]={}
    for key,mask in (("gained",(old!=target)&(new==target)),("lost",(old==target)&(new!=target))):
        i=min(np.flatnonzero(mask),key=lambda j:rows[j]["query_id"])
        result["examples"][key]={"qid":rows[i]["query_id"],"caption":rows[i]["relative_caption"],"reference":names[reference[i]],
                                 "old":names[old[i]],"new":names[new[i]],"target":names[target[i]]}
    save(OUT/"错误归因.json",result)
    illustrate(result["examples"])
    print(result)


if __name__=="__main__":
    main()
