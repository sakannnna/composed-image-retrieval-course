"""Fixed, CPU-only top-ten retrieval coverage test for MA-CIR."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

from summarize_validation_statistics import components, paired_interval


ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT/"results"
DEST = PREVIOUS/"答辩补充_20261123"
METHODS = ("lincir", "reciprocal", "image")
TOP_FIXED = 6
POOL_END = 30
K = 10
TAIL_COUNT = 4


def read(path):
    return json.loads(path.read_bytes())


def evaluate(path, names_to_row, images):
    queries=read(path)
    groups=components(queries,"macir-heldout")
    entries=[]
    reciprocal={ (a,b):Fraction(1,K+a)+Fraction(1,K+b)
                 for a in range(1,POOL_END-TOP_FIXED+1) for b in range(1,POOL_END-TOP_FIXED+1)}
    for q,family in zip(queries,groups):
        names=[x["image"] for x in q["top100"][:POOL_END]]
        ref=q["reference_image"]
        target=q["target_image"]
        assert len(set(names))==len(names)==POOL_END and ref not in names
        initial=q["target_rank"]
        if target in names:
            assert names.index(target)+1==initial
        else:
            assert initial>POOL_END
        eligible=names[TOP_FIXED:]
        indices=[names_to_row[n] for n in eligible]
        sim=images[indices] @ images[names_to_row[ref]]
        # Stable sorts retain LinCIR order when cosine or fusion scores tie.
        by_image=sorted(range(len(eligible)),key=lambda j:-sim[j])
        image_ranks={idx:rank for rank,idx in enumerate(by_image,1)}
        by_both=sorted(range(len(eligible)),key=lambda j:-reciprocal[j+1,image_ranks[j]])
        picks={"lincir":list(range(TAIL_COUNT)),"reciprocal":by_both[:TAIL_COUNT],"image":by_image[:TAIL_COUNT]}
        positions={m:[TOP_FIXED+1+j for j in choice] for m,choice in picks.items()}
        hits={m:initial<=TOP_FIXED or initial in selected for m,selected in positions.items()}
        assert hits["lincir"]==(initial<=10)
        entries.append({"qid":q["query_id"],"family":family,"lincir_target_rank":initial,
                        "selected_original_ranks_for_tail":positions,"hit10":hits})
    ceiling={f"R@{k}":sum(r["lincir_target_rank"]<=k for r in entries) for k in (10,20,30)}
    metrics={}
    for method in METHODS:
        delta=[int(r["hit10"][method])-int(r["hit10"]["lincir"]) for r in entries]
        gains=Counter("11–20" if r["lincir_target_rank"]<=20 else "21–30" for r,d in zip(entries,delta) if d==1)
        assert sum(gains.values())==delta.count(1)
        metrics[method]={"hits":sum(r["hit10"][method] for r in entries),"gains":delta.count(1),"losses":delta.count(-1),
                         "gain_11_20":gains["11–20"],"gain_21_30":gains["21–30"],
                         "delta":paired_interval(delta,groups)}
    return {"n":len(entries),"original_recall_counts":ceiling,"methods":metrics,"queries":entries,
            "rankings_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}


def report(data):
    lines=["# 换掉初检前十的后四席，能多召回多少目标？","",
           "先保留 LinCIR 的前 6 张，只在原第 7–30 名间重选 4 张。第一套方案把原 LinCIR 次序和参考图与候选图的 CLIP 余弦相似度次序合并，用等权倒数秩和，常数 10，两种名次均在这 24 张中从 1 计数。第二套只用图像余弦选后四席。并列时沿用原 LinCIR 次序。固定规则后在开发、留出两组各运行一次，只读取已有原图特征。","",
           "| 查询 | 候选规则 | 目标进入前十 | 新召回 | 挤出原本命中的目标 | 净变化（百分点） |",
           "|---|---|---:|---:|---:|---:|"]
    labels={"lincir":"原前十","reciprocal":"末四席按两种名次融合","image":"末四席仅按图像余弦"}
    for split,title in (("dev","开发"),("holdout","留出")):
        x=data[split]; n=x["n"]
        for method in METHODS:
            r=x["methods"][method]
            lines.append(f"| {title} | {labels[method]} | {r['hits']:,}/{n:,}（{100*r['hits']/n:.2f}%） | {r['gains']} | {r['losses']} | {r['delta']['difference_percentage_points']:+.2f} |")
    lines+=["","| 查询 | 原 R@10 | 原 R@20 | 原 R@30 | 原第 11–30 名可救回的目标 | 原第 30 名以后 |","|---|---:|---:|---:|---:|---:|"]
    for split,title in (("dev","开发"),("holdout","留出")):
        n=data[split]["n"]; c=data[split]["original_recall_counts"]
        def cell(k):
            v=c[f"R@{k}"]
            return f"{v:,}（{100*v/n:.2f}%）"
        lines.append(f"| {title} | {cell(10)} | {cell(20)} | {cell(30)} | {c['R@30']-c['R@10']} | {n-c['R@30']} |")
    h=data["holdout"]; old=h["original_recall_counts"]; r=h["methods"]["reciprocal"]; im=h["methods"]["image"]
    interval=r["delta"]["paired_cluster_bootstrap_95_percentile_interval"]
    def new_scores(split,method):
        return sum(i>10 for row in data[split]["queries"] for i in row["selected_original_ranks_for_tail"][method])
    lines+=["",f"留出原前十漏掉 {h['n']-old['R@10']} 条。其中 {old['R@30']-old['R@10']} 条在原第 11–30 名。等权融合救回其中 {r['gains']} 条，分别来自第 11–20 名的 {r['gain_11_20']} 条和第 21–30 名的 {r['gain_21_30']} 条，同时损失 {r['losses']} 条，净变化 {r['gains']-r['losses']:+d} 条。相对原 R@10 的家族配对 95% 描述区间为 [{interval[0]:+.2f}, {interval[1]:+.2f}] 个百分点。只按图像余弦的净变化为 {im['gains']-im['losses']:+d} 条。","",
            f"两种补位的留出覆盖只相差 {abs(r['hits']-im['hits'])} 条。若继续做端到端检验，等权融合保留的旧命中更多，且只需为开发集 {new_scores('dev','reciprocal')} 个、留出集 {new_scores('holdout','reciprocal'):,} 个新查询—候选组合补齐原模型打分。纯图像方案分别需 {new_scores('dev','image')} 个和 {new_scores('holdout','image'):,} 个。这里按查询—候选组合计数，每条查询仍交给重排器十张图片。","",
            "R@20 和 R@30 描述追加候选可能达到的召回上限。真正的首位命中还取决于重排器能否在更多相似编辑中选对，本实验没有新增模型打分。","",
            "[每条查询选中的原名次、命中与统计](前十补位核验.json)"]
    (DEST/"前十补位核验.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    torch.set_num_threads(1)
    dev_run=read(PREVIOUS/"development/run.json")
    image_file=ROOT/"cache"/dev_run["cache_key"]/"features.pt"
    frozen=torch.load(image_file,map_location="cpu",weights_only=True)
    images=frozen["features"].cpu().numpy().astype(np.float64)
    norms=np.linalg.norm(images,axis=1,keepdims=True)
    assert np.isfinite(images).all() and np.all(norms>0)
    images/=norms
    names_to_row={name:i for i,name in enumerate(frozen["names"])}
    assert len(names_to_row)==len(images)==len(frozen["names"])
    results={"protocol":"Fixed 6 of original ten, fill 4 from original 7-30. Two precommitted controls: equally weighted within-pool reciprocal ranks with k=10 and pure image cosine. Break ties by original LinCIR rank. Single condition, no parameter search or new model calls.",
             "gallery_features_sha256":hashlib.sha256(image_file.read_bytes()).hexdigest(),"gallery_size":len(images)}
    for split,path in (("dev",PREVIOUS/"development/lincir_rankings.json"),("holdout",PREVIOUS/"固定验证_20261118/baselines/macir_heldout/lincir_rankings.json")):
        results[split]=evaluate(path,names_to_row,images)
        print(split,results[split]["original_recall_counts"],{m:(v["hits"],v["gains"],v["losses"]) for m,v in results[split]["methods"].items()})
    assert results["dev"]["original_recall_counts"]["R@10"]==265 and results["holdout"]["original_recall_counts"]["R@10"]==1427
    DEST.mkdir(exist_ok=True)
    (DEST/"前十补位核验.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    report(results)
