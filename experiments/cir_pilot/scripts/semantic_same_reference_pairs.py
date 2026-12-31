"""Does the same reference yield two strictly correct answers after adding object changes?"""
from collections import defaultdict
from itertools import combinations
import numpy as np
from evaluate_semantic_change import OUT, RESULTS, SOURCES, inputs, read, save
from summarize_validation_statistics import paired_interval


def main():
    data=inputs("holdout")
    source=read(SOURCES["holdout"])
    top=[{c["image"]:j for j,c in enumerate(q["top100"][:10])} for q in source]
    original=np.load(RESULTS/"答辩补充_20261123"/"原前十各方法分数_holdout.npz")
    old=original["scores"][:,:,original["methods"].tolist().index("original")]
    w=np.asarray(read(OUT/"dev_calibration.json")["weights_global_local"])
    arms={"qwen":old,"previous":data["base"],"local":data["base"]+data["X"][:,:,1],
          "trained":data["base"]+data["X"]@w}
    by_ref=defaultdict(list)
    for i,q in enumerate(source):by_ref[q["reference_image"]].append(i)
    review=RESULTS/"去参考图50对_20261118"
    rated={r["pair_id"]:r["category"] for r in read(review/"human_review_results.json")["pairs"]}
    pairs50={tuple(sorted(r["query_ids"])):rated[r["pair_id"]] for r in read(review/"manifest.json")["pairs"]}
    rows=[]
    for ids in by_ref.values():
        for i,j in combinations(ids,2):
            a,b=source[i],source[j];x,y=a["target_image"],b["target_image"]
            if x==y or a["relative_caption"].strip().lower()==b["relative_caption"].strip().lower():continue
            if not all(x in top[z] and y in top[z] for z in (i,j)):continue
            pair=tuple(sorted([a["query_id"],b["query_id"]]))
            decisions={}
            for name,score in arms.items():
                dif=[score[i,top[i][x]]-score[i,top[i][y]],score[j,top[j][y]]-score[j,top[j][x]]]
                decisions[name]=int(min(dif)>0)
            rows.append({"qid_pair":pair,"family":data["families"][i],"review":pairs50.get(pair),"strict":decisions})
    result={}
    for name,group in (("all",rows),("review50",[r for r in rows if r["review"]]),
                       ("clear33",[r for r in rows if r["review"]=="clear_agrees_with_official"])):
        stats={}
        for m in arms:
            d=[r["strict"][m]-r["strict"]["previous"] for r in group]
            stats[m]={"hits":sum(r["strict"][m] for r in group),"gains":d.count(1),"losses":d.count(-1),
                      "paired_diff":paired_interval(d,[r["family"] for r in group])}
        result[name]={"n":len(group),"methods":stats}
    assert len(rows)==1879 and result["all"]["methods"]["qwen"]["hits"]==897
    assert result["review50"]["methods"]["previous"]["hits"]==33 and result["clear33"]["methods"]["previous"]["hits"]==24
    save(OUT/"同参考换指令_新增语义.json",{"summary":result,"pairs":rows})
    print({g:[s["n"],{m:v["hits"] for m,v in s["methods"].items()}] for g,s in result.items()})


if __name__=="__main__":main()
