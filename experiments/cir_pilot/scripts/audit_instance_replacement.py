"""Join frozen candidate scores to answers and audit the changes in ranking."""
from collections import Counter, defaultdict
from itertools import combinations
import re

import numpy as np

from evaluate_semantic_change import ranks
from instance_edit_data import DATA, OUT, ROOT, load, write
from prepare_semantic_change import SOURCES
from region_choice import OUT as PREVIOUS
from summarize_validation_statistics import paired_interval


def scores_for(split):
    obj=load(OUT/f"predictions_{split}.json")
    return obj["rows"],{k:np.asarray(v) for k,v in obj["scores"].items()}


def strict_winner(scores):
    largest=np.max(scores)
    matches=np.flatnonzero(scores==largest)
    return int(matches[0]) if len(matches)==1 else -1


def paired_tests(rows, scores, source, split):
    by_id={r["qid"]:i for i,r in enumerate(rows)}
    old=load(PREVIOUS/f"operation_pairs_{split}.json")
    op_pairs=[(r["add_id"],r["replace_id"]) for r in old["pairs"]]
    matched=defaultdict(list)
    for r in rows:
        if not (r["eligible"] and r["side"]):
            continue
        text=re.sub(r"\b(leftmost|rightmost|left|right)\b","<horizontal>",r["instruction"].casefold())
        text=re.sub(r"\b(topmost|bottommost|uppermost|lowermost|top|bottom|upper|lower)\b","<vertical>",text)
        matched[r["reference"],text].append(r)
    direction_pairs=[]
    for group in matched.values():
        for a,b in combinations(group,2):
            if a["side"]==b["side"]:
                continue
            targets={source[by_id[r["qid"]]]["target_image"] for r in (a,b)}
            if len(targets)==2 and all(targets.issubset(r["candidates"]) for r in (a,b)):
                direction_pairs.append((a["qid"],b["qid"]))
    result={}
    for task, pairs in (("same_new_object",op_pairs),("opposite_word",direction_pairs)):
        metrics={}
        for mode,s in scores.items():
            both,first,second=0,0,0
            for a,b in pairs:
                i,j=by_id[a],by_id[b]
                x,y=source[i]["target_image"],source[j]["target_image"]
                ai,bi=rows[i]["candidates"],rows[j]["candidates"]
                add=s[i,ai.index(x)]>s[i,ai.index(y)]
                rep=s[j,bi.index(y)]>s[j,bi.index(x)]
                first+=int(add);second+=int(rep);both+=int(add and rep)
            metrics[mode]=dict(both=both,first=first,second=second)
        result[task]={"n":len(pairs),"scenes":len({rows[by_id[a]]["reference"] for a,b in pairs}),"methods":metrics,"ids":pairs}
    assert result["same_new_object"]["methods"]["strong"]["both"]==old["methods"]["pixel"]["both_strictly_correct"]
    return result


def audit_ma(split):
    rows,score=scores_for(split)
    queries=load(SOURCES[split])
    assert [r["qid"] for r in rows]==[r["query_id"] for r in queries]
    for r,q in zip(rows,queries):
        assert (r["reference"],r["candidates"],r["instruction"])==(q["reference_image"],[c["image"] for c in q["top100"][:10]],q["relative_caption"])
    targets=np.array([r["candidates"].index(q["target_image"]) if q["target_image"] in r["candidates"] else -1 for r,q in zip(rows,queries)])
    tail=np.array([r["target_rank"] for r in queries])
    rank={k:ranks(v,targets,tail) for k,v in score.items()}
    with np.load(PREVIOUS/f"scores_{split}.npz",allow_pickle=False) as old:
        fam=old["families"].astype(str)
        assert np.array_equal(rank["strong"],old["metric_pixel"])
    base=rank["strong"]
    flags=np.array([r["eligible"] for r in rows])
    positional=np.array([bool(r["eligible"] and r["side"]) for r in rows])
    groups={"all":np.ones(len(rows),bool),"eligible":flags,"positional":positional,"other_parsed":flags&~positional}
    report={}
    for g,active in groups.items():
        methods={}
        for mode,rs in rank.items():
            delta=(rs[active]==1).astype(int)-(base[active]==1)
            methods[mode]={**{f"r{k}":int((rs[active]<=k).sum()) for k in (1,5,10)},
                           "gains":int((delta>0).sum()),"losses":int((delta<0).sum()),
                           "pp_interval":paired_interval(delta,fam[active]) if mode=="anchored" else None}
        report[g]={"n":int(active.sum()),"methods":methods}
    changes=[]
    for i,(r,q) in enumerate(zip(rows,queries)):
        ref=r["reference"]
        def first(m):
            return r["candidates"][int(np.argmax(score[m][i]))]
        prev,new=first("strong"),first("anchored")
        if prev==new:
            continue
        label="gain" if rank["anchored"][i]==1 else "loss" if base[i]==1 else "both_wrong"
        assert r["eligible"]
        changes.append({"qid":r["qid"],"family":str(fam[i]),"kind":label,"instruction":r["instruction"],"reference":ref,
                        "ground_truth":q["target_image"],"prior_top":prev,"new_top":new,
                        "prior_rank":int(base[i]),"new_rank":int(rank["anchored"][i]),
                        "side":r["side"],"boxes":r["boxes"],"old":r["old"],"new":r["new"],
                        "composition_type":q["composition_type"],"ranks":{k:int(v[i]) for k,v in rank.items()}})
    tally=Counter(r["kind"] for r in changes)
    m=report["all"]["methods"]["anchored"]
    assert (tally["gain"],tally["loss"])==(m["gains"],m["losses"])
    assert all(np.array_equal(v<=10,base<=10) for v in rank.values())
    write(OUT/f"changes_{split}.json",changes)
    return {"groups":report,"matched":paired_tests(rows,score,queries,split),"changed_first":dict(tally)}


def audit_fisd():
    rows,score=scores_for("fisd")
    answers=load(ROOT/"results/语义变化_20261123/fisd_answers.json")
    assert [r["qid"] for r in rows]==[r["query_id"] for r in answers]
    target=np.array([r["positive_index"] for r in answers])
    ix=np.arange(len(target))
    margins={m:s[ix,target]-s[ix,1-target] for m,s in score.items()}
    with np.load(PREVIOUS/"scores_fisd.npz",allow_pickle=False) as old:
        assert np.allclose(old["metric_pixel"],margins["strong"],atol=1e-9)
    return {"n":len(rows),"parsed":sum(r["eligible"] for r in rows),
            "directional":sum(bool(r["side"] and r["eligible"]) for r in rows),
            "methods":{m:dict(correct=int((v>0).sum()),ties=int((v==0).sum()),
            gains=int(((v>0)&(margins["strong"]<=0)).sum()),losses=int(((v<=0)&(margins["strong"]>0)).sum()))
            for m,v in margins.items()}}


def audit_new():
    rows,score=scores_for("new")
    answers=load(DATA/"answers.json")
    review=load(DATA/"visual_review.json")
    details=defaultdict(list)
    for i,r in enumerate(rows):
        sid=r["qid"].split("-")[0]
        a=answers[r["qid"]]
        gold=r["candidates"].index(a["target"])
        decoy=r["candidates"].index(a["swapped_target"])
        metrics={}
        for mode,s in score.items():
            pred=strict_winner(s[i])
            metrics[mode]={"winner":r["candidates"][pred] if pred>=0 else None,"correct":pred==gold,
                           "opposite_beaten":bool(s[i,gold]>s[i,decoy])}
        details[sid].append({"qid":r["qid"],"side":r["side"],"answer":a["target"],"boxes":r["boxes"],"methods":metrics})
    anchors={}
    for sid,rs in details.items():
        assert len(rs)==2 and rs[0]["boxes"]==list(reversed(rs[1]["boxes"]))
        pts=review[sid]["reference_centres_approx"]
        def inside(point,box):
            return box[0]<=point[0]<=box[2] and box[1]<=point[1]<=box[3]
        anchors[sid]=all(inside(pts[i],b) and not inside(pts[1-i],b) for i,b in enumerate(rs[0]["boxes"]))
    report={}
    for key in ("all","straddling","same_frame_half"):
        selected=[(k,rs) for k,rs in details.items() if key=="all" or review[k]["layout"]==key]
        report[key]={"scenes":len(selected),"centres_separated":sum(anchors[sid] for sid,_ in selected),"methods":{}}
        for mode in score:
            report[key]["methods"][mode]={
                "correct":sum(r["methods"][mode]["correct"] for _,rs in selected for r in rs),
                "both_top":sum(all(r["methods"][mode]["correct"] for r in rs) for _,rs in selected),
                "both_vs_swap":sum(all(r["methods"][mode]["opposite_beaten"] for r in rs) for _,rs in selected),
                "ties":sum(r["methods"][mode]["winner"] is None for _,rs in selected for r in rs)}
    return {"groups":report,"details":dict(details),"centres_separated":anchors}


def main():
    res={name:audit_ma(name) for name in ("dev","holdout")}
    res["fisd"]=audit_fisd()
    res["new"]=audit_new()
    write(OUT/"summary.json",res)
    for split in ("dev","holdout"):
        print(split,{k:(v["r1"],v["r5"],v["gains"],v["losses"]) for k,v in res[split]["groups"]["all"]["methods"].items()})
    print("new",{k:(v["correct"],v["both_top"]) for k,v in res["new"]["groups"]["all"]["methods"].items()})


if __name__=="__main__":
    main()
