"""Complete the two-by-two ablation using the previously fixed direction and operation scores."""
import argparse
from score_change_operation import WEIGHT, operation, edge_change
from score_directional_change import OUT, OLD, RESULTS, read, save
from summarize_validation_statistics import paired_interval


def sources(split):
    return (RESULTS/"development/lincir_rankings.json" if split=="dev" else OLD/"baselines/macir_heldout/lincir_rankings.json")


def intersection(split):
    directions={r["qid"]:r for r in read(OUT/f"directional_{split}.json")["rows"]}
    saved=[]
    for q in read(sources(split)):
        r=directions[q["query_id"]]
        op=operation(q["relative_caption"])
        if not (op and r["direction"]):
            continue
        names, values=[],[]
        for c in r["top10_scores_when_active"]:
            change=edge_change(q["reference_image"],c["image"])*(1 if op=="add" else -1)
            names.append(c["image"])
            values.append(c["original"]+WEIGHT*change)
        order=sorted(range(10),key=lambda i:values[i],reverse=True)
        target=q["target_image"]
        rank=order.index(names.index(target))+1 if target in names else q["target_rank"]
        saved.append({"qid":q["query_id"],"rank_original_plus_operation":rank})
    save(OUT/f"edge_without_direction_{split}.json",saved)
    print(split, len(saved), flush=True)


def summarize(split):
    edge=read(OUT/f"edge_{split}.json")["rows"]
    direction={r["qid"]:r for r in read(OUT/f"directional_{split}.json")["rows"]}
    both={r["qid"]:r["rank_original_plus_operation"] for r in read(OUT/f"edge_without_direction_{split}.json")}
    rows=[]
    for r in edge:
        qid=r["qid"]
        has_direction=bool(direction[qid]["direction"])
        assert (qid in both)==bool(has_direction and r["operation"])
        edge_only = both[qid] if qid in both else r["ranks"]["edge"] if r["operation"] else r["ranks"]["original"]
        rows.append({"qid":qid,"family":r["family"],"original":r["ranks"]["original"],
                     "direction_only":r["ranks"]["position"],"operation_only":edge_only,"both":r["ranks"]["edge"]})
    counts={m:{f"R@{k}":sum(r[m]<=k for r in rows) for k in (1,5,10)}
            for m in ("original","direction_only","operation_only","both")}
    assert len(set(v["R@10"] for v in counts.values()))==1
    summary={}
    for control in ("original","direction_only","operation_only"):
        delta=[int(r["both"]==1)-int(r[control]==1) for r in rows]
        summary[control]={"gain":delta.count(1),"loss":delta.count(-1),
                          "interval":paired_interval(delta,[r["family"] for r in rows])}
    return {"n":len(rows),"counts":counts,"combined_vs_control":summary}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--merge",action="store_true")
    if parser.parse_args().merge:
        saved={name:summarize(name) for name in ("dev","holdout")}
        save(OUT/"两项线索_完整消融.json",saved)
        print({k:v["counts"] for k,v in saved.items()})
    else:
        for name in ("dev","holdout"):
            intersection(name)
