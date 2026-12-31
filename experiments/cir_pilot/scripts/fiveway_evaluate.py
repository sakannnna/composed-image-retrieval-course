"""Score locked rankings, paired scene outcomes, tie-aware errors and grounding coverage."""
from collections import Counter, defaultdict
import math

import numpy as np

from fiveway_data import DATA, OUT, digest, load, write


ROLES = ("gold", "wrong_side", "addition", "wrong_noun", "both_wrong")
TOL = 1e-9
SEED = 20261125


def point(scores, names, answer):
    ranked = {r: float(scores[names.index(answer[r])]) for r in ROLES}
    maximum = max(ranked.values())
    winners = [r for r in ROLES if maximum-ranked[r] <= TOL]
    choice = winners[0] if len(winners) == 1 else "tie"
    pairwise = {}
    for role in ROLES[1:]:
        gap = ranked["gold"]-ranked[role]
        pairwise[role] = "tie" if abs(gap)<=TOL else ("win" if gap>0 else "loss")
    return dict(top=choice, winner=answer[choice] if choice!="tie" else None, pairwise=pairwise)


def paired(a, b):
    lhs=np.asarray(a, dtype=int)
    rhs=np.asarray(b, dtype=int)
    dif=lhs-rhs
    out=dict(gained=int((dif==1).sum()),lost=int((dif==-1).sum()),delta=float(dif.mean()))
    if len(dif)>=10:
        draw=np.random.default_rng(SEED).integers(len(dif),size=(5000,len(dif)))
        out["interval"]=np.quantile(dif[draw].mean(axis=1),[.025,.975]).tolist()
    return out


def summarize(rows, answers, predictions, oracle):
    by_scene=defaultdict(list)
    for r in rows:
        by_scene[r["scene"]].append(r["qid"])
    assert rows and all(len(ids)==2 for ids in by_scene.values())
    methods=list(predictions[rows[0]["qid"]]["scores"])
    scores_by_query={}
    covered=correct_side=gold_pair=gold_order=addition_extra=gold_extra=0
    no_ref_success=covered_success=good_ref_success=0
    for r in rows:
        q=r["qid"]
        a,p=answers[q],predictions[q]
        assert r["candidates"]==p["candidates"] and len(set(p["candidates"]))==5
        assert set(a[k] for k in ROLES)==set(r["candidates"])
        results={m:point(p["scores"][m],p["candidates"],a) for m in methods}
        if oracle:
            op=oracle[q]
            assert op["candidates"]==r["candidates"] and op["selected_side"]==a["side"]
            results["reference_oracle"]=point(op["scores"]["joint"],op["candidates"],a)
        scores_by_query[q]=results
        success=results["joint"]["top"]=="gold"
        if p["selected_side"] is None:
            no_ref_success+=success
            continue
        covered+=1
        covered_success+=success
        right=p["selected_side"]==a["side"]
        correct_side+=right
        good_ref_success+=right and success
        g=p["local_evidence"][r["candidates"].index(a["gold"])]
        add=p["local_evidence"][r["candidates"].index(a["addition"])]
        gold_pair+=bool(g)
        gold_order+=bool(g) and g["factors"][3]==1
        gold_extra+=bool(g) and g["factors"][2]<=.5
        addition_extra+=bool(add) and add["factors"][2]<=.5
    if oracle:
        methods.append("reference_oracle")
    family_results={}
    held={}
    for m in methods:
        top=Counter()
        head=defaultdict(Counter)
        double=[]
        fixed=switched=0
        for scene in sorted(by_scene):
            ids=by_scene[scene]
            winners=[]
            correct=[]
            for q in ids:
                entry=scores_by_query[q][m]
                top[entry["top"]]+=1
                winners.append(entry["winner"])
                correct.append(entry["top"]=="gold")
                for role,outcome in entry["pairwise"].items():
                    head[role][outcome]+=1
            double.append(int(all(correct)))
            if all(w is not None for w in winners):
                fixed+=winners[0]==winners[1]
                switched+=winners[0]!=winners[1]
            family_results.setdefault(scene,{})[m]=dict(both=bool(all(correct)), choices=winners, queries=ids)
        assert sum(top.values())==len(rows)
        held[m]=dict(top1=top["gold"],top_errors={k:top[k] for k in (*ROLES,"tie")},
                     both=sum(double),same_winner=fixed,switched_winner=switched,
                     pairwise={role:{k:v[k] for k in ("win","tie","loss")} for role,v in head.items()})
    for m in methods:
        vals=[family_results[s][m]["both"] for s in sorted(by_scene)]
        other=[family_results[s]["qwen"]["both"] for s in sorted(by_scene)]
        held[m]["paired_vs_qwen"]=paired(vals,other)
        qt=[scores_by_query[r["qid"]][m]["top"]=="gold" for r in rows]
        qb=[scores_by_query[r["qid"]]["qwen"]["top"]=="gold" for r in rows]
        held[m]["top1_gains_vs_qwen"]=sum(x and not y for x,y in zip(qt,qb,strict=True))
        held[m]["top1_losses_vs_qwen"]=sum(y and not x for x,y in zip(qt,qb,strict=True))
    directional=defaultdict(Counter)
    if rows[0]["family"]=="explicit":
        for row in rows:
            side=row["instruction"].split()[2]
            splits=directional[side]
            splits["queries"]+=1
            for m in ("qwen","joint"):
                top=scores_by_query[row["qid"]][m]["top"]
                splits[m+"_correct"]+=top=="gold"
                splits[m+"_addition_first"]+=top=="addition"
    return dict(families=len(by_scene),queries=len(rows),methods=held,
                explicit_direction_breakdown=directional,
                grounding=dict(covered=covered,correct_side=correct_side,covered_success=covered_success,
                               correct_side_success=good_ref_success,fallback_success=no_ref_success,
                               gold_pair_found=gold_pair,gold_order_satisfied=gold_order,
                               extra_old_on_gold=gold_extra,extra_old_on_addition=addition_extra),
                family_results=family_results,query_results=scores_by_query)


def main():
    manifest=DATA/"queries.json"
    qs=load(manifest)
    truth=load(DATA/"answers.json")
    direct=load(OUT/"qwen.json")
    raw=load(OUT/"predictions.json")
    intervention=load(OUT/"oracle.json")
    cohorts=load(DATA/"evaluation_cohorts.json")
    assert digest(manifest)==raw["manifest"]==intervention["manifest"]==direct["manifest_sha256"]
    assert raw["protocol"]==intervention["protocol"]==digest(OUT/"protocol.json")
    assert set(truth)==set(raw["rows"])=={r["qid"] for r in qs}
    assert intervention["oracle"] and not raw["oracle"]
    assert set(intervention["rows"])=={r["qid"] for r in qs if r["source"]=="coco"}
    assert len(direct["rows"])==len(qs) and direct["new_or_reused_scores"]==5*len(qs)
    for r in qs:
        p=raw["rows"][r["qid"]]
        assert all(len(v)==5 and all(math.isfinite(f) for f in v) for v in p["scores"].values())
    result={}
    details={}
    for label, scenes in cohorts.items():
        for family in ("explicit","reference"):
            rows=[r for r in qs if r["scene"] in scenes and r["family"]==family]
            if not rows:
                continue
            for scene in set(r["scene"] for r in rows):
                a,b=[r for r in rows if r["scene"]==scene]
                assert a["candidates"]==b["candidates"] and truth[a["qid"]]["gold"]!=truth[b["qid"]]["gold"]
                if family=="reference":
                    assert a["instruction"]==b["instruction"] and a["reference"]!=b["reference"]
                else:
                    assert a["reference"]==b["reference"] and a["instruction"]!=b["instruction"]
            key=f"{label}/{family}"
            reading=summarize(rows,truth,raw["rows"],intervention["rows"] if label.startswith("natural") else None)
            details[key]={part:reading.pop(part) for part in ("family_results","query_results")}
            result[key]=reading
    write(OUT/"paired_outcomes.json",details)
    write(OUT/"summary.json",dict(manifest_sha256=digest(manifest),protocol_sha256=digest(OUT/"protocol.json"),
         review_sha256=digest(DATA/"visual_review.json"),cohorts_sha256=digest(DATA/"evaluation_cohorts.json"),
         addendum_sha256=digest(OUT/"qc_scope_addendum.json"),unique_families=len({r["scene"] for r in qs}),
         unique_queries=len(qs),raw_qwen_pair_scores=5*len(qs),groups=result))
    for name,rec in result.items():
        print(name, rec["families"],{m:(v["both"],v["top1"]) for m,v in rec["methods"].items()},
              rec["grounding"], flush=True)


if __name__=="__main__":
    main()
