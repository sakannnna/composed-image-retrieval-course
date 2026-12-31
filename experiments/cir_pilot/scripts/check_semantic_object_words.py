"""Negative control: reassign object phrases between queries while preserving edit roles."""
import argparse
from pathlib import Path
import numpy as np

from evaluate_semantic_change import OUT, read, save, file_sha, inputs, ranks
from summarize_validation_statistics import paired_interval


def run(split):
    rows=read(OUT/f"parsed_{split}.json")
    n=len(rows)
    with np.load(OUT/f"text_{split}.npz",allow_pickle=False) as txt:
        lookup=dict(zip(txt["prompts"].tolist(),txt["features"].astype(np.float32)))
    with np.load(OUT/("embeddings.npz" if split=="dev" else f"embeddings_{split}.npz"),allow_pickle=False) as im:
        delta=10*(im["local_candidate"].astype(np.float32)-im["local_ref"].astype(np.float32))
    terms=np.zeros((n,delta.shape[-1]),np.float32);groups={}
    for i,row in enumerate(rows):
        signed=[sign*lookup[row[k]] for k,sign in (("old",-1),("new",1)) if row[k]]
        if signed:
            terms[i]=np.mean(signed,axis=0)
            key=row["operation"],bool(row["old"]),bool(row["new"])
            groups.setdefault(key,[]).append(i)
    if split=="fisd":
        original=read(OUT/"score_fisd.json")
        base=np.asarray(original["margins_target_minus_distractor"]["base"])
        answers=read(OUT/"fisd_answers.json")
        target=np.array([r["positive_index"] for r in answers]);idx=np.arange(n)
        families=np.array([r["source_reference"] for r in answers])
        def hits(signal):
            return (base+signal[idx,target]-signal[idx,1-target]>0).astype(int)
        expected=original["summary"]["all"]["methods"]["local"]["strict_wins"]
    else:
        data=inputs(split)
        assert data["qids"]==[r["qid"] for r in rows]
        families=data["families"]
        def hits(signal):
            return (ranks(data["base"]+signal,data["target"],data["tail"])==1).astype(int)
        expected=read(OUT/f"score_{split}.json")["summary"]["all"]["methods"]["local"]["r1"]
    proper=hits(np.einsum("ikj,ij->ik",delta,terms))
    assert proper.sum()==expected
    rng=np.random.default_rng(20261123)
    placebo=[]; changed=[]
    for _ in range(100):
        source=np.arange(n)
        for ids in groups.values():
            if len(ids)<2:continue
            order=rng.permutation(ids)
            source[order]=np.roll(order,1)
        shuffled=terms[source]
        changed.append(int(np.any(terms!=shuffled,axis=1).sum()))
        placebo.append(hits(np.einsum("ikj,ij->ik",delta,shuffled)))
    values=np.stack(placebo)
    counts=values.sum(axis=1)
    result={"n":n,"scored":int(sum(map(len,groups.values()))),"proper_hits":int(proper.sum()),"proper_mean_pct":100*proper.mean(),
            "placebo_mean_hits":float(counts.mean()),"placebo_min_max":[int(counts.min()),int(counts.max())],
            "placebo_quantile_hits":np.quantile(counts,[.025,.5,.975]).tolist(),"placebo_runs_meeting_proper":int((counts>=proper.sum()).sum()),
            "mean_queries_with_different_phrase_vector":float(np.mean(changed)),
            "paired_proper_vs_average_placebo":paired_interval(proper-values.mean(axis=0),families),
            "replicate_hits":counts.tolist(),"metric":"strict correct target over official hard negative" if split=="fisd" else "top-one across original retrieval pool"}
    save(OUT/f"object_word_control_{split}.json",result)
    print(split,proper.sum(),round(counts.mean(),2),counts.min(),counts.max(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split",choices=("plan","dev","holdout","fisd"));name=p.parse_args().split
    plan={"scope":"Negative control designed after inspecting aggregate development results, before either holdout or external FISD evaluation.",
          "protocol":"100 cyclic derangements within parsed operation and role slots present (source only / target only / both). Shuffle text vectors as complete instructions, preserve baseline, images, visual windows and coefficient, abstain on unparsed queries. Duplicate noun pairs in different queries can still yield identical terms. Same PCG64 seed 20261123. Compare proper score to all runs and source-family bootstrap mean counterfactual per query.",
          "script_sha256":file_sha(Path(__file__))}
    dest=OUT/"object_word_control_plan.json"
    if dest.exists():assert read(dest)==plan
    else:save(dest,plan)
    if name!="plan":run(name)
