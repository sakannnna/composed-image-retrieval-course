"""Prepare blinded FISD-change pairs, then score signed visual differences with frozen methods."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image

from change_overlay import prepare_overlay
from evaluate_semantic_change import semantic_features, file_sha
from prepare_semantic_change import OUT, parse, prompt
from score_change_operation import edge_strength, operation
from score_directional_change import direction, RESULTS, read, save
from summarize_validation_statistics import paired_interval


DATA=RESULTS.parent/"data/FISD/change"
ANNOT=DATA/"change_triplets_200.json"
MANIFEST=OUT/"fisd_blind_manifest.json"
ANSWERS=OUT/"fisd_answers.json"


def prepare(link_images):
    anno=read(ANNOT)
    assert len(anno)==200
    # Select the positions prior to scoring and counterbalance the two slots.
    random=np.random.default_rng(20261123)
    slots=random.permutation(np.repeat([0,1],100))
    rows=[];answers=[];roles=[]
    for i,item in enumerate(anno):
        qid=i+1
        original=[item["hard_negative_image"]]*2
        original[slots[i]]=item["target_image"]
        filenames=[item["reference_image"],*original]
        folder=DATA/"blind"/f"{qid:03d}"
        aliases=[folder/(prefix+Path(f).suffix.lower()) for prefix,f in zip(("ref","a","b"),filenames)]
        if link_images:
            folder.mkdir(parents=True,exist_ok=True)
            for orig,alias in zip(filenames,aliases):
                src=DATA/orig
                assert src.resolve().is_relative_to(DATA.resolve()) and src.is_file(),src
                if not alias.exists(): os.link(src,alias)
                assert os.path.samefile(alias,src)
        rows.append({"query_id":qid,"relative_caption":item["instruction"],"reference_path":str(aliases[0].resolve()),
                     "candidate_paths":[str(x.resolve()) for x in aliases[1:]]})
        answers.append({"query_id":qid,"positive_index":int(slots[i]),"source_reference":item["reference_image"]})
        op,old,new=parse(item["instruction"])
        roles.append({"qid":qid,"operation":op,"instruction":item["instruction"],"old":prompt(old),"new":prompt(new)})
    plan={"source_revision":"71bc5c6407f5f4cf5100520b369dd2e6d2675f37","category":"change, all 200 official pairs",
          "annotation_sha256":file_sha(ANNOT),"labels":"Reference plus official positive and hard negative, randomized and balanced across two slots, inputs use neutral aliases. No 600-image gallery ranking.",
          "primary":"Count strict positive logit advantage, ties retained separately; also half credit for whole pairs with tie. Compare fixed local semantic term vs previous two-cue score.",
          "controls":"Raw VLM, previous fusion, full-frame delta, reversed local direction, local after only, development-calibrated two features; unchanged parser, weights and image crop."}
    if (OUT/"fisd_plan.json").exists():assert read(OUT/"fisd_plan.json")==plan
    save(OUT/"fisd_plan.json",plan);save(MANIFEST,{"rows":rows});save(ANSWERS,answers)
    save(OUT/"parsed_fisd.json",roles);save(OUT/"text_prompts_fisd.json",sorted({r[k] for r in roles for k in ("old","new") if r[k]}))
    print("FISD",len(rows),"with object roles",sum(bool(r["old"] or r["new"]) for r in roles),"images linked",link_images,flush=True)


def previous_terms(q,image0,image1):
    word=direction(q);op=operation(q)
    if not word and not op:return 0.
    with Image.open(image0) as aa,Image.open(image1) as bb:
        a,b=aa.convert("RGB"),bb.convert("RGB")
    mask,_=prepare_overlay(a,b)
    weights=np.asarray(mask,dtype=np.float32)
    result=0.
    if word and weights.sum():
        w=weights.astype(np.float64); total=w.sum()
        def coordinate(marginal):
            return np.dot(marginal,2*(np.arange(len(marginal))+.5)/len(marginal)-1)/total
        x,y=coordinate(w.sum(0)),coordinate(w.sum(1))
        result+=2*{"left":-x,"right":x,"top":-y,"bottom":y}[word]
    if op:
        before=np.sum(weights*edge_strength(a,mask.size),dtype=np.float64)
        after=np.sum(weights*edge_strength(b,mask.size),dtype=np.float64)
        result+=2*(1 if op=="add" else -1)*(after-before)/(before+after+1e-12)
    return float(result)


def score():
    # Consume per-candidate image evidence before opening the answer key.
    rows=read(MANIFEST)["rows"]; qids=[r["query_id"] for r in rows]; candidates=[r["candidate_paths"] for r in rows]
    roles={str(r["qid"]):r for r in read(OUT/"parsed_fisd.json")}
    g,l,a,covered=semantic_features("fisd",roles,qids,candidates)
    olddata=read(OUT/"qwen_fisd.json")
    oldrows=olddata["rows"]
    raw=np.asarray([r["margins"] for r in oldrows],float)
    assert [r["query_id"] for r in oldrows]==qids and raw.shape==(200,2) and np.isfinite(raw).all()
    assert [r["candidates"] for r in oldrows]==candidates
    old=raw+np.array([[previous_terms(r["relative_caption"],r["reference_path"],c) for c in r["candidate_paths"]] for r in rows])
    model=read(OUT/"dev_calibration.json")
    assert model["plan_sha256"]==file_sha(OUT/"semantics_plan.json")
    wg,wl=model["weights_global_local"]
    arms={"qwen":raw,"base":old,"local":old+l,"global":old+g,"reverse":old-l,"after":old+a,"trained":old+wg*g+wl*l}
    key=read(ANSWERS)
    assert qids==[r["query_id"] for r in key]
    target=np.array([r["positive_index"] for r in key]); families=np.array([r["source_reference"] for r in key])
    assert len(set(families))==200
    diff={k:s[np.arange(200),target]-s[np.arange(200),1-target] for k,s in arms.items()}
    result={}
    for group,active in (("all",np.ones(200,bool)),("parsed",covered>0),("unparsed",covered==0)):
        n=int(active.sum())
        if not n:continue
        groupdata={}
        for k,ds in diff.items():
            dif=ds[active]; baseline=diff["base"][active]
            delta=(dif>0).astype(int)-(baseline>0).astype(int)
            groupdata[k]={"strict_wins":int((dif>0).sum()),"ties":int((dif==0).sum()),"losses":int((dif<0).sum()),
                          "half_tie_pct":float(((dif>0)+.5*(dif==0)).mean()*100),
                          "gained_over_base":int((delta>0).sum()),"lost_vs_base":int((delta<0).sum()),
                          "paired_vs_base":paired_interval(delta,families[active])}
        result[group]={"n":n,"methods":groupdata}
    save(OUT/"score_fisd.json",{"summary":result,"query_ids":qids,"margins_target_minus_distractor":{k:v.tolist() for k,v in diff.items()},
                                   "calibration_sha256":file_sha(OUT/"dev_calibration.json")})
    print("FISD", {k:(v["strict_wins"],v["ties"]) for k,v in result["all"]["methods"].items()})


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("action",choices=("protocol","link","score"));mode=ap.parse_args().action
    if mode=="score":score()
    else:prepare(mode=="link")
