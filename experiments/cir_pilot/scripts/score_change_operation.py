"""Exploratory fixed-rule test: can the change in local edge energy help identify additions/removals?"""
from functools import lru_cache
from pathlib import Path
import hashlib
import re
import time

import numpy as np
from PIL import Image

from change_overlay import OVERLAY_SPEC, prepare_overlay
from score_directional_change import DATA, DEV, KEY, OLD, OUT, RESULTS, read, save
from summarize_validation_statistics import paired_interval


ADD = {"add","append","attach","embed","enclose","include","incorporate","insert","put","supplement"}
REMOVE = {"clear","delete","detach","discard","eliminate","erase","exclude","extract","omit","remove","withdraw"}
WEIGHT = 2.0


def operation(text):
    words = re.findall(r"[a-z]+", text.casefold())
    if words[:3] == ["get","rid","of"] or (words and words[0] in REMOVE):
        return "remove"
    if words and words[0] in ADD:
        return "add"
    return None


def edge_strength(im, size):
    image = im.convert("L").resize(size, Image.Resampling.BILINEAR)
    pixels = np.asarray(image, dtype=np.float32)
    gy, gx = np.gradient(pixels)
    return np.hypot(gx, gy)


@lru_cache(maxsize=16000)
def edge_change(ref, cand):
    with Image.open(DATA / ref) as a, Image.open(DATA / cand) as b:
        reference, candidate = a.convert("RGB"), b.convert("RGB")
    mask, _ = prepare_overlay(reference,candidate)
    weights = np.asarray(mask, dtype=np.float32)
    before = np.sum(weights*edge_strength(reference,mask.size), dtype=np.float64)
    after = np.sum(weights*edge_strength(candidate,mask.size), dtype=np.float64)
    return (after-before)/(after+before+1e-12)


def evaluate(rows):
    sample = {"n":len(rows), "methods":{}}
    for m in ("original", "position", "edge", "reverse"):
        hit = [int(r["ranks"][m]==1) for r in rows]
        base = [int(r["ranks"]["position"]==1) for r in rows]
        delta = [a-b for a,b in zip(hit,base)]
        sample["methods"][m] = {"hits":sum(hit), "R5_hits":sum(r["ranks"][m]<=5 for r in rows),
                                    "delta_vs_position":paired_interval(delta, [r["family"] for r in rows]),
                                    "gains":delta.count(1), "losses":delta.count(-1)}
    return sample


def run(split, ranking, old_scores):
    start = time.perf_counter()
    geom = {r["qid"]:r for r in read(OUT / f"directional_{split}.json")["rows"]}
    files = {p.name.rsplit("_",1)[0]:p for p in old_scores.glob("*.json")}
    rows = []
    for query in read(ranking):
        qid, ref, target = query["query_id"],query["reference_image"],query["target_image"]
        g = geom[qid]
        prior = g["ranks"]["position"]
        ranks = {"original":g["ranks"]["original"],"position":prior,"edge":prior,"reverse":prior}
        action = operation(query["relative_caption"])
        if action:
            geom_scores = {c["image"]:c["position"] for c in g["top10_scores_when_active"]}
            head = [s["image"] for s in query["top100"][:10]]
            values = []
            for i, name in enumerate(head):
                if geom_scores:
                    baseline = geom_scores[name]
                else:
                    old = read(files[f"{qid}_{i:03d}"])
                    assert (old["config_hash"],old["reference"],old["candidate"],old["status"]) == (KEY,ref,name,"ok")
                    baseline = old["parsed"]["yes_logit"]-old["parsed"]["no_logit"]
                signed = edge_change(ref,name) * (1 if action=="add" else -1)
                values.append((baseline, baseline + WEIGHT*signed, baseline - WEIGHT*signed))
            for j, m in enumerate(("position","edge","reverse")):
                order = sorted(range(10), key=lambda i:values[i][j], reverse=True)
                if target in head:
                    ranks[m] = order.index(head.index(target))+1
            assert ranks["position"] == prior
        rows.append({"qid":qid, "operation":action, "family":g["family"], "ranks":ranks})
    assert len(rows) == len(geom)
    summary={"whole":evaluate(rows), "active": evaluate([r for r in rows if r["operation"]]),
             **{op:evaluate([r for r in rows if r["operation"]==op]) for op in ("add","remove")}}
    save(OUT / f"edge_{split}.json", {"summary":summary,"rows":rows,"wall_seconds":time.perf_counter()-start})
    print(split, len(rows), {k:[v["n"],v["methods"]["position"]["hits"],v["methods"]["edge"]["hits"]] for k,v in summary.items()}, flush=True)


if __name__ == "__main__":
    plan={"protocol":"Exploratory after inspecting original direction-rule errors, including q647. Freeze once for dev and already observed holdout, report both signs unconditionally. No coefficient or rule search.",
          "operation":"First word belongs to additive/removal sets, also match leading get rid of. Unmatched rows keep existing position score.",
          "add":sorted(ADD),"remove":sorted(REMOVE),"alpha":OVERLAY_SPEC, "weight":WEIGHT,
          "signal":"Use the same spatial-difference alpha as weights. Luminance to the working size (bilinear), mean-gradient magnitude from centered finite differences. e=(weighted candidate edge energy minus weighted reference energy)/(sum of energies+1e-12). Score = existing directional VLM result plus 2*e for add, minus 2*e for remove. Reverse is a negative control. Original top ten only.",
          "sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    dest=OUT/"edge_plan.json"
    if dest.exists():
        assert read(dest)==plan
    else:
        save(dest,plan)
    run("dev", RESULTS/"development/lincir_rankings.json", DEV/"vlm292/direct"/KEY/"records")
    run("holdout", OLD/"baselines/macir_heldout/lincir_rankings.json", OLD/"macir-heldout/direct"/KEY/"records")
