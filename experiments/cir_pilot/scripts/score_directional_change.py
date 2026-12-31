"""Fixed CPU spatial prior on the original MA-CIR candidate and VLM scores."""
import hashlib
import json
import re
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from change_overlay import OVERLAY_SPEC, prepare_overlay
from summarize_validation_statistics import components, paired_interval

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "变化定位_20261123"
OLD = RESULTS / "固定验证_20261118"
DEV = RESULTS / "方案改进_20261118"
KEY = "c423d02baa3cd5a3"
DATA = ROOT / "data/MACIR_dataset/images"
COEFFICIENT = 2.0


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    temp.replace(path)


def direction(text):
    words = set(re.findall(r"\b(left|right|top|bottom)\b", text.casefold()))
    return words.pop() if len(words) == 1 else None


@lru_cache(maxsize=12000)
def centroid(ref, cand):
    with Image.open(DATA / ref) as a, Image.open(DATA / cand) as b:
        mask, _ = prepare_overlay(a.convert("RGB"), b.convert("RGB"))
    weights = np.asarray(mask, dtype=np.float64)
    total = weights.sum()
    if total == 0:
        return (0., 0.)
    h, w = weights.shape
    # A pixel centre at the left/top edge approaches -1, right/bottom approaches +1.
    def centre(line):
        return float(np.dot(line, (np.arange(len(line)) + 0.5) * 2 / len(line) - 1) / total)
    return centre(weights.sum(axis=0)), centre(weights.sum(axis=1))


def describe(rows):
    summary = {"n": len(rows), "families": len({r["family"] for r in rows}), "methods": {}}
    for k in (1, 5, 10):
        base = np.array([int(r["ranks"]["original"] <= k) for r in rows])
        for arm in ("original", "position", "reverse"):
            hits = np.array([int(r["ranks"][arm] <= k) for r in rows])
            delta = hits - base
            summary["methods"].setdefault(arm, {})[f"R@{k}"] = {
                "hits": int(hits.sum()), "percent": float(hits.mean() * 100),
                "gains": int((delta > 0).sum()), "losses": int((delta < 0).sum()),
                "vs_original": paired_interval(delta, [r["family"] for r in rows]),
            }
    return summary


def run(split, source, original, record_dir):
    start = time.perf_counter()
    queries = read(source)
    groups = components(queries, "macir-heldout")
    existing = {r["query_id"]: r for r in read(original)}
    files = {p.name.rsplit("_", 1)[0]: p for p in record_dir.glob("*.json")}
    assert len(files) == 10 * len(queries)
    output = []
    for q, group in zip(queries, groups):
        qid = q["query_id"]
        word = direction(q["relative_caption"])
        prev = existing[qid]["target_rank"]
        ranks = dict.fromkeys(("original", "position", "reverse"), prev)
        candidates = []
        if word:
            for i, item in enumerate(q["top100"][:10]):
                name = item["image"]
                rec = read(files[f"{qid}_{i:03d}"])
                assert rec["status"] == "ok" and rec["config_hash"] == KEY
                assert (rec["reference"], rec["candidate"]) == (q["reference_image"], name)
                raw = rec["parsed"]; margin = raw["yes_logit"] - raw["no_logit"]
                x,y = centroid(q["reference_image"], name)
                geom = {"left": -x, "right": x, "top": -y, "bottom": y}[word]
                candidates.append({"image": name, "original": margin, "position": margin+COEFFICIENT*geom,
                                   "reverse": margin-COEFFICIENT*geom, "centroid_xy": [x,y]})
            for arm in ranks:
                ordered = sorted(candidates, key=lambda c: c[arm], reverse=True)
                names = [c["image"] for c in ordered]
                if q["target_image"] in names:
                    ranks[arm] = 1 + names.index(q["target_image"])
            assert ranks["original"] == prev, (qid, ranks, prev)
        output.append({"qid":qid, "family":group, "direction":word, "ranks":ranks,
                       "top10_scores_when_active": candidates})
    targeted = [r for r in output if r["direction"]]
    stats = {"whole":describe(output), "directional":describe(targeted),
             "directions": dict(Counter(r["direction"] for r in targeted)),
             "wall_seconds": time.perf_counter()-start, "source_sha256":hashlib.sha256(source.read_bytes()).hexdigest()}
    save(OUT / f"directional_{split}.json", {"summary": stats, "rows": output})
    print(split, len(targeted), [stats["directional"]["methods"][a]["R@1"]["hits"] for a in ranks], flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    plan = {"split_order": ["development292","previously_observed_holdout1621"], "run_both_regardless_of_sign": True,
            "scope": "Each query having exactly one distinct whole-word left/right/top/bottom activates a signed centroid. No direction or conflicting directions retain the exact original ranking. No annotation fields used in prediction.",
            "rule": "Original Yes-No logit margin plus coefficient times normalized signed centroid of the RGB change mask. Also report subtracting the same term as a reverse-direction control. No threshold or weight search.",
            "coefficient": COEFFICIENT, "mask": OVERLAY_SPEC,
            "endpoints": "R@1 primary on triggered and full queries; R@5/10 secondary, stable ties in original LinCIR order; paired source-family bootstrap.",
            "prior_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    plan_path = OUT / "directional_plan.json"
    if plan_path.exists() and read(plan_path) != plan:
        raise ValueError("Spatial prior plan changed")
    save(plan_path, plan)
    run("dev", RESULTS/"development/lincir_rankings.json", DEV/"conservative292/direct_pure_rankings.json",
        DEV/"vlm292/direct"/KEY/"records")
    run("holdout", OLD/"baselines/macir_heldout/lincir_rankings.json", OLD/"macir-heldout/direct"/KEY/"direct_pure_rankings.json",
        OLD/"macir-heldout/direct"/KEY/"records")
