"""Keep the previous shortlist and replace only the two windows for its three role checks."""
import argparse
from collections import Counter

import numpy as np
from PIL import Image
import torch

from conditional_instance_review import OUTPUT as PRIOR, inputs, known_outcomes
from instance_edit_data import load, write
from instance_replace_probe import VisualEncoder
from locate_reference_instances import DEST, SPLITS, key_for


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def overlap(a, b):
    return np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()


def centre(box):
    return (box[:2] + box[2:]) / 2


def separated(pair, axis):
    a, b = pair
    shared = overlap(a, b)
    gap = centre(b)[axis] - centre(a)[axis]
    width = min(a[2+axis] - a[axis], b[2+axis] - b[axis])
    return shared / (area(a) + area(b) - shared) <= .35 and gap > .2 * width


def select_boxes(original, proposed, side, *, allow_larger=False):
    if len(proposed) != 2:
        return original, ["no_pair"] * 2
    axis = int(side in ("top", "bottom"))
    ordered = sorted(map(np.array, proposed), key=lambda b: centre(b)[axis])
    if not separated(ordered, axis):
        return original, ["ambiguous_pair"] * 2
    reverse = side in ("right", "bottom")
    selected, reasons = [], []
    for coarse, raw in zip(original, ordered[::-1] if reverse else ordered, strict=True):
        pad = .1 * (raw[2:] - raw[:2])
        rect = np.clip(np.r_[raw[:2] - pad, raw[2:] + pad], 0, 1)
        reason = "grounded"
        if overlap(raw, coarse) < .2 * min(area(raw), area(coarse)):
            reason = "weak_overlap"
        elif not allow_larger and area(rect) >= area(coarse):
            reason = "not_tighter"
        reasons.append(reason)
        selected.append(tuple(rect) if reason == "grounded" else tuple(coarse))
    ordered_final = [np.array(b) for b in (selected[::-1] if reverse else selected)]
    if not separated(ordered_final, axis):
        return original, ["ambiguous_refinement"] * 2
    return selected, reasons


def size_control(orig, refined):
    boxes = []
    for old, new in zip(orig, refined, strict=True):
        if tuple(old) == tuple(new):
            boxes.append(tuple(old))
            continue
        size = np.subtract(new[2:], new[:2])
        start = np.clip(centre(np.array(old)) - .5 * size, 0, 1-size)
        boxes.append(tuple(np.r_[start, start + size]))
    return boxes


def evidence(encoder, paths, boxes, old, new):
    target, other = boxes
    before, kept = (encoder.cache[paths[0], b] for b in boxes)
    values = []
    for candidate in paths[1:]:
        after, untouched = (encoder.cache[candidate, b] for b in boxes)
        delta = after - before
        values.append([float(-delta @ old), float(delta @ new), float(kept @ untouched - before @ after)])
    return np.array(values)


def review(records, scores, values):
    order = np.argsort(-np.asarray(scores), kind="stable").tolist()
    incumbent = order[0]
    return next((i for i in order if (i == incumbent or records[i]["nearby"]) and min(values[i]) > 0), incumbent)


def score_row(encoder, texts, item, prior, *, allow_larger=False):
    q, folder, _, fixed = item
    candidates = q["candidates"]
    records = prior["records"]
    assert (q["qid"], q["reference"], candidates) == (prior["qid"], prior["reference"], [r["image"] for r in records])
    paths = [folder / f for f in [q["reference"], *candidates]]
    key = key_for(paths[0], q["old"])
    located = load(DEST / "locations" / (key + ".json"))
    original = [tuple(b) for b in q["boxes"]]
    new, reasons = select_boxes(original, located["boxes"], q["side"], allow_larger=allow_larger)
    control = size_control(original, new)
    variants = {"coarse":original, "automatic":new, "size_control":control}
    encoder.prepare((p, b) for p in paths for pair in variants.values() for b in pair)
    raw = {k:evidence(encoder, paths, boxes, texts[q["old"]], texts[q["new"]]) for k, boxes in variants.items()}
    archived = np.array([r["evidence"] for r in records])
    discrepancy = float(np.abs(archived - raw["coarse"]).max())
    assert discrepancy < .002, (q["qid"], discrepancy)
    # Carry over archived rounding for existing windows. Equal coordinates give exactly zero change.
    values = {k:archived + (v - raw["coarse"]) for k, v in raw.items()}
    picks = {k:review(records, fixed, v) for k, v in values.items()}
    assert picks["coarse"] == prior["picks"]["conditional"]
    with Image.open(paths[0]) as im:
        wh = im.size
    return dict(qid=q["qid"], reference=q["reference"], reference_path=str(paths[0].resolve()), side=q["side"],
                old=q["old"], new=q["new"], instruction=q["instruction"], candidates=candidates, size=wh,
                reference_key=key, acceptance=reasons, boxes=variants, picks=picks,
                values={k:v.tolist() for k,v in values.items()}, max_coarse_difference=discrepancy)


def summarize(split, rows):
    # known_outcomes checks the original image order when joining MA-CIR metadata.
    shell = [{**r, "records":[{"image":x} for x in r["candidates"]]} for r in rows]
    metrics = {v:Counter() for v in rows[0]["picks"]}
    accepted = {}
    winners = {}
    for r, (gold, add, swap) in zip(rows, known_outcomes(split, shell), strict=True):
        prior = r["candidates"][r["picks"]["coarse"]]
        r["target"] = gold
        for b, reason in zip(r["boxes"]["coarse"], r["acceptance"]):
            accepted[r["reference_key"],tuple(b)] = reason
        labels = {}
        for method, ix in r["picks"].items():
            top = r["candidates"][ix]
            label = "correct" if top == gold else ("addition" if top in add and top not in swap else
                    "opposite" if top in swap and top not in add else "other_or_unknown")
            m = metrics[method]
            m[label] += 1
            m["changed"] += int(top != prior)
            m["gains"] += int(top == gold and prior != gold)
            m["losses"] += int(top != gold and prior == gold)
            winners.setdefault((method,r["reference"]),[]).append((r["side"],top == gold))
            labels[method] = label
        r["outcomes"] = labels
    for (method,_), group in winners.items():
        if len(group) == 2 and {i[0] for i in group} in ({"left","right"},{"top","bottom"}):
            metrics[method]["paired"] += 1
            metrics[method]["both"] += int(all(i[1] for i in group))
    return dict(n=len(rows), methods=metrics, distinct_coarse_windows=Counter(accepted.values()))


def main(dev_area_check):
    torch.set_num_threads(3)
    torch.manual_seed(20261118)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    encoder = VisualEncoder()
    splits = ("dev",) if dev_area_check else SPLITS
    output = DEST / "开发集面积消融" if dev_area_check else DEST
    batches = {s:list(inputs(s)) for s in splits}
    texts = encoder.text(q[k] for batch in batches.values() for q,*_ in batch for k in ("old","new"))
    summary = {}
    for split, batch in batches.items():
        prior = load(PRIOR / f"predictions_{split}.json")
        rows = [score_row(encoder, texts, item, prev, allow_larger=dev_area_check)
                for item, prev in zip(batch, prior, strict=True)]
        write(output / f"predictions_{split}.json", rows)
        summary[split] = summarize(split, rows)
        write(output / f"audit_{split}.json", rows)
        print(split, summary[split], flush=True)
    write(output / "summary.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--dev-area-check", action="store_true",
                     help="Development-only follow-up: allow boxes larger than the old crop.")
    main(cli.parse_args().dev_area_check)
