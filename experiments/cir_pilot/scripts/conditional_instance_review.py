"""Check three visible consequences of a directional replacement on archived shortlists."""
from collections import Counter, defaultdict
import argparse
from pathlib import Path

import numpy as np
import torch

from instance_edit_data import DATA, OUT, ROOT, load, write
from instance_replace_probe import OPPOSITE, VisualEncoder, role_row
from prepare_semantic_change import SOURCES
from region_choice import IMAGE_DIR


PHOTO = ROOT.parents[1] / "实拍验证"
OUTPUT = PHOTO / "条件复核"
METHODS = ("original", "fixed", "conditional", "without_preservation", "without_pool_gate")


def inputs(split):
    if split in ("dev", "holdout", "new"):
        saved = load(OUT / f"predictions_{split}.json")
        folder = DATA / "images" if split == "new" else IMAGE_DIR
        for i, row in enumerate(saved["rows"]):
            if row["boxes"]:
                assert row["eligible"] and row["side"]
                yield row, folder, saved["scores"]["strong"][i], saved["scores"]["anchored"][i]
    else:
        group = PHOTO / split
        predictions = load(group / "scores/predictions.json")
        for q, prediction in zip(load(group / "queries.json"), predictions, strict=True):
            assert (q["qid"], q["candidates"]) == (prediction["qid"], prediction["candidates"])
            row = role_row(q["qid"], q["instruction"], q["reference"], q["candidates"], Path)
            row["boxes"] = prediction["source_windows"]
            yield row, group / "images", prediction["methods"]["strong"]["scores"], prediction["methods"]["anchored"]["scores"]


def measure(encoder, text_vectors, row, folder, base, fixed):
    reference, *candidates = [folder / name for name in [row["reference"], *row["candidates"]]]
    target, other = map(tuple, row["boxes"])
    views = (target, other, None)
    encoder.prepare((image, box) for image in [reference, *candidates] for box in views)
    original, added = (text_vectors[row[key]] for key in ("old", "new"))
    incumbent = int(np.argmax(fixed))
    lead = candidates[incumbent]
    records = []
    for i, candidate in enumerate(candidates):
        before, kept, full_ref = (encoder.cache[reference, box] for box in views)
        after, untouched, full = (encoder.cache[candidate, box] for box in views)
        full_lead = encoder.cache[lead, None]
        delta = after - before
        evidence = [float(-delta @ original), float(delta @ added), float(kept @ untouched - before @ after)]
        local = 2.5 * float((delta - (untouched - kept)) @ (added - original))
        # Recover the existing location correction with the same crop ordering and vocabulary.
        assert np.isclose(local, fixed[i] - base[i], atol=0.002)
        scene_margin = float(full @ full_lead - min(full @ full_ref, full_lead @ full_ref))
        gap = fixed[incumbent] - fixed[i]
        records.append(dict(image=candidate.name, fixed_gap=gap, scene_margin=scene_margin,
                            nearby=bool(gap <= 1.0 and scene_margin >= 0), evidence=evidence))
    order = np.argsort(-np.array(fixed), kind="stable").tolist()
    picks = {"original": int(np.argmax(base)), "fixed": incumbent}
    for method in METHODS[2:]:
        require_all_roles = method != "without_preservation"
        require_nearby = method != "without_pool_gate"
        picks[method] = incumbent
        for i in order:
            record = records[i]
            evidence = record["evidence"] if require_all_roles else record["evidence"][:2]
            if (not require_nearby or i == incumbent or record["nearby"]) and min(evidence) > 0:
                picks[method] = i
                break
    if picks["conditional"] != incumbent:
        selected = records[picks["conditional"]]
        assert selected["nearby"] and min(selected["evidence"]) > 0 and min(records[incumbent]["evidence"]) <= 0
    return dict(qid=row["qid"], instruction=row["instruction"], reference=row["reference"], side=row["side"],
                old=row["old"], new=row["new"], records=records, picks=picks)


def known_outcomes(split, rows):
    if split in ("dev", "holdout"):
        source = {q["query_id"]: q for q in load(SOURCES[split])}
        # Use annotations only after all predictions have been written.
        meta = load(IMAGE_DIR.parent / "meta_data/macir_meta_full.json")
        additions = defaultdict(set)
        opposites = defaultdict(set)
        for item in meta:
            ref, target = item["reference_image"], item["target_image"]
            if item["condition_type"] == "add":
                additions[ref].add(target)
            elif item["condition_type"] == "replace":
                r = role_row(None, item["relative_caption"], ref, [], Path)
                if r["eligible"] and r["side"]:
                    opposites[ref, r["old"], r["new"], r["side"]].add(target)
        for r in rows:
            q = source[r["qid"]]
            assert (r["reference"], r["instruction"], [v["image"] for v in r["records"]]) == (
                q["reference_image"], q["relative_caption"], [c["image"] for c in q["top100"][:10]])
            yield q["target_image"], additions[r["reference"]], opposites[r["reference"], r["old"], r["new"], OPPOSITE[r["side"]]]
    elif split == "new":
        answers = load(DATA / "answers.json")
        for r in rows:
            a = answers[r["qid"]]
            yield a["target"], {a["addition"]}, {a["swapped_target"]}
    else:
        a = load(PHOTO / split / "answers.json")
        for r in rows:
            target = a["correct"][r["qid"]]
            yield target, {a["addition"]}, set(a["correct"].values()) - {target}


def evaluate(split, rows):
    counts = {m: Counter() for m in METHODS}
    scenes = {m: defaultdict(list) for m in METHODS}
    diagnostics = Counter()
    for r, (target, additions, opposites) in zip(rows, known_outcomes(split, rows), strict=True):
        def outcome(index):
            image = r["records"][index]["image"]
            if image == target:
                return "correct"
            if image in additions and image not in opposites:
                return "addition"
            if image in opposites and image not in additions:
                return "opposite"
            return "other_or_unlabelled"

        prior = r["picks"]["fixed"]
        r["target"] = target
        r["outcomes"] = {m: outcome(i) for m, i in r["picks"].items()}
        for method, index in r["picks"].items():
            label = r["outcomes"][method]
            correct = label == "correct"
            counts[method][label] += 1
            counts[method]["changed"] += int(index != prior)
            counts[method]["gained"] += int(correct and outcome(prior) != "correct")
            counts[method]["lost"] += int(not correct and outcome(prior) == "correct")
            scenes[method][r["reference"]].append(correct)
        if outcome(prior) != "correct":
            match = next((v for v in r["records"] if v["image"] == target), None)
            if match:
                diagnostics["baseline_miss_target_in_pool"] += 1
                diagnostics["gold_close_score"] += int(match["fixed_gap"] <= 1)
                diagnostics["gold_close_appearance"] += int(match["scene_margin"] >= 0)
                diagnostics["gold_nearby"] += int(match["nearby"])
                diagnostics["gold_loses_old"] += int(match["evidence"][0] > 0)
                diagnostics["gold_gains_new"] += int(match["evidence"][1] > 0)
                diagnostics["gold_preserves_other"] += int(match["evidence"][2] > 0)
                diagnostics["gold_all_three"] += int(min(match["evidence"]) > 0)
                diagnostics["gold_within_gates_and_passes"] += int(match["nearby"] and min(match["evidence"]) > 0)
    for m in METHODS:
        counts[m]["paired_both"] = sum(len(items) == 2 and all(items) for items in scenes[m].values())
    return dict(n=len(rows), paired_scenes=sum(len(v) == 2 for v in scenes["fixed"].values()),
                methods=counts, diagnostics=diagnostics)


def main(transfer):
    torch.set_num_threads(3)
    torch.manual_seed(20261118)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    encoder = VisualEncoder()
    splits = ("holdout",) if transfer else ("dev", "new", "01", "02")
    batches = {s: list(inputs(s)) for s in splits}
    text_vectors = encoder.text(row[k] for batch in batches.values() for row, *_ in batch for k in ("old", "new"))
    summary = {}
    for split, batch in batches.items():
        rows = [measure(encoder, text_vectors, *item) for item in batch]
        write(OUTPUT / f"predictions_{split}.json", rows)
        summary[split] = evaluate(split, rows)
        write(OUTPUT / f"audit_{split}.json", rows)
        print(split, summary[split], flush=True)
    write(OUTPUT / ("summary_holdout.json" if transfer else "summary.json"), summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--transfer", action="store_true", help="Apply the same rule to previously observed MA-CIR holdout.")
    main(cli.parse_args().transfer)
