"""Evaluate the frozen selectors and preservation check on identical candidate sets."""
import argparse
from collections import defaultdict

import numpy as np

from evaluate_semantic_change import inputs, ranks, semantic_features
from external_semantic_change import ANSWERS, MANIFEST, previous_terms
from prepare_semantic_change import SOURCES
from region_choice import CONTEXT_WEIGHT, OUT, PREVIOUS, SPLITS, digest, freeze, load_blind, save_arrays
from score_directional_change import read, save
from summarize_validation_statistics import paired_interval


METHODS = ("pixel", "noun", "outside", "center", "rotated", "full_context")
PAIRS = (("noun", "pixel"), ("outside", "noun"), ("outside", "pixel"),
         ("noun", "center"), ("noun", "rotated"), ("outside", "full_context"), ("full_context", "noun"))


def matched_operations(split, index, roles, scores, target, families):
    """Post-hoc task diagnostic, retaining only pairs that were already scored."""
    by_reference_and_word = defaultdict(list)
    rows = read(SOURCES[split])
    assert index["query_ids"] == [r["query_id"] for r in rows]
    for i, (photo, role) in enumerate(zip(index["references"], roles)):
        if role["new"] and role["operation"] in ("add", "replace") and target[i] >= 0:
            by_reference_and_word[(photo, role["new"])].append(i)
    records = []
    for (photo, word), ids in by_reference_and_word.items():
        for a in (i for i in ids if roles[i]["operation"] == "add"):
            for r in (i for i in ids if roles[i]["operation"] == "replace"):
                added, replaced = rows[a]["target_image"], rows[r]["target_image"]
                pool_a, pool_r = index["candidates"][a], index["candidates"][r]
                if added == replaced or added not in pool_r or replaced not in pool_a:
                    continue
                assert str(families[a]) == str(families[r])
                margins = {}
                for method in ("pixel", "noun", "outside"):
                    s = scores[method]
                    margins[method] = [float(s[a, target[a]] - s[a, pool_a.index(replaced)]),
                                       float(s[r, target[r]] - s[r, pool_r.index(added)])]
                records.append({"reference": photo, "family": str(families[a]), "new_prompt": word,
                                "add_id": roles[a]["qid"], "replace_id": roles[r]["qid"],
                                "target_add": added, "target_replace": replaced, "margins_add_replace": margins})
    summary = {}
    for method in ("pixel", "noun", "outside"):
        margins = np.array([row["margins_add_replace"][method] for row in records]).reshape(-1, 2)
        summary[method] = {"both_strictly_correct": int((margins > 0).all(axis=1).sum()),
                           "only_add_correct": int(((margins[:, 0] > 0) & (margins[:, 1] <= 0)).sum()),
                           "only_replace_correct": int(((margins[:, 1] > 0) & (margins[:, 0] <= 0)).sum()),
                           "neither_correct": int((margins <= 0).all(axis=1).sum()),
                           "any_tie": int((margins == 0).any(axis=1).sum())}
    save(OUT / f"operation_pairs_{split}.json", {
        "status": "Exploratory slice after scoring. Match exact reference and parsed new-object phrase, different official targets, both targets already in both original top tens. Repeated images and instructions are permitted; counts describe query pairs.",
        "n_pairs": len(records), "n_references": len({x["reference"] for x in records}),
        "n_families": len({x["family"] for x in records}),
        "n_image_triplets": len({(x["reference"], x["target_add"], x["target_replace"]) for x in records}),
        "methods": summary, "pairs": records,
    })


def source_scores(split):
    index, roles, _ = load_blind(split)
    prior = read(PREVIOUS / f"score_{split}.json")
    qids = np.asarray(index["query_ids"])
    weights = np.tile(read(PREVIOUS / "dev_calibration.json")["weights_global_local"], (len(qids), 1))
    if split == "fisd":
        rows = read(MANIFEST)["rows"]
        raw = read(PREVIOUS / "qwen_fisd.json")["rows"]
        assert np.array_equal(qids, [r["query_id"] for r in rows]) and np.array_equal(qids, [r["query_id"] for r in raw])
        assert [r["candidate_paths"] for r in rows] == [r["candidates"] for r in raw] == index["candidates"]
        assert [r["reference_path"] for r in rows] == index["references"]
        g, l, _, coverage = semantic_features(split, {str(r["qid"]): r for r in roles}, qids, index["candidates"])
        base = np.array([r["margins"] for r in raw]) + np.array([
            [previous_terms(r["relative_caption"], r["reference_path"], c) for c in r["candidate_paths"]] for r in rows])
        data = {"base": base, "X": np.stack((g, l), axis=-1), "coverage": coverage}
    else:
        data = inputs(split)
        assert np.array_equal(qids, data["qids"])
        if split == "dev":
            uses = np.zeros(len(qids), int)
            for fold in prior["folds"]:
                included = np.isin(data["families"], fold["families"])
                weights[included] = fold["weights"]
                uses += included
            assert (uses == 1).all()
    return index, roles, prior, weights, data


def predictions(features, data, weights):
    base = data["base"]
    g, l = data["X"][:, :, 0], data["X"][:, :, 1]
    global_term = weights[:, :1] * g
    local_weight = weights[:, 1:]
    pixel = base + global_term + local_weight * l
    result = {"pixel": pixel}
    for selector in ("noun", "center", "rotated"):
        choice = features[f"choice_{selector}"]
        local = np.where(choice == 0, l, features[f"local_{selector}"])
        result[selector] = base + global_term + local_weight * local
    active = features["covered"][:, None]
    result["outside"] = result["noun"] + np.where(active, CONTEXT_WEIGHT * (features["outside_cos"] - 1.), 0.)
    result["full_context"] = result["noun"] + np.where(active, CONTEXT_WEIGHT * (features["full_cos"] - 1.), 0.)
    assert set(METHODS) == set(result)
    for s in result.values():
        assert np.isfinite(s).all()
        assert np.array_equal(s[~active[:, 0]], pixel[~active[:, 0]])
    return result


def evaluate(split):
    protocol = freeze()
    feature_file = OUT / f"regions_{split}.npz"
    metadata = read(OUT / f"features_{split}.json")
    assert digest(feature_file) == metadata["features_sha256"] and protocol == metadata["protocol_sha256"]
    with np.load(feature_file) as f:
        features = dict(f)
    index, roles, prior, weights, data = source_scores(split)
    qids, active = features["qids"], features["covered"]
    assert np.array_equal(qids, index["query_ids"]) and np.array_equal(qids, prior["query_ids"])
    assert np.array_equal(active, data["coverage"] > 0)
    scores = predictions(features, data, weights)
    n = len(qids)
    metrics, judgement = {}, {}
    if split == "fisd":
        key = read(ANSWERS)
        assert np.array_equal(qids, [r["query_id"] for r in key])
        target = np.asarray([r["positive_index"] for r in key])
        families = np.asarray([r["source_reference"] for r in key])
        assert len(set(families)) == n == 200
        for method, s in scores.items():
            margin = s[np.arange(n), target] - s[np.arange(n), 1 - target]
            metrics[method] = margin
            judgement[method] = margin > 0.
        assert np.allclose(metrics["pixel"], prior["margins_target_minus_distractor"]["trained"], rtol=0, atol=1.e-10)
        assert np.array_equal(np.sign(metrics["pixel"]), np.sign(prior["margins_target_minus_distractor"]["trained"]))
    else:
        target, families = data["target"], data["families"]
        for method, s in scores.items():
            rank = ranks(s, target, data["tail"])
            metrics[method] = rank
            judgement[method] = rank == 1
        assert np.array_equal(metrics["pixel"], prior["ranks"]["trained"])
        assert all(np.array_equal(v <= 10, metrics["pixel"] <= 10) for v in metrics.values())
    groups = {"all": np.ones(n, bool), "parsed": active, "unparsed": ~active}
    for op in ("add", "remove", "replace"):
        groups[op] = active & np.array([r["operation"] == op for r in roles])
    table = {}
    for name, subset in groups.items():
        if not subset.any():
            continue
        summary = {}
        for method in METHODS:
            value = metrics[method][subset]
            if split == "fisd":
                summary[method] = {"correct": int((value > 0).sum()), "tie": int((value == 0).sum()),
                                   "incorrect": int((value < 0).sum()), "half_tie_pct": float(100 * ((value > 0) + .5 * (value == 0)).mean())}
            else:
                summary[method] = {f"r{k}": int((value <= k).sum()) for k in (1, 5, 10)}
        changed = (features["choice_noun"][subset] > 0)
        table[name] = {"n": int(subset.sum()), "methods": summary, "candidate_boxes_changed": int(changed.sum()),
                       "candidate_pairs": int(changed.size)}
    comparisons = {}
    for newer, old in PAIRS:
        d = judgement[newer].astype(int) - judgement[old].astype(int)
        comparisons[f"{newer}_vs_{old}"] = {
            "gains": int((d > 0).sum()), "losses": int((d < 0).sum()),
            "paired": paired_interval(d, families),
            "gained_ids": qids[d > 0].tolist(), "lost_ids": qids[d < 0].tolist(),
        }
    components = {"base": data["base"], "global_delta": data["X"][:, :, 0], "pixel_local_delta": data["X"][:, :, 1],
                  "wg_wl": weights, "target_index": target, "families": families, "qids": qids}
    save_arrays(OUT / f"scores_{split}.npz", **components, **{f"score_{m}": v for m, v in scores.items()},
                **{f"metric_{m}": v for m, v in metrics.items()})
    save(OUT / f"comparison_{split}.json", {"split": split, "protocol_sha256": protocol,
        "scores_sha256": digest(OUT / f"scores_{split}.npz"), "groups": table, "comparisons": comparisons,
        "previous_calibrated_predictions_matched": True})
    if split != "fisd":
        matched_operations(split, index, roles, scores, target, families)
    print(split, table["all"], flush=True)
    for newer, old in PAIRS[:3]:
        d = comparisons[f"{newer}_vs_{old}"]
        print(newer, "vs", old, d["gains"], d["losses"], d["paired"]["paired_cluster_bootstrap_95_percentile_interval"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", nargs="+", choices=SPLITS)
    for split in parser.parse_args().split:
        evaluate(split)
