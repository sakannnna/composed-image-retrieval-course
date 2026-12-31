"""Paired descriptive uncertainty and candidate ceilings for frozen validation.

Uses completed saved rankings only. No model calls or parameter selection.
Bootstrap units are connected image families (MA-CIR) or connected annotated
reference/positive image IDs (CIRCO), to avoid treating related queries as
independent observations. The finite public annotations define these groups.
"""
import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/固定验证_20261118"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def components(rows, dataset):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    def family(name):
        return name.split("_edit_")[0] if "_edit_" in name else Path(name).stem

    pairs = []
    for r in rows:
        if dataset == "macir-heldout":
            names = [family(r["reference_image"]), family(r["target_image"])]
        else:
            names = [str(r["reference_img_id"])] + [str(n) for n in r["gt_img_ids"]]
        pairs.append(names)
        for n in names:
            union(names[0], n)
    return [find(n[0]) for n in pairs]


def per_query(row, dataset):
    if dataset == "macir-heldout":
        return {f"R@{k}": float(row["target_rank"] <= k) for k in (1, 5, 10)}
    gt = set(row["gt_img_ids"])
    hits = np.asarray([int(n in gt) for n in row["top100"][:50]])
    precisions = hits * np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return {**{f"mAP@{k}": float(precisions[:k].sum() / min(len(gt), k)) for k in (5, 10, 25, 50)},
            "positive_top1": float(row["top100"][0] in gt)}


def paired_interval(delta, groups, seed=20261118):
    lookup = {g: i for i, g in enumerate(sorted(set(groups)))}
    sums = np.zeros(len(lookup))
    counts = np.zeros(len(lookup))
    for value, group in zip(delta, groups):
        j = lookup[group]
        sums[j] += value
        counts[j] += 1
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(lookup), size=(10000, len(lookup)))
    estimates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1) * 100
    low, high = np.quantile(estimates, [0.025, 0.975])
    return {"difference_percentage_points": float(np.mean(delta) * 100),
            "paired_cluster_bootstrap_95_percentile_interval": [float(low), float(high)],
            "clusters": len(lookup), "replicates": 10000,
            "warning": "Few independent annotation components; interval unstable" if len(lookup) < 20 else None}


def analyze(dataset):
    methods = {}
    for mode in ("direct", "direct-edit"):
        summary_path = OUT / dataset / f"{mode}_latest_summary.json"
        if not summary_path.exists():
            continue
        s = read(summary_path)
        if not s.get("all_queries_complete"):
            continue
        run = OUT / dataset / mode / s["config_hash"]
        for name in ("lincir", "direct_pure", "gap0p50"):
            p = run / f"{name}_rankings.json"
            if not p.exists() or (mode == "direct-edit" and name != "direct_pure"):
                continue
            methods["edit_pure" if mode == "direct-edit" else name] = read(p)
    if "lincir" not in methods:
        return {"status": "waiting for complete direct run"}
    baseline = methods["lincir"]
    expected = 1621 if dataset == "macir-heldout" else 220
    assert len(baseline) == expected
    key = "query_id" if dataset == "macir-heldout" else "id"
    ids = [r[key] for r in baseline]
    assert len(set(ids)) == expected
    groups = components(baseline, dataset)
    base_values = [per_query(r, dataset) for r in baseline]
    results = {}
    for name, rows in methods.items():
        lookup = {r[key]: r for r in rows}
        assert set(lookup) == set(ids)
        rows = [lookup[q] for q in ids]
        values = [per_query(r, dataset) for r in rows]
        results[name] = {metric: {"score_percent": float(np.mean([v[metric] for v in values]) * 100),
                                 **paired_interval(np.asarray([v[metric] - b[metric] for v, b in zip(values, base_values)]), groups)}
                         for metric in base_values[0]}
    if dataset == "macir-heldout":
        ceiling = {"R@1_oracle_top10_percent": 100 * sum(r["target_rank"] <= 10 for r in baseline) / expected,
                   "queries_without_target_in_top10": sum(r["target_rank"] > 10 for r in baseline)}
    else:
        counts = [sum(n in set(r["gt_img_ids"]) for n in r["top100"][:10]) for r in baseline]
        ceiling = {"mAP@10_oracle_top10_percent": 100 * float(np.mean([c / min(len(r["gt_img_ids"]), 10) for c, r in zip(counts, baseline)])),
                   "positive_top1_oracle_top10_percent": 100 * sum(c > 0 for c in counts) / expected,
                   "queries_without_annotated_positive_in_top10": sum(c == 0 for c in counts)}
    sizes = collections.Counter(groups)
    return {"status": "complete for listed methods", "n": expected, "cluster_count": len(sizes),
            "largest_cluster_queries": max(sizes.values()), "methods": results, "candidate_ceiling": ceiling}


if __name__ == "__main__":
    result = {"method": "Paired percentile cluster bootstrap of query-weighted means; fixed seed; descriptive uncertainty, not a guarantee of generalization or correction for multiple comparisons.",
              "units": "MA-CIR connected filename families; CIRCO connected reference/annotated-positive image IDs. Unannotated semantic relationships are not observable.",
              "oracle_note": "Candidate ceilings assume perfect reordering of the same ten candidates; these are bounds, not achieved model results.",
              "datasets": {d: analyze(d) for d in ("macir-heldout", "circo-val")}}
    (OUT / "paired_statistics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True))
