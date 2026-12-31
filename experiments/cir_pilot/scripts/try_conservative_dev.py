"""Replay a small fixed set of conservative reranking rules. CPU, no training.

The rules see only model predictions and retrieval rankings. Dataset targets
are consumed after choosing the order, solely for evaluation. All thresholds
are development explorations, not calibrated confidence levels.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRIAL = ROOT / "results/方案改进_20261118"
POLICIES = {
    "lincir": {"kind": "baseline"},
    "direct_pure": {"kind": "pure"},
    "gap0p25": {"kind": "gap", "min_logit_gain": 0.25},
    "gap0p50": {"kind": "gap", "min_logit_gain": 0.5},
    "gap1p00": {"kind": "gap", "min_logit_gain": 1.0},
    "agreement_guard": {"kind": "agreement"},
    "agreement_gap0p50": {"kind": "agreement_gap", "min_logit_gain": 0.5},
}


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def load(path):
    return json.loads(read(path))


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def metrics(rows):
    n = len(rows)
    return {"n": n,
            **{f"R@{k}": 100 * sum(r["target_rank"] <= k for r in rows) / n for k in (1, 5, 10)},
            "gained_ids": [r["query_id"] for r in rows if r["base_rank"] > 1 and r["target_rank"] == 1],
            "lost_ids": [r["query_id"] for r in rows if r["base_rank"] == 1 and r["target_rank"] > 1],
            "kept_original_order": sum(r["kept_original_order"] for r in rows),
            "vlm_queries_required_by_policy": sum(r["vlm_required"] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-vlm", type=Path, required=True)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source = load(args.source_vlm / "direct_latest_summary.json")
    manifest = load(args.source_vlm / "probe_manifest.json")
    assert source["probe"] == manifest
    ids, k = manifest["query_ids"], manifest["top_k"]
    split = load(ROOT / "results/frozen_split.json")
    assert set(ids) <= set(split["development_ids"]) and not set(ids) & set(split["heldout_ids"])
    folder = ROOT / "results" / ("development" if args.development else "pilot")
    baseline = {r["query_id"]: r for r in load(folder / "lincir_rankings.json")}
    peer = {r["query_id"]: r for r in load(folder / "searle_xl_rankings.json")}
    scores = {r["query_id"]: r for r in source["evaluation"]["rows"]}
    assert set(scores) == set(ids), "Wait until all queries complete"
    records = {}
    for path in (args.source_vlm / "direct" / source["config_hash"] / "records").glob("*.json"):
        rec = load(path)
        if rec["query_id"] in ids:
            key = (rec["query_id"], rec["candidate"])
            assert key not in records
            records[key] = rec
    initial_ids = set(load(ROOT / "results/方案试跑_20261118/vlm100/probe_manifest.json")["query_ids"])
    all_metrics, all_rows = {}, {}
    for name, policy in POLICIES.items():
        rows = []
        for qid in ids:
            q = baseline[qid]
            candidates = manifest["candidates"][str(qid)]
            assert candidates == [r["image"] for r in q["top100"][:k]]
            observed = scores[qid]
            pure = sorted(observed["top_k"], key=lambda c: (-c["semantic_score"] if c["semantic_score"] is not None else float("inf"), c["original_rank"]))
            valid = all(records[(qid, c)]["status"] == "ok" for c in candidates)
            old_name, winner = candidates[0], pure[0]["image"]
            agree = old_name == peer[qid]["top100"][0]["image"]
            gain = None
            if valid:
                old = records[(qid, old_name)]["parsed"]
                new = records[(qid, winner)]["parsed"]
                gain = (new["yes_logit"] - new["no_logit"]) - (old["yes_logit"] - old["no_logit"])
            kind = policy["kind"]
            need_vlm = kind != "baseline" and not (kind in ("agreement", "agreement_gap") and agree)
            keep = (not valid or kind == "baseline" or
                    (kind in ("agreement", "agreement_gap") and agree) or
                    (kind in ("gap", "agreement_gap") and gain < policy["min_logit_gain"] - 1e-6))
            ordered = q["top100"] if keep else pure + q["top100"][k:]
            # Labels are used only after policy decisions above.
            names = [r["image"] for r in ordered[:k]]
            target_rank = names.index(q["target_image"]) + 1 if q["target_image"] in names else q["target_rank"]
            rows.append({**q, "base_rank": q["target_rank"], "target_rank": target_rank,
                         "top100": ordered, "kept_original_order": keep, "vlm_required": need_vlm,
                         "two_retrievers_agree": agree, "new_winner_logit_gain": gain})
        result = {"overall": metrics(rows)}
        for field in ("condition_type", "composition_type"):
            result[field] = {v: metrics([r for r in rows if r[field] == v]) for v in sorted({r[field] for r in rows})}
        if len(ids) == 292:
            result["original100"] = metrics([r for r in rows if r["query_id"] in initial_ids])
            result["additional192"] = metrics([r for r in rows if r["query_id"] not in initial_ids])
        all_metrics[name] = result
        all_rows[name] = rows
        save(args.output_dir / f"{name}_rankings.json", rows)
    pure_lost = set(all_metrics["direct_pure"]["overall"]["lost_ids"])
    pure_gained = set(all_metrics["direct_pure"]["overall"]["gained_ids"])
    for name, result in all_metrics.items():
        byid = {r["query_id"]: r for r in all_rows[name]}
        result["versus_pure"] = {
            "rescued_pure_damage_ids": sorted(q for q in pure_lost if byid[q]["target_rank"] == 1),
            "lost_pure_gain_ids": sorted(q for q in pure_gained if byid[q]["target_rank"] != 1)}
    save(args.output_dir / "metrics.json", all_metrics)
    save(args.output_dir / "run.json", {
        "query_ids": ids, "n": len(ids), "top_k": k, "source_config_hash": source["config_hash"],
        "policies": POLICIES, "new_inference_calls": 0,
        "scope": "development-only; rules explored on original100 then applied unchanged to full292",
        "gap_units": "difference of Yes-minus-No logits, not calibrated probability; accept at least threshold",
        "fallback": "retain entire original LinCIR ranking if policy rejects; otherwise use pure VLM topK and original tail",
        "cost": "vlm_queries_required_by_policy is a cached replay estimate of calls needed by an online gate; all direct scores were actually computed for comparison",
        "caution": "MA-CIR condition labels are descriptive only, never used to route; extra192 is development expansion, not a heldout test"})
    print(json.dumps({n: v["overall"] for n, v in all_metrics.items()}, ensure_ascii=True))


if __name__ == "__main__":
    main()
