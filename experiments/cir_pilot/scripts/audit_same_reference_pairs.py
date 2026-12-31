"""Post-hoc, CPU-only paired-instruction audit of the frozen MA-CIR rankings."""
from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from summarize_validation_statistics import components, paired_interval

OUT = Path(__file__).resolve().parents[1] / "results/固定验证_20261118"
FOLDER = OUT / "macir-heldout"
CONFIGS = {"direct": "c423d02baa3cd5a3", "direct-edit": "ec4ecb59128a66c1"}
METHODS = ("LinCIR", *CONFIGS)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sign(value):
    return int(value > 0) - int(value < 0)


def load_scores(base, base_orders, mode):
    summary = load(FOLDER / f"{mode}_latest_summary.json")
    assert summary["config_hash"] == CONFIGS[mode] and summary["all_queries_complete"]
    assert summary["complete_queries"] == len(base) == summary["expected_queries"]
    folder = FOLDER / mode / CONFIGS[mode]
    ranks_file = folder / "direct_pure_rankings.json"
    rankings = {row["query_id"]: row for row in load(ranks_file)}
    assert set(rankings) == set(base)
    scores = defaultdict(dict)
    probabilities = defaultdict(dict)
    cache_digest = hashlib.sha256()
    near_limit = exact_limit = 0
    for path in sorted((folder / "records").glob("*.json")):
        data = path.read_bytes()
        cache_digest.update(path.name.encode("utf8") + b"\0" + hashlib.sha256(data).digest())
        record = json.loads(data)
        q, image = record["query_id"], record["candidate"]
        assert record["status"] == "ok" and record["config_hash"] == CONFIGS[mode]
        assert q in base and record["reference"] == base[q]["reference_image"]
        assert image in base_orders[q] and image not in scores[q]
        result = record["parsed"]
        margin = result["yes_logit"] - result["no_logit"]
        p = result["yes_probability"]
        assert math.isfinite(margin) and math.isclose(1 / (1 + math.exp(-margin)), p, abs_tol=2e-7)
        scores[q][image] = margin
        probabilities[q][image] = p
        near_limit += min(p, 1-p) <= 1e-6
        exact_limit += p in (0, 1)
    orders = {}
    for q, expected in base_orders.items():
        assert set(scores[q]) == set(expected)
        orders[q] = [item["image"] for item in rankings[q]["top100"][:10]]
        # Python stable sort reproduces the original LinCIR-rank tie breaker.
        assert orders[q] == sorted(expected, key=probabilities[q].get, reverse=True)
    return scores, probabilities, orders, {
        "record_count": sum(map(len, scores.values())), "exact_p_0_or_1": exact_limit,
        "within_1e-6_of_0_or_1": near_limit, "ranking_sha256": digest(ranks_file),
        "record_set_sha256": cache_digest.hexdigest(),
    }


def main():
    baseline = OUT / "baselines/macir_heldout/lincir_rankings.json"
    manifest = load(FOLDER / "probe_manifest.json")
    assert digest(baseline) == manifest["baseline_sha256"]
    rows = load(baseline)
    base = {r["query_id"]: r for r in rows}
    assert len(rows) == len(base) == 1621 and set(base) == set(manifest["query_ids"])
    families = dict(zip(base, components(rows, "macir-heldout")))
    base_orders = {q: [i["image"] for i in r["top100"][:10]] for q,r in base.items()}
    scores = {"LinCIR": {q: {i["image"]: i["score"] for i in r["top100"][:10]} for q,r in base.items()}}
    orders = {"LinCIR": base_orders}
    probabilities, provenance = {}, {}
    for q, images in base_orders.items():
        assert len(images) == len(set(images)) == 10
        assert images == sorted(images, key=scores["LinCIR"][q].get, reverse=True)
    for mode in CONFIGS:
        scores[mode], probabilities[mode], orders[mode], provenance[mode] = load_scores(base, base_orders, mode)

    references = defaultdict(list)
    for q in sorted(base):
        references[base[q]["reference_image"]].append(q)
    metrics = {m: Counter() for m in METHODS}
    eligible, present, before_filter = [], set(), 0
    decisions = {m: [] for m in METHODS}
    per_ref = defaultdict(list)
    examples = {}
    for ref, ids in references.items():
        for a,b in combinations(ids, 2):
            x, y = base[a]["target_image"], base[b]["target_image"]
            captions = [base[q]["relative_caption"] for q in (a,b)]
            if x == y or captions[0].strip().casefold() == captions[1].strip().casefold():
                continue
            before_filter += 1
            if not all({x,y}.issubset(base_orders[q]) for q in (a,b)):
                continue
            assert families[a] == families[b]
            eligible.append((a,b))
            present.update((a,b))
            per_ref[ref].append(len(eligible)-1)
            detail = {}
            for method in METHODS:
                # Both differences use the instructed target minus the other target.
                diffs = [scores[method][a][x] - scores[method][a][y],
                         scores[method][b][y] - scores[method][b][x]]
                directions = tuple(map(sign, diffs))
                counts = metrics[method]
                counts["strict_both"] += directions == (1,1)
                counts["strict_both_reversed"] += directions == (-1,-1)
                counts["strict_same_candidate_wins_twice"] += set(directions) == {-1,1}
                counts["pairs_with_tie"] += 0 in directions
                counts["tied_directions"] += directions.count(0)
                counts["pairs_with_both_tied"] += directions == (0,0)
                decisions[method].append(int(directions == (1,1)))
                ranks = [[orders[method][q].index(c)+1 for c in (x,y)] for q in (a,b)]
                rank_both = ranks[0][0] < ranks[0][1] and ranks[1][1] < ranks[1][0]
                counts["rank_both"] += rank_both
                counts["rank_both_raw_tied"] += rank_both and 0 in directions
                score_matrix = [[scores[method][q][c] for c in (x,y)] for q in (a,b)]
                detail[method] = {"raw_scores": score_matrix, "ranks": ranks, "strict_both": directions == (1,1)}
                if method in probabilities:
                    ps = probabilities[method]
                    p_dirs = (sign(ps[a][x] - ps[a][y]), sign(ps[b][y] - ps[b][x]))
                    counts["p_tied_directions"] += p_dirs.count(0)
                    counts["p_raw_direction_disagreements"] += sum(u!=v for u,v in zip(p_dirs, directions))
                    counts["strict_both_by_probability"] += p_dirs == (1,1)
            # Fix a left/right success previously identified. For a failure, select
            # the first eligible opposing left/right, same-operation pair losing a
            # direction under direct, with two strictly non-tied directions.
            caps = [set(c.lower().split()) for c in captions]
            opposite = ("left" in caps[0] and "right" not in caps[0] and "right" in caps[1] and "left" not in caps[1]) or (
                "right" in caps[0] and "left" not in caps[0] and "left" in caps[1] and "right" not in caps[1])
            ex = {"query_ids": [a,b], "reference_image": ref, "instructions": captions,
                  "targets": [x,y], "methods": detail}
            if (a,b) == (0,1728):
                examples["left_right_success_identified_during_review"] = ex
            if opposite and base[a]["condition_type"] == base[b]["condition_type"] and not detail["direct"]["strict_both"]:
                if all(v[0] != v[1] for v in detail["direct"]["raw_scores"]):
                    examples.setdefault("first_non_tied_left_right_direct_failure", ex)

    groups = [families[a] for a,b in eligible]
    for m, counts in metrics.items():
        assert sum(counts[k] for k in ("strict_both","strict_both_reversed","strict_same_candidate_wins_twice","pairs_with_tie")) == len(eligible)
        counts["equal_pair_strict_both_pct"] = 100*mean(decisions[m])
        counts["equal_reference_strict_both_pct"] = 100*mean(mean(decisions[m][i] for i in ix) for ix in per_ref.values())
    comparisons = {}
    for old,new in (("LinCIR","direct"),("direct","direct-edit")):
        delta = [n-o for n,o in zip(decisions[new], decisions[old])]
        comparisons[f"{new}_minus_{old}"] = paired_interval(delta, groups)
    output = {
        "scope": "事后诊断。MA-CIR 已观察留出中取同参考、不同指令（忽略大小写及首尾空白）、不同指定目标的无序对。要求两个目标都已在两条查询各自的初检前十；仅比较这两张既有候选，无目标注入。其余八张候选不要求相同。",
        "outcome": "A 指令下目标 A 严格胜过 B，且 B 指令下目标 B 严格胜过 A，算一次双向成功。一正一负表示两次均偏好同一图片；两负表示偏好顺序反了方向。任意原始打分相等均单计平局，双向严格成功分母包含所有平局。",
        "scores": "LinCIR 采用冻结初检保存的归一化特征相似度。两种 VLM 使用 Yes logit 减 No logit，另查 float32 Yes 概率、平局还原及已保存前十名次。rank_both 使用现成名次，平局仍区分名次。分数只在同方法同查询内比较。",
        "limits": "两条指令及指定目标自然共现，双方目标可能同时符合部分要求。查询、参考图与来源家族重复，结论仅针对双目标均已召回的子集；原图始终相同，无法由此识别重排对参考图的依赖。配对区间按来源家族抽样并按对数加权，等图权另列，无多重比较修正。",
        "example_matrix": "两行分别为指令 A、B，两列均为候选目标 A、B。目标标记来自原数据，未对图片另作人工视觉标注。例子按代码中的顺序选择，仅示意相对偏好。",
        "counts": {"queries":len(base),"reference_images":len(references),"repeated_reference_images":sum(len(ids)>1 for ids in references.values()),
                   "distinct_instruction_target_pairs":before_filter,"eligible_pairs":len(eligible),"eligible_query_ids":len(present),
                   "eligible_references":len(per_ref),"eligible_source_families":len(set(groups)),
                   "min_max_pairs_per_ref":[min(map(len,per_ref.values())), max(map(len,per_ref.values()))]},
        "metrics":metrics,"paired_strict_score_differences_pp":comparisons,"examples":examples,
        "provenance":{"baseline_sha256":digest(baseline),"manifest_sha256":digest(FOLDER/"probe_manifest.json"),"modes":provenance}
    }
    path = OUT / "same_reference_pairs_review.json"
    path.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k:output[k] for k in ("counts","metrics","paired_strict_score_differences_pp","examples","provenance")},ensure_ascii=True))


if __name__ == "__main__":
    main()
