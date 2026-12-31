"""Score 50 same-reference pairs, then optionally merge independent human reviews."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

import numpy as np

from summarize_validation_statistics import paired_interval

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/去参考图50对_20261118"
FROZEN = ROOT / "results/固定验证_20261118/macir-heldout"
FULL_CONFIG = "c423d02baa3cd5a3"
METHODS = {"lincir": "LinCIR", "full": "原提示，参考图＋文字＋候选图", "no_reference": "去参考图，文字＋候选图"}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def describe_matrix(matrix):
    # Rows are instructions, columns are designated targets, in manifest order.
    differences = [matrix[0][0] - matrix[0][1], matrix[1][1] - matrix[1][0]]
    check(all(isfinite(n) for n in differences), "Candidate comparison is not finite")
    return {"scores_by_instruction_and_target": matrix, "own_minus_other": differences,
            "both_strict": all(diff > 0 for diff in differences),
            "instruction_hits": sum(diff > 0 for diff in differences),
            "instruction_ties": sum(diff == 0 for diff in differences)}


def load_pairs(manifest):
    pairs = manifest["pairs"]
    baseline_file = ROOT / manifest["source"]
    check(digest(baseline_file) == manifest["source_sha256"], "Original retrieval file changed")
    baseline = {r["query_id"]: r for r in read(baseline_file)}
    new_file = OUT / "no_reference_scores.json"
    new = read(new_file)
    check(new["complete"] is True and new["manifest_sha256"] == digest(OUT / "manifest.json"),
          "Inference did not finish on this manifest")
    check(new["config_sha256"] == digest(OUT / "no_reference_config.json"), "New scoring prompt/config changed")
    check(len(pairs) == 50 and len({p["query_ids"][0] for p in pairs}) == 50
          and len({p["reference_image"] for p in pairs}) == 50, "Unexpected sample")
    needed = {(p["pair_id"], q, t) for p in pairs for q in p["query_ids"] for t in p["targets"]}
    new_scores = {(r["pair_id"], r["query_id"], r["candidate"]): r for r in new["records"]}
    check(len(new["records"]) == len(needed) == 200 and set(new_scores) == needed, "Incomplete scoring grid")
    full_s = read(FROZEN / "direct_latest_summary.json")
    check(full_s["all_queries_complete"] and full_s["config_hash"] == FULL_CONFIG,
          "Full-input comparison requires the original completed direct scores")
    full_root = FROZEN / "direct" / FULL_CONFIG / "records"
    previous_hashes = sha256()
    scored = []
    for pair in pairs:
        matrices = {name: [] for name in METHODS}
        for pos, q in enumerate(pair["query_ids"]):
            source = baseline[q]
            check((source["target_image"], source["relative_caption"], source["reference_image"]) ==
                  (pair["targets"][pos], pair["instructions"][pos], pair["reference_image"]), "Query metadata mismatch")
            candidates = {c["image"]: (idx, c["score"]) for idx, c in enumerate(source["top100"][:10])}
            row = {name: [] for name in METHODS}
            for t in pair["targets"]:
                idx, initial_score = candidates[t]
                matches = list(full_root.glob(f"{q}_{idx:03d}_*.json"))
                check(len(matches) == 1, f"Expected one original record for query {q}, candidate {t}")
                old_record = read(matches[0])
                check(old_record["status"] == "ok" and old_record["config_hash"] == FULL_CONFIG and
                      (old_record["reference"], old_record["candidate"], old_record["query_id"]) ==
                      (pair["reference_image"], t, q), "Full-input record mismatch")
                previous_hashes.update(matches[0].name.encode() + b"\0" + bytes.fromhex(digest(matches[0])))
                logits = old_record["parsed"]
                new_r = new_scores[pair["pair_id"], q, t]
                check(new_r["grid_thw"] == old_record["image_grid_thw"][1:],
                      "Candidate pixel grid differs between conditions")
                margin = new_r["yes_logit"] - new_r["no_logit"]
                check(isclose(margin, new_r["margin"], abs_tol=1e-7), "New score disagrees with logits")
                row["lincir"].append(initial_score)
                row["full"].append(logits["yes_logit"] - logits["no_logit"])
                row["no_reference"].append(margin)
            for name in METHODS:
                matrices[name].append(row[name])
        scored.append({**pair, "methods": {name: describe_matrix(matrix) for name, matrix in matrices.items()}})
    return scored, {"manifest_sha256": new["manifest_sha256"], "baseline_sha256": manifest["source_sha256"],
                    "no_reference_scores_sha256": digest(new_file), "no_reference_config_sha256": new["config_sha256"],
                    "full_input_config": FULL_CONFIG, "full_input_200_records_ordered_sha256": previous_hashes.hexdigest()}


def summarize(rows):
    n = len(rows)
    groups = [r["source_family"] for r in rows]
    stats = {"pairs": n, "families": len(set(groups)), "methods": {}, "full_vs_no_reference": None}
    if not n:
        return stats
    for method in METHODS:
        scores = [r["methods"][method] for r in rows]
        stats["methods"][method] = {
            "strict_pairs": sum(x["both_strict"] for x in scores),
            "strict_instructions": sum(x["instruction_hits"] for x in scores),
            "pairs_with_a_tie": sum(x["instruction_ties"] > 0 for x in scores),
            "tied_instructions": sum(x["instruction_ties"] for x in scores),
        }
    transitions = {"both": 0, "only_full": 0, "only_no_reference": 0, "neither": 0}
    pair_deltas, instruction_deltas = [], []
    for r in rows:
        full, no_ref = (r["methods"][m] for m in ("full", "no_reference"))
        a, b = int(full["both_strict"]), int(no_ref["both_strict"])
        direction = {(1, 1): "both", (1, 0): "only_full", (0, 1): "only_no_reference", (0, 0): "neither"}[a, b]
        transitions[direction] += 1
        pair_deltas.append(a - b)
        instruction_deltas.append((full["instruction_hits"] - no_ref["instruction_hits"]) / 2)
    delta_stats = {}
    for key, delta in (("pair_delta_pp", pair_deltas), ("instruction_delta_pp", instruction_deltas)):
        if len(set(groups)) < 2:
            delta_stats[key] = {"difference_percentage_points": 100 * sum(delta) / n,
                               "paired_cluster_bootstrap_95_percentile_interval": None, "clusters": len(set(groups))}
        else:
            delta_stats[key] = paired_interval(np.array(delta), groups)
    stats["full_vs_no_reference"] = {"transitions": transitions, **delta_stats}
    return stats


def stats_text(stats):
    n = stats["pairs"]
    if n == 0:
        return ["该子组目前为 0 对，无法估计效果。"]
    lines = ["| 方法 | 两句均严格命中 | 单句严格命中 | 至少一句同分的对数 |",
             "|---|---:|---:|---:|"]
    for method, label in METHODS.items():
        m = stats["methods"][method]
        p, i = m["strict_pairs"], m["strict_instructions"]
        lines.append(f"| {label} | {p}/{n}（{100*p/n:.1f}%） | {i}/{2*n}（{50*i/n:.1f}%） | {m['pairs_with_a_tie']}/{n} |")
    comp = stats["full_vs_no_reference"]
    t = comp["transitions"]
    lines += ["", f"两种输入都通过 {t['both']} 对，都未通过 {t['neither']} 对。"
              f"只有完整输入通过 {t['only_full']} 对，只有去参考图输入通过 {t['only_no_reference']} 对。"]
    for name, label in (("pair_delta_pp", "双句同时命中率"), ("instruction_delta_pp", "单句命中率")):
        item = comp[name]
        diff = item["difference_percentage_points"]
        ci = item["paired_cluster_bootstrap_95_percentile_interval"]
        interval = f"95% 描述区间 [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "来源家族太少，区间无法估计"
        lines.append(f"完整输入减去参考图输入的{label}差为 {diff:+.2f} 个百分点，{interval}。")
    return lines


def normalize_review(path, key, by_id):
    review = read(path)
    role = review["reviewer"]
    check(review["version"] == key["version"] == 1 and role in {"A", "B"} and
          review["study_id"] == key["study_id"], "Review file belongs to a different packet")
    presented = {x["pair_id"]: x for x in key["reviewers"][role]["items"]}
    entries = {x["pair_id"]: x for x in review["responses"]}
    check(len(entries) == len(review["responses"]) == len(by_id) and set(entries) == set(presented) == set(by_id),
          f"Reviewer {role} has missing, duplicate or unknown cases")
    decoded = {}
    for pair_id, entry in entries.items():
        layout = presented[pair_id]
        pair = by_id[pair_id]
        check(set(layout["candidate_images"]) == set(pair["targets"]) and set(layout["query_ids"]) == set(pair["query_ids"]),
              f"Layout key disagrees with manifest for {pair_id}")
        answers = entry["answers"]
        check(len(answers) == 2 and all(a in {"a", "b", "both", "neither", "uncertain"} for a in answers),
              f"Reviewer {role} must finish both questions in {pair_id} before merging")
        ordered = {}
        for q, answer in zip(layout["query_ids"], answers):
            if answer in ("a", "b"):
                selected = layout["candidate_images"][("a", "b").index(answer)]
                answer = ("target_A", "target_B")[pair["targets"].index(selected)]
            ordered[q] = answer
        decoded[pair_id] = {"answers_in_manifest_order": [ordered[q] for q in pair["query_ids"]],
                            "note": entry.get("note", "")}
    return role, decoded


def merge_reviews(rows, paths, study_id):
    key = read(OUT / "blind_key.json")
    check(key["study_id"] == study_id, "Blind key does not match this study")
    by_id = {row["pair_id"]: row for row in rows}
    decoded = dict(normalize_review(path, key, by_id) for path in paths)
    check(set(decoded) == {"A", "B"}, "Two completed review files from different packet roles are required")
    categories, flags = Counter(), Counter()
    details, clear = [], []
    instruction_agreement = 0
    for row in rows:
        pair_id = row["pair_id"]
        reviews = {role: decoded[role][pair_id] for role in ("A", "B")}
        a, b = (reviews[r]["answers_in_manifest_order"] for r in ("A", "B"))
        instruction_agreement += sum(x == y for x, y in zip(a, b))
        if a != b:
            category = "disagreement"
        elif a == ["target_A", "target_B"]:
            category = "clear_agrees_with_official"
            clear.append(row)
        elif a == ["target_B", "target_A"]:
            category = "clear_reversed"
        elif set(a) <= {"target_A", "target_B"}:
            category = "same_candidate_both"
        else:
            category = "agreed_nonunique_or_uncertain"
        categories[category] += 1
        for code in ("both", "neither", "uncertain"):
            flags[code] += code in a or code in b
        details.append({"pair_id": pair_id, "category": category, "reviews": reviews})
    return {"manifest_id": study_id, "status": "two_complete_packets",
            "source_review_sha256": [digest(path) for path in paths],
            "reviewer_pair_categories": dict(categories),
            "pairs_flagged_by_either_reviewer": dict(flags),
            "instruction_agreement": instruction_agreement,
            "clear_agrees_with_official": summarize(clear), "pairs": details}


def dump(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_review_report(human, stats):
    c, flags = human["reviewer_pair_categories"], human["pairs_flagged_by_either_reviewer"]
    lines = ["# 两人独立复核结果", "",
             f"两份完整答卷中，逐句判断一致 {human['instruction_agreement']}/100。将每人看到的候选顺序还原后，以两人都认定两条指令各自唯一对应原指定目标为明确子组。",
             "", "| 互斥分类 | 对数 |", "|---|---:|"]
    labels = {"clear_agrees_with_official": "两人一致且双句各自唯一符合原目标", "clear_reversed": "两人一致且双句指向相反目标",
              "same_candidate_both": "两人一致且两条指令都唯一指向同一张图", "agreed_nonunique_or_uncertain": "两人一致且至少一问为都可、都不或看不清",
              "disagreement": "两人至少一问判断不同"}
    lines += [f"| {label} | {c.get(code, 0)} |" for code, label in labels.items()]
    lines += ["", f"至少一名组员在至少一问选“两张均可” {flags.get('both', 0)} 对，“两张都不” {flags.get('neither', 0)} 对，“看不清” {flags.get('uncertain', 0)} 对。这三项可重叠。",
              "", "## 全部 50 对", "", *stats_text(stats), "", "## 两人都认同且符合原标注的子组", "",
              *stats_text(human["clear_agrees_with_official"]), "",
              "每个子组均按相同成对规则评价。每个百分比的区间基于本组可用的来源家族。"]
    (OUT / "人工合并结果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=Path, nargs=2, metavar=("REVIEW_A", "REVIEW_B"))
    args = parser.parse_args()
    manifest = read(OUT / "manifest.json")
    rows, provenance = load_pairs(manifest)
    stats = summarize(rows)
    protocol = {"sample_seed": manifest["sample_seed"], "eligible_reference_images": manifest["eligible_references"],
                "eligible_pairs": manifest["eligible_pairs"], "raw_score_rule": "Both directed comparisons must be strictly positive; ties remain in denominator.",
                "matrix_order": "Rows are instructions, columns are candidate targets; both use manifest order.",
                "original_input": "LinCIR score from original retrieval; full Qwen3-VL-2B-Instruct original direct Yes logit minus No logit.",
                "uncertainty": "Percentile paired bootstrap of source families with replacement, 10000 draws, seed 20261118. Pair-weighted means. Instruction CI groups both directions within pair."}
    dump(OUT / "paired_model_results.json", {"protocol": protocol, "input_provenance": provenance, "all_pairs": stats, "pairs": rows})
    lines = ["# 去参考图后，同一模型的候选选择怎样变化？", "",
             f"从 {manifest['eligible_references']} 张符合条件的参考图中等概率抽取 50 张，每图随机取一对指令，涉及 {stats['families']} 个来源家族。每对的两张指定目标原本都在两条指令的前十候选内。全体样本按原标注评价，人工子组由两份正式答卷生成。",
             "", *stats_text(stats), "",
             "双句命中要求两条指令各自给对应目标严格更高的分数。单句命中逐条计算，平分留在分母内。"
             "LinCIR 使用原相似度，两个 VLM 条件均使用 Yes 与 No 的原始 logit 差，在每条指令内比较。成对区间按来源家族有放回抽样 10,000 次，并保持每对的两个方向在一起。",
             "", "初检已经使用完整图文，本次比较仅涉及固定候选对的重排。两种输入都使用相同候选图与原始指令，逐条确认候选图的视觉网格尺寸一致。去图时同时移除了双图提示中要求对照参考主体和背景的措辞。每图只抽一对，推断范围限于这类双目标可比的查询。区间包含零时，样本仍允许正向或负向差异。",
             "", "[每对原始分数、平分与来源](paired_model_results.json) · [抽样清单](manifest.json) · [去参考图推理记录](no_reference_scores.json)",
             "", "## 人工复核", "",
             "两份正式答卷均完成后，在项目根目录执行下列命令。用实际的两个导出文件路径替换示例值，脚本会生成《人工合并结果.md》和逐对意见 human_review_results.json。",
             "", "```powershell",
             'py -3.12 -X utf8 experiments/cir_pilot/scripts/score_ref_ablation_50.py --reviews "review_A.json" "review_B.json"',
             "```"]
    if args.reviews:
        human = merge_reviews(rows, args.reviews, provenance["manifest_sha256"][:16])
        dump(OUT / "human_review_results.json", human)
        write_review_report(human, stats)
    if (OUT / "人工合并结果.md").is_file():
        lines += ["", "[查看两位组员的合并结果](人工合并结果.md)。"]
    else:
        lines += ["", "当前尚待两名组员独立填写，明确可区分的子组对数及分数待定。"]
    (OUT / "评分报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=True))


if __name__ == "__main__":
    main()

