"""Post-hoc weak comparator: sort the same ten candidates by average opacity alone."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from summarize_validation_statistics import components, paired_interval


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/变化定位_20261123"
ORIGINAL = ROOT / "results/development/lincir_rankings.json"


def family(filename):
    return Path(filename).stem.partition("_edit_")[0]


def opacity_order(opacities):
    return sorted(range(len(opacities)), key=opacities.__getitem__)


def main():
    plan = json.loads((OUT / "inference_plan.json").read_bytes())
    raw = ORIGINAL.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == plan["baseline_sha256"]
    rows = json.loads(raw)
    assert len(rows) == 292 and set(plan["query_ids"]) == {r["query_id"] for r in rows}
    files = list((OUT / "aligned/records").glob("*.json"))
    if len(files) != len(rows)*10:
        raise RuntimeError("Run after all aligned candidate records have been saved.")
    groups = components(rows, "macir-heldout")
    opacity_by_category = defaultdict(list)
    comparisons = defaultdict(Counter)
    weak_ranks, old_ranks = [], []
    counts = Counter()
    fingerprint = hashlib.sha256()
    samples = []
    for row in rows:
        qid = row["query_id"]
        candidate_names = [c["image"] for c in row["top100"][:10]]
        opacities = []
        for idx, name in enumerate(candidate_names):
            record = (OUT / "aligned/records" / f"{qid}_{idx:03d}.json").read_bytes()
            fingerprint.update(f"{qid}_{idx:03d}".encode() + b"\0" + hashlib.sha256(record).digest())
            entry = json.loads(record)
            assert entry["status"] == "ok" and entry["mode"] == "aligned"
            assert (entry["query_id"], entry["reference"], entry["original_rank"], entry["candidate"]) == (qid, row["reference_image"], idx+1, name)
            opacities.append(entry["overlay_diagnostics"]["mean_opacity_work"])
        # Sorting takes only one scalar per candidate. Identifiers and labels below evaluate the order.
        order = opacity_order(opacities)
        target = row["target_image"]
        target_rank_old = row["target_rank"]
        target_rank_new = target_rank_old
        if target in candidate_names:
            t = candidate_names.index(target)
            assert target_rank_old == t+1
            target_rank_new = order.index(t)+1
            counts["designated_target_in_head"] += 1
        counts["target_and_reference_same_filename_family"] += family(target) == family(row["reference_image"])
        for idx, name in enumerate(candidate_names):
            if name == target:
                category = "designated_target"
            else:
                same = family(name) == family(row["reference_image"])
                category = "other_same_filename_family" if same else "other_different_filename_family"
                if target in candidate_names:
                    t_opacity = opacities[candidate_names.index(target)]
                    comparison = "preferred_target" if t_opacity < opacities[idx] else "preferred_other" if t_opacity > opacities[idx] else "tie"
                    comparisons[category][comparison] += 1
            opacity_by_category[category].append(opacities[idx])
        weak_ranks.append(target_rank_new)
        old_ranks.append(target_rank_old)
        samples.append(dict(query_id=qid, original_rank=target_rank_old, weak_rank=target_rank_new))

    scores = {}
    for k in [1, 5, 10]:
        old = [int(r <= k) for r in old_ranks]
        new = [int(r <= k) for r in weak_ranks]
        diff = [n-o for n, o in zip(new, old)]
        scores[f"R@{k}"] = {"lin_hits": sum(old), "weak_hits": sum(new), "lin_percent": 100*mean(old),
                            "weak_percent": 100*mean(new), "gained":diff.count(1), "lost":diff.count(-1),
                            "delta": paired_interval(diff, groups)}
    assert scores["R@10"]["gained"] == scores["R@10"]["lost"] == 0
    categories = {k: {"n":len(v), "median_mean_opacity":median(v), "mean_mean_opacity":mean(v)}
                  for k,v in opacity_by_category.items()}
    output = {"scope":"Exploratory area/intensity-only comparator, MA-CIR development292. Ascending mean alpha on the working grid; original LinCIR rank breaks ties. Fixed head ten; original tail unchanged. No text, filename, mask coordinates, VLM score or target label in the score or reordering. Nominal original gallery retrieval still constructs the candidate shortlist.",
              "family_rule":"Only used after the ranking for explanation: compare filename stems after stripping _edit_... for reference and candidate. This identifies common editing-source families in the local MA-CIR data, not semantic validity or rejection by a human.",
              "paired_preference":"On queries with designated targets in the head, compare mean opacity independently with each nontarget. Counts are candidate comparisons and reuse queries.",
              "query_count":len(rows), "candidate_count":len(files),"counts":counts,"score":scores,
              "candidate_groups":categories,"paired_target_vs_others":comparisons,
              "baseline_sha256": plan["baseline_sha256"],"ordered_aligned_records_sha256":fingerprint.hexdigest(),
              "per_query_target_ranks":samples}
    (OUT / "opacity_only_diagnostic.json").write_text(json.dumps(output, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    labels = {"designated_target":"指定目标","other_same_filename_family":"同来源的其他候选","other_different_filename_family":"异来源的其他候选"}
    lines = ["# 平均着色量能解释多少排序表现？", "",
             "这项补充对照将同一批前十候选按平均不透明度从低到高排序。着色越少越靠前，同分依照 LinCIR 次序。较高不透明度既可能来自大面积微小变化，也可能来自一小片强烈变化。规则只收到一个标量，候选仍来自原始图文初检。", "",
             "| 指标 | LinCIR | 仅看平均着色量 | 改善／退化的查询 |","|---|---:|---:|---:|"]
    for key, metric in scores.items():
        lines.append(f"| {key} | {metric['lin_hits']}/292（{metric['lin_percent']:.2f}%） | {metric['weak_hits']}/292（{metric['weak_percent']:.2f}%） | {metric['gained']}／{metric['lost']} |")
    lines += ["", "所有 292 个官方目标与各自参考图同一文件来源家族，其中 265 个在初检前十。以下在排序后按原始标注与文件名来源分组，数目单位是候选，每个查询贡献十个。每个候选先求工作网格平均 α，再在组内取中位数。", "",
              "| 候选 | 数量 | 平均不透明度的组内中位数 |","|---|---:|---:|"]
    for key, label in labels.items():
        lines.append(f"| {label} | {categories[key]['n']} | {100*categories[key]['median_mean_opacity']:.2f}% |")
    lines += ["", "只看已召回目标与同一查询中其他候选的逐一比较，以下报告目标的平均着色量严格小于另一张的次数。每个查询可能出现多次。", ""]
    for key in ("other_same_filename_family","other_different_filename_family"):
        c = comparisons[key]
        lines.append(f"- 面对{labels[key]}，指定目标更靠前 {c['preferred_target']}/{sum(c.values())} 次（{100*c['preferred_target']/sum(c.values()):.2f}%），平分 {c['tie']} 次。")
    lines += ["","这一结果描述编辑图数据中的视觉相似性线索。判断传入 VLM 的定位信息有没有收益，仍以对齐标记和等量错位标记的直接比较为依据。文件名仅用于解释，未参与预测。", "", "[逐查询指定目标名次与统计](opacity_only_diagnostic.json)"]
    (OUT / "平均着色量弱对照.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    print(json.dumps({k:output[k] for k in ("score","candidate_groups","paired_target_vs_others")},ensure_ascii=False))


if __name__ == "__main__":
    main()
