"""Audit the fixed spatial rule using the previously defined same-reference target pairs."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import json
import re

from audit_same_reference_pairs import OUT as FROZEN, FOLDER, digest, load, load_scores
from score_directional_change import direction
from summarize_validation_statistics import components, paired_interval
from PIL import Image, ImageDraw, ImageFont

OUTPUT = Path(__file__).resolve().parents[1] / "results/变化定位_20261123"
METHODS = ("original", "position", "reverse")


def masked_tokens(caption):
    return tuple("DIRECTION" if t in {"left", "right", "top", "bottom"} else t
                 for t in re.findall(r"\w+", caption.casefold()))


def illustrate_left_right(item, base, variants):
    """Use the first eligible lexical left/right minimal pair, before checking outcome."""
    left, right = sorted(item["qids"], key=lambda q: direction(base[q]["relative_caption"]))
    assert direction(base[left]["relative_caption"]) == "left"
    assert (left, right) == (137, 168)  # Caption translations and labels below refer to this pair.
    names = [base[left]["reference_image"], base[left]["target_image"], base[right]["target_image"]]
    root = Path(__file__).resolve().parents[1] / "data/MACIR_dataset/images"
    canvas = Image.new("RGB", (1500, 890), "#f6f5ef")
    d = ImageDraw.Draw(canvas)
    def label(pos, s, size, color="#183b35"):
        d.text(pos, s, font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size), fill=color)
    label((48, 28), "把左边的动物换成蜥蜴。换成右边呢？", 43)
    label((50, 105), "同一张参考图和同一对候选，只把指令中的 left 改成 right。", 25, "#47665f")
    for i, (filename, title) in enumerate(zip(names, ("参考图", "候选 A · 标注对应左边", "候选 B · 标注对应右边"))):
        x = 50 + i*480
        label((x, 175), title, 26)
        with Image.open(root / filename) as im:
            picture = im.convert("RGB")
        picture.thumbnail((440, 300), Image.Resampling.LANCZOS)
        d.rectangle((x, 225, x+440, 525), fill="#e6e9e4")
        canvas.paste(picture, (x+(440-picture.width)//2, 225+(300-picture.height)//2))
    label((50, 559), "每种方法更偏好哪张候选？", 28)
    xs = (365, 752, 1102)
    for x, title in zip(xs, ("原始模型", "加入同向位置", "加入反向位置")):
        label((x, 626), title, 24)
    for i, (q, title) in enumerate(((left, "左边换成蜥蜴"), (right, "右边换成蜥蜴"))):
        y = 687 + i*57
        d.line((50, y-8, 1448, y-8), fill="#c7d1ca")
        label((50, y), title, 23)
        for x,k in zip(xs, METHODS):
            a,b = (variants[k][q][s] for s in names[1:])
            preference = "A" if a>b else "B" if b>a else "平分"
            label((x, y), f"{preference}  （{a:.2f} / {b:.2f}）", 23,
                  "#12624a" if preference==("A" if q==left else "B") else "#684c44")
    label((50, 831), "括号内为 A / B 两个候选各自的分数。仅在同一指令、同一方法内比较。  MA-CIR 查询 137、168", 20, "#47665f")
    image_name = "同图换指令_左右替换蜥蜴.jpg"
    canvas.save(OUTPUT / image_name, quality=92)
    return {"qids": [left, right], "images": names, "file":image_name,
            "selection":"Smallest sorted query-ID pair whose tokens differ only in opposing left/right direction words."}

def describe(pairs, base, source):
    labels = {row["family"] for row in pairs}
    query_ids = {q for row in pairs for q in row["qids"]}
    active_ids = {q for q in query_ids if source[q]["direction"]}
    comparison = {}
    for old, new in (("original", "position"), ("original", "reverse"), ("reverse", "position")):
        delta = [int(row["both"][new])-int(row["both"][old]) for row in pairs]
        comparison[f"{new}_minus_{old}"] = {
            "gains": delta.count(1), "losses": delta.count(-1), "unchanged": delta.count(0),
            **paired_interval(delta, [row["family"] for row in pairs]),
        }
    return {
        "pairs": len(pairs), "unique_queries": len(query_ids), "triggered_unique_queries": len(active_ids),
        "references": len({base[q]["reference_image"] for q in query_ids}), "families": len(labels),
        "number_triggered_per_pair": dict(sorted(Counter(row["n_active"] for row in pairs).items())),
        "strict_both": {key: sum(row["both"][key] for row in pairs) for key in METHODS},
        "pairs_with_raw_tie": {key: sum(row["tied"][key] for row in pairs) for key in METHODS},
        "comparisons": comparison,
    }


def markdown(result):
    all_pairs, active = result["all_eligible"], result["at_least_one_trigger"]
    lines = [
        "# 换一条指令，能否选对另一张图？",
        "",
        "参考图固定，对同一张参考图的指令 A、B，分别比较指定目标 A、B 的原始得分。仅当指令 A 下 A 严格胜过 B，且指令 B 下 B 严格胜过 A，才记作双向成功。任一侧平分均视为未成功。",
        "",
        "| 评估范围 | 指令对 | 参考图 / 来源家族 | 原始两图核验 | 加入同向位置 | 加入反向位置 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, part in (("已召回的全部指令对", all_pairs), ("至少一侧触发方位词", active)):
        n = part["pairs"]
        cells = [f'{part["strict_both"][k]}（{100*part["strict_both"][k]/n:.2f}%）' for k in METHODS]
        lines.append(f'| {label} | {n} | {part["references"]} / {part["families"]} | ' + " | ".join(cells) + " |")
    lines.extend([
        "",
        f'1,621 条留出查询中有 {result["distinct_instruction_target_pairs"]:,} 对满足同参考、指令不同、指定目标不同。其中 {all_pairs["pairs"]:,} 对的两个目标均已进入两条查询各自的原始前十，占 {100*all_pairs["pairs"]/result["distinct_instruction_target_pairs"]:.1f}%。这 {all_pairs["pairs"]:,} 对涉及 {all_pairs["unique_queries"]:,} 条查询。方位规则覆盖其中 {active["pairs"]} 对（{100*active["pairs"]/all_pairs["pairs"]:.1f}%），含 {active["triggered_unique_queries"]} 条不同的触发指令。一侧触发 {all_pairs["number_triggered_per_pair"].get(1,0)} 对，两侧均触发 {all_pairs["number_triggered_per_pair"].get(2,0)} 对。',
        "",
        "| 范围 | 比较 | 新增双向成功 | 丢失双向成功 | 净变化（百分点） | 成对家族自助法 95% 区间 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for label, part in (("全部", all_pairs), ("方位触发", active)):
        for code, title in (("position_minus_original", "同向对原始"), ("reverse_minus_original", "反向对原始"), ("position_minus_reverse", "同向对反向")):
            stat = part["comparisons"][code]
            low, high = stat["paired_cluster_bootstrap_95_percentile_interval"]
            lines.append(f'| {label} | {title} | {stat["gains"]} | {stat["losses"]} | {stat["difference_percentage_points"]:+.2f} | [{low:+.2f}, {high:+.2f}] |')
    lines.extend([
        "",
        "原始核验读自冻结的 Yes 与 No 分差，已复核旧审查的 897 对双向成功。对于恰含一种 left、right、top、bottom 整词的指令，同向规则将对应半边的像素变化质心乘 2 加入原始分差；反向规则扣除同一项。其余指令沿用原分。位置项可打破原始平局，两种规则使用相同输入和系数。",
        "",
        "区间以来源家族为单位成对重抽样一万次，以指令对数加权。同一查询可出现在多对中。这里复用了已经分析过的留出集和指令对，是事后诊断。它衡量两个既有候选之间的指令区分能力，对方目标也可能部分满足当前指令；图库检索的总体表现应结合独立的全查询指标阅读。",
        "",
    ])
    minimal = result["minimal_opposite_direction"]
    lines.extend([
        "## 仅方位词不同的指令对",
        "",
        "在上述已召回的指令对中，再要求两侧恰分别含有 left/right 或 top/bottom，且屏蔽方位词后，两条英文指令的其余词和词序完全相同。比较忽略大小写、标点与空白。这项事后细分按指令文字确定。",
        "",
    ])
    if minimal is None:
        lines.extend(["未找到满足这些条件的指令对。", ""])
    else:
        n = minimal["pairs"]
        a, p, r = (minimal["strict_both"][k] for k in METHODS)
        stat = minimal["comparisons"]["position_minus_original"]
        low, high = stat["paired_cluster_bootstrap_95_percentile_interval"]
        lines.extend([
            f'共 {n} 对，涉及 {minimal["references"]} 张参考图和 {minimal["families"]} 个来源家族。原始核验双向成功 {a}/{n}（{100*a/n:.1f}%），同向位置 {p}/{n}（{100*p/n:.1f}%），反向位置 {r}/{n}（{100*r/n:.1f}%）。同向规则新增成功 {stat["gains"]} 对、丢失 {stat["losses"]} 对，成对差值 {stat["difference_percentage_points"]:+.2f} 个百分点，95% 家族区间 [{low:+.2f}, {high:+.2f}]。',
            "",
        ])
        if minimal["families"] < 20:
            lines.extend(["独立来源家族较少，这一小切片的区间容易受单一家族影响。", ""])
        ex = result["first_minimal_pair_by_query_ids"]
        lines.extend([f'按查询编号排序的第一例（{ex["qids"][0]}、{ex["qids"][1]}）为 “{ex["captions"][0]}” 和 “{ex["captions"][1]}”。', ""])
        if "first_left_right_example" in result:
            file = result["first_left_right_example"]["file"]
            lines.extend([f'对于仅换 left、right 的情况，[第一对实例和模型得分]({file})展示两条指令共用的原始图片。该例按编号选择。', ""])
    return "\n".join(lines)


def main():
    previous_path = FROZEN / "same_reference_pairs_review.json"
    baseline_path = FROZEN / "baselines/macir_heldout/lincir_rankings.json"
    direction_path = OUTPUT / "directional_holdout.json"
    plan_path = OUTPUT / "directional_plan.json"
    previous = load(previous_path)
    updated = load(direction_path)
    baseline_sha = digest(baseline_path)
    assert baseline_sha == load(FOLDER / "probe_manifest.json")["baseline_sha256"]
    assert baseline_sha == previous["provenance"]["baseline_sha256"] == updated["summary"]["source_sha256"]
    original_rows = load(baseline_path)
    base = {r["query_id"]: r for r in original_rows}
    source = {r["qid"]: r for r in updated["rows"]}
    assert len(source) == len(updated["rows"]) == len(base) == 1621 and source.keys() == base.keys()
    families = dict(zip(base, components(original_rows, "macir-heldout")))
    top10 = {q: [i["image"] for i in r["top100"][:10]] for q, r in base.items()}
    scores, _, _, provenance = load_scores(base, top10, "direct")
    assert provenance == previous["provenance"]["modes"]["direct"]
    variants = {key: dict(scores) for key in METHODS}
    by_reference = defaultdict(list)
    for q, record in source.items():
        assert families[q] == record["family"] and direction(base[q]["relative_caption"]) == record["direction"]
        by_reference[base[q]["reference_image"]].append(q)
        items = record["top10_scores_when_active"]
        if record["direction"]:
            assert [row["image"] for row in items] == top10[q]
            assert all(row["original"] == scores[q][row["image"]] for row in items)
            for key in ("position", "reverse"):
                variants[key][q] = {r["image"]: r[key] for r in items}
        else:
            assert not items

    pairs = []
    minimal = []
    possible = 0
    for qids in by_reference.values():
        for a, b in combinations(sorted(qids), 2):
            x, y = base[a]["target_image"], base[b]["target_image"]
            if x == y or base[a]["relative_caption"].strip().casefold() == base[b]["relative_caption"].strip().casefold():
                continue
            possible += 1
            if not all({x, y}.issubset(top10[q]) for q in (a, b)):
                continue
            assert families[a] == families[b]
            both, tied = {}, {}
            for key, table in variants.items():
                da, db = table[a][x] - table[a][y], table[b][y] - table[b][x]
                both[key] = da > 0 and db > 0
                tied[key] = da == 0 or db == 0
            n_active = sum(source[q]["direction"] is not None for q in (a, b))
            if n_active == 0:
                assert len(set(both.values())) == len(set(tied.values())) == 1
            item = {"qids": [a,b], "family": families[a], "n_active": n_active, "both": both, "tied": tied}
            pairs.append(item)
            directions = {source[q]["direction"] for q in (a,b)}
            if directions in ({"left","right"}, {"top","bottom"}) and masked_tokens(base[a]["relative_caption"]) == masked_tokens(base[b]["relative_caption"]):
                minimal.append(item)

    old = previous["counts"]
    whole = describe(pairs, base, source)
    assert [possible, len(pairs), whole["strict_both"]["original"]] == [old["distinct_instruction_target_pairs"], old["eligible_pairs"], previous["metrics"]["direct"]["strict_both"]] == [3213, 1879, 897]
    assert [whole["unique_queries"], whole["references"], whole["families"]] == [old["eligible_query_ids"], old["eligible_references"],old["eligible_source_families"]]
    assert whole["pairs_with_raw_tie"]["original"] == previous["metrics"]["direct"]["pairs_with_tie"]
    result = {
        "scope": "Post-hoc same-reference pairs with different instructions/targets, requiring both targets inside both unchanged original top tens. Both directions must strictly prefer the designated target. Ties fail.",
        "distinct_instruction_target_pairs": possible, "all_eligible": whole,
        "at_least_one_trigger": describe([row for row in pairs if row["n_active"]], base, source),
        "minimal_opposite_direction": describe(minimal, base, source) if minimal else None,
        "source_sha256": {"frozen_baseline": baseline_sha, "directional_holdout": digest(direction_path),
                          "directional_plan": digest(plan_path), "previous_pairs_audit": digest(previous_path),
                          "original_score_records": provenance["record_set_sha256"]},
    }
    if minimal:
        first = min(minimal, key=lambda row: row["qids"])
        result["first_minimal_pair_by_query_ids"] = {**first, "captions": [base[q]["relative_caption"] for q in first["qids"]]}
        lr = [item for item in minimal if source[item["qids"][0]]["direction"] in {"left","right"}]
        if lr:
            result["first_left_right_example"] = illustrate_left_right(min(lr,key=lambda r:r["qids"]), base, variants)
    (OUTPUT / "同图换指令_方位规则.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    (OUTPUT / "同图换指令_方位规则.md").write_text(markdown(result), encoding="utf8")
    print(markdown(result))


if __name__ == "__main__":
    main()
