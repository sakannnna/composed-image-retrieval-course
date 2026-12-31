"""Paired, scene-clustered evaluation of early vs late instruction conditioning."""
from collections import defaultdict

import numpy as np

from broad_edit_probe import ROOT, read, write
from summarize_validation_statistics import paired_interval

OUT = ROOT / "results/query_timing_ab"
TEST = ROOT / "data/broad_edits_replication_20261125"
METRICS = ("pairs", "all", "single", "double")


def question_groups(rows):
    references = defaultdict(list)
    for row in rows:
        references[(row["scene"], row["reference"])].append(row)
    pairs = []
    for siblings in references.values():
        singles = [r for r in siblings if len(r["types"]) == 1]
        assert len(siblings) == 3 and len(singles) == 2
        assert len({r["target"] for r in siblings}) == 3
        assert singles[0]["types"] != singles[1]["types"]
        assert len({frozenset(r["candidates"]) for r in siblings}) == 1
        pairs.append(singles)
    return {"pairs": pairs, "all": [[r] for r in rows],
            "single": [[r] for r in rows if len(r["types"]) == 1],
            "double": [[r] for r in rows if len(r["types"]) == 2]}


def reference_switches(rows, seeds):
    same_text = defaultdict(list)
    for r in rows:
        if len(r["types"]) == 1:
            same_text[(r["scene"], r["instruction"])].append(r)
    units = []
    for pair in same_text.values():
        assert len(pair) == 2 and pair[0]["reference"] != pair[1]["reference"]
        targets = [r["target"] for r in pair]
        assert len(set(targets)) == 2 and set(targets) == set(pair[0]["candidates"]) & set(pair[1]["candidates"])
        members = []
        for r in pair:
            positions = [r["candidates"].index(t) for t in targets]
            statuses = {s: {arm: classify([r["scores"][s][arm][i] for i in positions], targets, r["target"])
                            for arm in ("A", "B", "B_shuffled")} for s in seeds}
            members.append(dict(scene=r["scene"], statuses=statuses))
        units.append(members)
    assert len(units) == 48
    return units


def classify(scores, candidates, target):
    values = np.asarray(scores, dtype=np.float64)
    assert values.shape == (len(candidates),) and np.isfinite(values).all()
    winners = np.flatnonzero(values == values.max())
    if len(winners) != 1:
        return "tie"
    return "correct" if candidates[winners[0]] == target else "wrong"


def count_hits(units, seeds, arms=("A", "B")):
    # Rows index matched seeds; columns index questions or paired questions.
    ans = {}
    for arm in arms:
        ans[arm] = np.array([[all(r["statuses"][s][arm] == "correct" for r in unit)
                              for unit in units] for s in seeds], dtype=int)
    return ans


def summarize(rows, seeds):
    groups = question_groups(rows)
    groups["reference_switch"] = reference_switches(rows, seeds)
    out = {}
    for name, units in groups.items():
        hits = count_hits(units, seeds)
        delta = hits["B"] - hits["A"]
        scenes = [unit[0]["scene"] for unit in units]
        paired = paired_interval(delta.mean(axis=0), scenes)
        gains = (delta > 0).sum(axis=1)
        losses = (delta < 0).sum(axis=1)
        out[name] = dict(n=len(units), A=hits["A"].sum(axis=1).tolist(), B=hits["B"].sum(axis=1).tolist(),
                         gained=gains.tolist(), lost=losses.tolist(), paired=paired,
                         seed0_paired=paired_interval(delta[0], scenes))
    assert [out[m]["n"] for m in METRICS] == [48, 144, 96, 48]
    ties = {arm: [sum(r["statuses"][s][arm] == "tie" for r in rows) for s in seeds] for arm in ("A", "B")}
    scenes = {}
    for scene in sorted({r["scene"] for r in rows}):
        pairs = [x for x in groups["pairs"] if x[0]["scene"] == scene]
        assert len(pairs) == 4
        scene_hits = count_hits(pairs, seeds)
        scenes[scene] = {arm: scores.sum(axis=1).tolist() for arm, scores in scene_hits.items()}
    assert len(scenes) == 12
    shuffled = {m: count_hits(units, seeds, ("B_shuffled",))["B_shuffled"].sum(axis=1).tolist()
                for m, units in groups.items()}
    by_type = defaultdict(list)
    for row in rows:
        if len(row["types"]) == 1:
            by_type[row["types"][0]].append([row])
    breakdown = {}
    for name, units in by_type.items():
        breakdown[name] = {arm: v.sum(axis=1).tolist() for arm, v in count_hits(units, seeds).items()}
        breakdown[name]["n"] = len(units)
        breakdown[name]["scenes"] = len({u[0]["scene"] for u in units})
    changed = {s: [] for s in seeds}
    for r in rows:
        for s in seeds:
            a, b = (np.asarray(r["scores"][s][m]) for m in ("A", "B"))
            if not np.array_equal(a == a.max(), b == b.max()):
                changed[s].append(r["qid"])
    return dict(seed_order=seeds, metrics=out, ties=ties, scene_pairs=scenes, different_winners=changed,
                shuffled=shuffled, single_edit_types=breakdown)


def write_report(summary):
    metrics = summary["metrics"]
    lines = ["# 在参考图压缩前读指令会提高成对排序正确率吗？", "",
             "A 用整图向量为 16 个区域加权汇总，再与指令融合；B 只在给区域加权时提前引入同一条指令。两边共用冻结的 CLIP、相同的图库向量、维数、可训练参数量和训练预算。两种模型各自训练查询端的小模块。", "",
             "这轮比较使用相同的三个候选。每个参考图有两道要求互换的单条件题，例如保持头盔图案换底色，或保持底色换图案。两问独占第一都正确，才算该题对答对。另有一道同时改变两项的题。", "",
             f"计数依次取训练种子 {', '.join(map(str, summary['seed_order']))}。",
             "", "|指标|题数或题对数|A 各种子答对数|B 各种子答对数|B−A 平均百分点（场景配对 95% 区间）|",
             "|---|---:|---|---|---:|"]
    def series(values):
        return " / ".join(map(str, values))
    for key, label in zip(METRICS, ("两条单条件指令都正确", "全部三选一", "只改变一项", "同时改变两项")):
        r = metrics[key]
        lo, hi = r["paired"]["paired_cluster_bootstrap_95_percentile_interval"]
        d = r["paired"]["difference_percentage_points"]
        lines.append(f"|{label}|{r['n']}|{series(r['A'])}|{series(r['B'])}|{d:+.1f}（{lo:+.1f} 至 {hi:+.1f}）|")
    p = metrics["pairs"]
    ties = summary["ties"]
    seed0 = p["seed0_paired"]
    lo, hi = seed0["paired_cluster_bootstrap_95_percentile_interval"]
    ref = metrics["reference_switch"]
    pair_note = ("每个固定种子内，A 与 B 两问全对的题对完全相同。重采样这些场景得到的差值恒为零，"
                 "其他设计与新场景仍可能产生差异。" if not any(p["gained"] + p["lost"]) else "")
    lines += ["", f"首次固定种子 0 的两问全对差值为 {seed0['difference_percentage_points']:+.1f} 个百分点，场景配对 95% 描述性区间为 [{lo:+.1f}, {hi:+.1f}]。上表同时给出三个固定种子的汇总。",
              f"逐个种子配对，B 新答对 {series(p['gained'])} 对，丢失 A 原本答对的 {series(p['lost'])} 对。",
              f"144 道三选一中，A 各种子最高分并列 {series(ties['A'])} 次，B 为 {series(ties['B'])} 次。所有首位并列都算未通过。",
              f"逐题比较最终选中了哪张图，A 和 B 在各次重复中有 {series([len(v) for v in summary['different_winners'].values()])} 题首选不同。{pair_note}",
              "", "训练批和评价批各 12 个场景、48 张图、144 道题。评价题对使用 48 个参考状态，来自 12 个场景；相同测试集在多次训练中重复评分。先逐题平均各训练种子的配对差，再整组重采样场景，区间反映这 12 个场景间的波动。两批图在本项 A/B 训练前已用于项目内其他模型的分析。",
              "", f"反向检查固定指令，更换参考图，让应保留的属性随之切换，只比较两张共同候选。48 对中 A 各种子两问都对 {series(ref['A'])} 对，B 为 {series(ref['B'])} 对。",
              "", f"把 B 在局部加权时看到的指令轮换成同一参考图的下一条，并在最终融合时仍给出正确指令。成对答对数为 {series(summary['shuffled']['pairs'])}（共 48 对），全部三选一答对数为 {series(summary['shuffled']['all'])}（共 144 题）。",
              "", "[模型与训练口径](protocol.json) · [评价口径](评价口径.md) · [汇总、逐场景和单条件题型计数](evaluation.json) · [逐题候选分数](scores.json)"]
    if (OUT / "真实商品迁移.md").exists():
        lines += ["", "[真实商品图库的迁移检验](真实商品迁移.md)"]
    (OUT / "实验结果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    source = read(OUT / "scores.json")
    queries = {r["qid"]: r for r in read(TEST / "queries.json")}
    answers = read(TEST / "answers.json")
    rows = [dict(r) for r in source["rows"] if r["split"] == "test"]
    assert len(rows) == len(queries) == len({r["qid"] for r in rows}) == 144
    seeds = list(map(str, source["seeds"]))
    assert seeds == ["0", "1", "2"]
    for r in rows:
        q, ans = queries[r["qid"]], answers[r["qid"]]
        for k in ("reference", "instruction", "candidates"):
            assert r[k] == q[k], (k, r["qid"])
        assert (r["scene"], r["target"], r["axes"]) == (ans["scene"], ans["target"], ans["types"])
        assert len(set(r["candidates"])) == 3 and r["target"] in r["candidates"]
        r["types"] = ans["types"]
        r["statuses"] = {s: {arm: classify(r["scores"][s][arm], r["candidates"], r["target"])
                             for arm in ("A", "B", "B_shuffled")} for s in seeds}
    summary = summarize(rows, seeds)
    write(OUT / "evaluation.json", summary)
    write_report(summary)


if __name__ == "__main__":
    main()
