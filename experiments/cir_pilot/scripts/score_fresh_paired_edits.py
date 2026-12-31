"""Audit candidate identities and count over-edits and omissions on the fresh scene boards."""
from collections import Counter, defaultdict
from itertools import product
from urllib.parse import quote

import numpy as np

from broad_edit_probe import ROOT, read, write
from summarize_validation_statistics import paired_interval

DATA = ROOT / "data/paired_edits_fresh_20261126"
OUT = ROOT / "results/新场景多改与漏改_20261126"
METHODS = {
    "clip4cir": ("CLIP4Cir 官方融合", "clip4cir", "broad_scores.json"),
    "clip4cir_sum": ("CLIP4Cir 原生相加", "clip4cir", "sum_broad_scores.json"),
    "magiclens": ("MagicLens 官方融合", "magiclens", "broad_scores.json"),
    "magiclens_sum": ("MagicLens 等权相加", "magiclens", "sum_broad_scores.json"),
}
SINGLE = ("correct", "overedit", "wrong_axis", "tie")
DOUBLE = ("correct", "missing_A", "missing_B", "tie")


def questions():
    rows = read(DATA / "queries.json")
    answers = read(DATA / "answers.json")
    assert len(rows) == len({r["qid"] for r in rows}) == len(answers)
    by_scene = defaultdict(list)
    result = []
    for row in rows:
        answer = answers[row["qid"]]
        ref = answer["ref_state"]
        mask = answer["mask"]
        states = answer["candidate_states"]
        names = row["candidates"]
        assert 0 <= ref <= 3 and mask in (1, 2, 3)
        assert len(states) == len(names) == len(set(names)) == 3
        assert set(states) == set(range(4)) - {ref} and row["reference"] not in names
        assert names[states.index(ref ^ mask)] == answer["target"]
        assert len(answer["axis_names"]) == 2 and row["instruction"].strip()
        full = dict(row, **{k: answer[k] for k in ("scene", "ref_state", "mask", "target", "candidate_states", "axis_names")})
        by_scene[answer["scene"]].append(full)
        result.append(full)
    image_set = set()
    for group in by_scene.values():
        files = {q["ref_state"]: q["reference"] for q in group}
        assert len(group) == 12 and len(set(files.values())) == 4
        assert {(q["ref_state"], q["mask"]) for q in group} == set(product(range(4), (1, 2, 3)))
        assert len({tuple(q["axis_names"]) for q in group}) == 1
        for q in group:
            assert files[q["ref_state"]] == q["reference"]
            assert [files[s] for s in q["candidate_states"]] == q["candidates"]
        for name in files.values():
            assert (DATA / "images" / name).is_file()
            assert name not in image_set, f"Reused image name across scenes: {name}"
            image_set.add(name)
    return result


def classify(ref, desired, candidate_states, scores):
    assert len(scores) == 3 and np.isfinite(scores).all()
    top = np.flatnonzero(np.asarray(scores) == max(scores))
    if len(top) != 1:
        return "tie", None
    choice = int(top[0])
    changed = ref ^ candidate_states[choice]
    if changed == desired:
        return "correct", choice
    if desired == 3:
        return ("missing_A" if changed == 2 else "missing_B"), choice
    return ("overedit" if changed == 3 else "wrong_axis"), choice


def attach_predictions(rows, method, path):
    predictions = read(path)
    by_id = {p["qid"]: p for p in predictions}
    assert len(by_id) == len(predictions) == len(rows)
    for q in rows:
        p = by_id[q["qid"]]
        assert p["candidates"] == q["candidates"]
        label, idx = classify(q["ref_state"], q["mask"], q["candidate_states"], p["scores"])
        q.setdefault("outcomes", {})[method] = label
        q.setdefault("choices", {})[method] = None if idx is None else q["candidates"][idx]


def counts(rows, method):
    single = Counter(q["outcomes"][method] for q in rows if q["mask"] != 3)
    double = Counter(q["outcomes"][method] for q in rows if q["mask"] == 3)
    assert set(single) <= set(SINGLE) and set(double) <= set(DOUBLE)
    picks = defaultdict(list)
    for q in rows:
        picks[q["reference"]].append(q["choices"][method])
    assert all(len(x) == 3 for x in picks.values())
    return dict(single={k: single[k] for k in SINGLE}, double={k: double[k] for k in DOUBLE},
                total_correct=single["correct"] + double["correct"],
                reference_count=len(picks),
                same_pick_all_three=sum(None not in x and len(set(x)) == 1 for x in picks.values()),
                references_with_tie=sum(None in x for x in picks.values()))


def previous_counts():
    data = ROOT / "data/broad_edits_replication_20261125"
    previous = ROOT / "results/开源模型实测_20261126"
    boards, answers, rows = (read(data / filename) for filename in ("provenance.json", "answers.json", "queries.json"))
    for q in rows:
        a = answers[q["qid"]]
        # The previous batch saved tiles in state order 00, 01, 10, 11.
        states = boards[a["scene"]]["images"]
        ref = states.index(q["reference"])
        q.update(ref_state=ref, mask=ref ^ states.index(a["target"]), candidate_states=[states.index(n) for n in q["candidates"]])
    results = {}
    for method, (_, folder, name) in METHODS.items():
        if method == "clip4cir_sum":
            name = "native_sum_broad_scores.json"
        elif method == "magiclens_sum":
            name = "additive_broad_scores.json"
        attach_predictions(rows, method, previous / folder / name)
        results[method] = counts(rows, method)
    return results


def paired(rows, left, right):
    out = {}
    for quantity, group, labels in (
        ("single_accuracy", "single", {"correct"}), ("overedit", "single", {"overedit"}),
        ("wrong_axis", "single", {"wrong_axis"}), ("double_accuracy", "double", {"correct"}),
        ("omission", "double", {"missing_A", "missing_B"}),
    ):
        subset = [q for q in rows if (q["mask"] == 3) == (group == "double")]
        differences = [int(q["outcomes"][right] in labels) - int(q["outcomes"][left] in labels) for q in subset]
        out[quantity] = paired_interval(differences, [q["scene"] for q in subset], seed=20261126)
    return out


def example_lines(rows, desired_outcomes, title):
    # Prefer a shared failure, otherwise use the first occurrence in query-list order.
    models = ("clip4cir", "magiclens")
    cases = [(q, [m for m in models if q["outcomes"][m] in desired_outcomes]) for q in rows]
    q, failing = max(cases, key=lambda case: len(case[1]))
    if not failing:
        return []
    part = "、".join(q["axis_names"][j] for j in (0, 1) if q["mask"] & (1 << j))
    lines = ["", f"**{title}（{q['qid']}）**　该题要求修改{part}。原指令为 “{q['instruction']}”。"]
    selected = {}
    for m in failing:
        selected.setdefault(q["choices"][m], []).append(METHODS[m][0].split()[0])
    links = [("参考图", q["reference"]), ("应选图", q["target"])]
    for name, model_names in selected.items():
        state = q["candidate_states"][q["candidates"].index(name)]
        changed = state ^ q["ref_state"]
        changed_parts = "、".join(q["axis_names"][j] for j in (0, 1) if changed & (1 << j))
        names = "、".join(model_names)
        lines.append(f"{names} 的首选图改了{changed_parts}。")
        links.append((names + " 首选", name))
    lines.append(" · ".join(f"[{label}](../../data/paired_edits_fresh_20261126/images/{quote(name)})" for label, name in links))
    return lines


def report(rows, stats, contrasts, by_scene, prior):
    singles = sum(q["mask"] != 3 for q in rows)
    doubles = len(rows) - singles
    clip, magic = (stats[m] for m in ("clip4cir", "magiclens"))
    lines = ["# 新场景中，模型多改了什么、漏改了什么", "",
             f"在 {len(by_scene)} 个新生成的场景里，CLIP4Cir 共答对 {clip['total_correct']}/{len(rows)}，MagicLens 共答对 {magic['total_correct']}/{len(rows)}。只要求改一项时，前者有 {clip['single']['overedit']}/{singles} 次连另一项也改了，后者有 {magic['single']['overedit']}/{singles} 次。同时要求改两项时，两者分别有 {clip['double']['correct']}/{doubles} 和 {magic['double']['correct']}/{doubles} 次把两项都改对。", "",
             f"{len(rows)//3} 张图轮流作为参考，每次都在同场景的另外三张图里选一张。以下的“改”指候选图相对参考图的属性差异。", "",
             "## 只改一项", "",
             f"每行共 {singles} 题。“多改”表示要求的属性改对了，同时改了应保留的另一项。“只改错项”表示要求的属性没动，只有另一项改变。", "",
             "|方法|正确|多改|只改错项|并列首位|", "|---|---:|---:|---:|---:|"]
    for m, s in stats.items():
        lines.append("|" + "|".join([METHODS[m][0]] + [str(s["single"][k]) for k in SINGLE]) + "|")
    for m in ("clip4cir", "magiclens"):
        s = stats[m]["single"]
        errors = s["overedit"] + s["wrong_axis"]
        if errors:
            lines += ["", f"{METHODS[m][0]}的 {errors} 次有唯一首选的单项失误中，{s['overedit']} 次多改（{s['overedit']/errors:.1%}），{s['wrong_axis']} 次只改错项。"]
    lines += ["", "每道单项题恰有一个“多改”和一个“只改错项”的选项。均匀随机作答时，多改占全部选择的三分之一，占错误选择的一半。"]
    lines += ["", "## 同时改两项", "",
              f"每行共 {doubles} 题。A 和 B 是每个场景预先标定的两种属性。漏改 A 表示只改了 B，漏改 B 表示只改了 A。", "",
              "|方法|正确|漏改 A|漏改 B|并列首位|", "|---|---:|---:|---:|---:|"]
    for m, s in stats.items():
        lines.append("|" + "|".join([METHODS[m][0]] + [str(s["double"][k]) for k in DOUBLE]) + "|")
    lines += ["", "## 同一参考图换三条指令", "",
              "一次要求只改 A，一次只改 B，一次要求两项都改。三道题各自的正确候选均不同。下表用图片身份核对三次首选，最高分并列单独计数。", "",
              "|方法|三问都选了同一张图 / 参考图数|至少一问并列的参考图数|全部题答对数|", "|---|---:|---:|---:|"]
    for m, s in stats.items():
        lines.append(f"|{METHODS[m][0]}|{s['same_pick_all_three']}/{s['reference_count']}|{s['references_with_tie']}|{s['total_correct']}/{len(rows)}|")
    lines += ["", "## 官方融合改变了哪些结果", "",
              "每套模型都使用固定的图像、文本编码器和权重。CLIP4Cir 的对照使用作者原生直接相加，候选向量相同。MagicLens 的相加对照先将图文向量分别归一化，图库使用视觉向量，因此查询和候选两端的组合方式都会变化。", "",
              "|配对差值（百分点）|单项正确率|单项多改率|双项正确率|双项漏改率|", "|---|---:|---:|---:|---:|"]
    for pair, measures in contrasts.items():
        left, right = pair.split(" -> ")
        cells = [f"{METHODS[right][0]} 减 {METHODS[left][0]}"]
        for measure in ("single_accuracy", "overedit", "double_accuracy", "omission"):
            value = measures[measure]
            lo, hi = value["paired_cluster_bootstrap_95_percentile_interval"]
            cells.append(f"{value['difference_percentage_points']:+.1f} [{lo:+.1f}, {hi:+.1f}]")
        lines.append("|" + "|".join(cells) + "|")
    lines += ["", "区间为固定种子的 10,000 次按场景配对重采样结果，每次抽取整个场景并保留该场景下所有模型和题目。场景数量有限，区间只描述本批结果的不确定性。",
              "", "上一批合成场景里，从相加改用官方融合，两个模型都出现单项多改增加、双项漏改减少。下面使用两批各自的真实逐题分数复核这一方向。箭头从相加指向官方融合。[上一批的固定权重对照](../开源模型实测_20261126/实验结果.md)"]
    for model, label in (("clip4cir", "CLIP4Cir"), ("magiclens", "MagicLens")):
        base, full = stats[model + "_sum"], stats[model]
        before, after = prior[model + "_sum"], prior[model]
        over = [s["single"]["overedit"] for s in (before, after, base, full)]
        omit = [s["double"]["missing_A"] + s["double"]["missing_B"] for s in (before, after, base, full)]
        repeated = "本批两项变化方向均与上一批一致。" if over[3] > over[2] and omit[3] < omit[2] else "本批没有同时出现上一批的两个方向。"
        lines += ["", f"{label} 上一批单项多改 {over[0]}→{over[1]}（共 96 题），双项漏改 {omit[0]}→{omit[1]}（共 48 题）。本批单项多改 {over[2]}→{over[3]}（共 {singles} 题），双项漏改 {omit[2]}→{omit[3]}（共 {doubles} 题）。{repeated}"]
    lines += ["",
              "## 分场景核对", "",
              "|场景|属性 A / B|CLIP4Cir 单项多改 / 8|MagicLens 单项多改 / 8|CLIP4Cir 双项漏改 / 4|MagicLens 双项漏改 / 4|",
              "|---|---|---:|---:|---:|---:|"]
    for scene, scene_rows in by_scene.items():
        cs, ms = (counts(scene_rows, m) for m in ("clip4cir", "magiclens"))
        omissions = [s["double"]["missing_A"] + s["double"]["missing_B"] for s in (cs, ms)]
        axes = " / ".join(scene_rows[0]["axis_names"])
        lines.append(f"|{scene}|{axes}|{cs['single']['overedit']}|{ms['single']['overedit']}|{omissions[0]}|{omissions[1]}|")
    lines += ["", "## 对照图片", "", "每种错误优先展示两个完整模型共同出现的首例，若没有共同失误则取任一完整模型出现的首例。"]
    lines += example_lines(rows, {"overedit"}, "要求只改一项，实际选了两项都变")
    lines += example_lines(rows, {"missing_A", "missing_B"}, "要求两项都改，实际只选中一项变化")
    lines += ["", "## 解读范围", "",
              "三选一的候选集排除了原参考图。双项题中，任一独占首位的错误候选都恰好只改了一项，因此没有平票时双项漏改率就等于答错率。这组题无法测量选择完全原样、两项都不改的频率。单项题的错误候选则明确区分了多改和只改错项。场景来自同一生成工作流程，结论针对这批场景。", "",
              "[逐题看图](逐题看图.html) · [逐题选择与判分](逐题判分.json) · [汇总与配对区间](统计.json) · [全部题目](../../data/paired_edits_fresh_20261126/queries.json)"]
    return "\n".join(lines) + "\n"


def main():
    rows = questions()
    by_scene = defaultdict(list)
    for q in rows:
        by_scene[q["scene"]].append(q)
    stats = {}
    for m, (_, folder, filename) in METHODS.items():
        attach_predictions(rows, m, OUT / folder / filename)
        stats[m] = counts(rows, m)
    contrasts = {f"{l} -> {r}": paired(rows, l, r) for l, r in
                 (("clip4cir_sum", "clip4cir"), ("magiclens_sum", "magiclens"), ("clip4cir", "magiclens"))}
    prior = previous_counts()
    write(OUT / "逐题判分.json", rows)
    write(OUT / "统计.json", dict(scene_count=len(by_scene), question_count=len(rows), methods=stats,
                                paired=contrasts, previous_batch=prior,
                                scene_counts={s: {m: counts(v, m) for m in METHODS} for s,v in by_scene.items()}))
    (OUT / "实验结果.md").write_text(report(rows, stats, contrasts, by_scene, prior), encoding="utf-8")


if __name__ == "__main__":
    main()
