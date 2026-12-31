"""Evaluate a fixed, text-only choice between two frozen retrieval branches."""
from collections import Counter

import numpy as np

from broad_edit_probe import ROOT, read, write
from score_fresh_paired_edits import attach_predictions
from summarize_validation_statistics import components, paired_interval

OUT = ROOT / "results/按指令选择融合方式_20261126"
MODELS = {"clip4cir": "CLIP4Cir", "magiclens": "MagicLens"}
SETS = {
    "broad_replication": (ROOT / "data/broad_edits_replication_20261125", ROOT / "results/开源模型实测_20261126"),
    "broad_fresh": (ROOT / "data/paired_edits_fresh_20261126", ROOT / "results/新场景多改与漏改_20261126"),
    "whatsup": (ROOT / "data/whatsup_paired_transfer_20261126", OUT / "whatsup"),
}


def index(items, key):
    out = {str(v[key]): v for v in items}
    assert len(items) == len(out)
    return out


def route_data(raw, questions):
    by_id = index(raw, "qid")
    assert set(by_id) == {q["qid"] for q in questions}
    routes = []
    for row in questions:
        route = by_id[row["qid"]]
        assert route["instruction"] == row["instruction"]
        assert route["route"] in {"single", "multi", "unclear"}
        routes.append(route["route"])
    return routes


def comparison(actual, baseline, groups):
    delta = np.array(actual, dtype=int) - np.array(baseline, dtype=int)
    stats = paired_interval(delta, groups, seed=20261126)
    return dict(gained=int((delta == 1).sum()), lost=int((delta == -1).sum()), **stats)


def overlap(official_hits):
    clip, magic = official_hits["clip4cir"], official_hits["magiclens"]
    return dict(both=int(sum(clip & magic)), clip_only=int(sum(clip & ~magic)),
                magic_only=int(sum(~clip & magic)), neither=int(sum(~clip & ~magic)))


def test_choices(key, routed):
    data, results = SETS[key]
    questions = read(data / "queries.json")
    answers = read(data / "answers.json")
    boards = read(data / "provenance.json") if key == "broad_replication" else None
    routes = route_data(routed, questions)
    for row in questions:
        a = answers[row["qid"]]
        if boards:
            files = boards[a["scene"]]["images"]
            ref = files.index(row["reference"])
            row.update(ref_state=ref, mask=ref ^ files.index(a["target"]),
                       candidate_states=[files.index(n) for n in row["candidates"]])
        else:
            for field in ("ref_state", "mask", "candidate_states"):
                row[field] = a[field]
        assert row["candidate_states"][row["candidates"].index(a["target"])] == row["ref_state"] ^ row["mask"]
        row["group"] = a["pair_id"] if key == "whatsup" else a["scene"]
    groups = [q["group"] for q in questions]
    singles = np.array([q["mask"] != 3 for q in questions])
    switch = np.array([r == "single" for r in routes])
    summary = dict(n=len(questions), single=int(singles.sum()), double=int((~singles).sum()),
                   groups=len(set(groups)), route_counts=dict(Counter(routes)),
                   single_taken_on_single=int(np.sum(switch & singles)),
                   official_taken_on_double=int(np.sum(~switch & ~singles)), models={})
    decisions, official_hits = [], {}
    for model in MODELS:
        control = "sum_broad_scores.json"
        if boards:
            control = "native_sum_broad_scores.json" if model == "clip4cir" else "additive_broad_scores.json"
        for method, filename in (("official", "broad_scores.json"), ("sum", control)):
            attach_predictions(questions, method, results / model / filename)
        full = np.array([q["outcomes"]["official"] for q in questions])
        official_hits[model] = full == "correct"
        simple = np.array([q["outcomes"]["sum"] for q in questions])
        adaptive = np.where(switch, simple, full)
        known = np.where(singles, simple, full)
        metrics = {}
        for name, labels in (("official", full), ("sum", simple), ("routed", adaptive), ("known_count", known)):
            metrics[name] = dict(correct=int(sum(labels == "correct")),
                                 single_correct=int(sum(singles & (labels == "correct"))),
                                 overedit=int(sum(singles & (labels == "overedit"))),
                                 wrong_axis=int(sum(singles & (labels == "wrong_axis"))),
                                 omissions=int(sum(~singles & np.isin(labels, ["missing_A", "missing_B"]))),
                                 ties=int(sum(labels == "tie")))
        for label, baseline in (("vs_official", full), ("vs_sum", simple)):
            metrics[label] = comparison(adaptive == "correct", baseline == "correct", groups)
        summary["models"][model] = metrics
        for q, route, label in zip(questions, routes, adaptive, strict=True):
            method = "sum" if route == "single" else "official"
            decisions.append(dict(qid=q["qid"], model=model, route=route, branch=method,
                                  choice=q["choices"][method], target=answers[q["qid"]]["target"], outcome=str(label)))
    summary["official_overlap"] = overlap(official_hits)
    return summary, decisions


def test_shirt(routed):
    data = ROOT / "data/fashioniq_shirt_val"
    source = read(data / "cap.shirt.val.json")
    gallery = set(read(data / "split.shirt.val.json"))
    assert len(source) == 2038 and len(gallery) == 6346
    queries = [dict(qid=str(i), instruction=" and ".join(c.strip().rstrip(" .,!?:;").strip() for c in q["captions"]))
               for i, q in enumerate(source)]
    routes = route_data(routed, queries)
    switch = np.array([r == "single" for r in routes])
    groups = components([dict(reference_img_id=q["candidate"], gt_img_ids=[q["target"]]) for q in source], "fashion")
    summary = dict(n=len(source), gallery=len(gallery), route_counts=dict(Counter(routes)), groups=len(set(groups)), models={})
    decisions, official_hits = [], {}
    for model in MODELS:
        files = OUT / "shirt" / model
        ranks = {}
        for method, filename in (("official", "ranks.json"), ("sum", "sum_ranks.json")):
            raw = read(files / filename)
            predictions = index(raw["rows"] if isinstance(raw, dict) else raw, "query_index")
            assert set(predictions) == {q["qid"] for q in queries}
            values = []
            for i, row in enumerate(source):
                p = predictions[str(i)]
                assert (row["candidate"], row["target"]) == (p["reference"], p["target"])
                assert p["target"] != p["reference"] and {p["target"], p["reference"]} <= gallery
                assert 1 <= p["rank"] < len(gallery)
                values.append(p["rank"])
            ranks[method] = np.array(values)
        ranks["routed"] = np.where(switch, ranks["sum"], ranks["official"])
        official_hits[model] = ranks["official"] <= 10
        metrics = {label: {f"top{k}": int(sum(r <= k)) for k in (1, 10, 50)} for label, r in ranks.items()}
        for baseline in ("official", "sum"):
            metrics["vs_" + baseline] = comparison(ranks["routed"] <= 10, ranks[baseline] <= 10, groups)
        summary["models"][model] = metrics
        for q, r, rank in zip(queries, routes, ranks["routed"], strict=True):
            decisions.append(dict(qid=q["qid"], model=model, route=r, branch="sum" if r == "single" else "official",
                                  target_rank=int(rank)))
    summary["official_overlap"] = overlap(official_hits)
    return summary, decisions


def write_report(results):
    names = {"broad_replication": "旧合成第一组", "broad_fresh": "旧合成第二组", "whatsup": "新组实拍题"}
    lines = ["# 一张参考图加一条要求，怎样选择图文融合方式？", "",
             "上一轮两款模型都答对 84/144 题。共同答对的只有 52 题，另各有 32 题由其中一款独自答对。这个差别说明两者有互补空间。能否使用它，取决于做题前能否选对打分方式。",
             "", "本轮先固定规则。只把用户的英文原话交给本机冻结的 Qwen3-VL-2B 判断。如果只要求改变一项，用该检索模型的简单相加；多项和不明确都走官方融合。两款检索器分别和自己的两种固定方法比较。", "",
             "## 三张候选图中选出完全满足要求的一张", "",
             "下表是正确题数。“已知项数”是评测者直接提供单项或双项标签再执行同一规则，用来估计指令判断对结果的影响。这列不参与真实方法成绩。", "",
             "|题集|模型|固定官方|固定相加|只读原话来选|已知项数来选|总题数|", "|---|---|---:|---:|---:|---:|---:|"]
    for key in SETS:
        r = results[key]
        for m, values in r["models"].items():
            cells = [str(values[k]["correct"]) for k in ("official", "sum", "routed", "known_count")]
            lines.append("|" + "|".join([names[key], MODELS[m], *cells, str(r["n"])]) + "|")
    real = results["whatsup"]
    lines += ["", "合成两组都曾用于提出假设。新组实拍题从已有的 What'sUp Controlled A 照片构造，共 400 张图片、50 对物体、1,200 题，测试物体身份和相对位置。照片为实拍，指令由模板生成。"
              "同一物体在两个位置的背景往往更接近，不能把选对图直接归因为理解了方位词。[抽样目视与拍摄线索检查](../../data/whatsup_paired_transfer_20261126/实拍核对.md)",
              "", f"实拍题里，{real['single']} 个单项请求中有 {real['single_taken_on_single']} 个被分配到相加，{real['double']} 个双项请求中有 {real['official_taken_on_double']} 个被分配到官方融合。以下可直接检查误差发生在哪一环。", "",
              "|实拍错误|模型|固定官方|固定相加|只读原话来选|已知项数来选|", "|---|---|---:|---:|---:|---:|"]
    for m, values in real["models"].items():
        for metric, label in (("overedit","单项多改 / 800"),("omissions","双项漏改 / 400")):
            counts = [str(values[k][metric]) for k in ("official","sum","routed","known_count")]
            lines.append("|" + "|".join([label, MODELS[m], *counts]) + "|")
    shirt = results["shirt"]
    lines += ["", "## 真实商品能否进入用户看到的前十", "",
              f"FashionIQ 衬衫验证集共 {shirt['gallery']:,} 个商品、{shirt['n']:,} 条自然语言查询。各方法都从完整图库检索，排除参考商品。"
              "衬衫是本项目此次新评测的品类，CLIP4Cir 的发布权重接受过 FashionIQ 领域监督。两条商品描述可能互相重复。它们合并后作为原文交给文本模型。",
              "", "|模型及方法|第一名|前十|前五十|", "|---|---:|---:|---:|"]
    for m, values in shirt["models"].items():
        for key, label in (("official","固定官方"),("sum","固定相加"),("routed","只读原话来选")):
            cells = [f"{values[key][k]}（{values[key][k]/shirt['n']:.2%}）" for k in ("top1","top10","top50")]
            lines.append("|" + "|".join([MODELS[m] + " " + label, *cells]) + "|")
    rc = shirt["route_counts"]
    lines += ["", f"原文被判为单项 {rc.get('single',0)} 条、多项 {rc.get('multi',0)} 条、不明确 {rc.get('unclear',0)} 条。该公开数据没有修改项数真值，不能据此报告自然语言分类准确率。", "",
              "|外部测试与指标|模型|自动选择减去较强固定方法（百分点）|配对 95% 区间|新增命中 / 丢失命中|", "|---|---|---:|---|---|"]
    for item, r, metric in (("实拍三选一", real, "correct"), ("衬衫前十", shirt, "top10")):
        for m, v in r["models"].items():
            best = max(("official","sum"), key=lambda x: v[x][metric])
            c = v["vs_" + best]
            lo, hi = c["paired_cluster_bootstrap_95_percentile_interval"]
            lines.append(f"|{item}|{MODELS[m]}|{c['difference_percentage_points']:+.2f}|[{lo:+.2f}, {hi:+.2f}]|{c['gained']} / {c['lost']}|")
    lines += ["", "固定方法按该测试任务上的较高正确数展示，同时保留前表两条固定方法的全部分数。区间按实拍物体对、衬衫关联商品组配对重采样，各 10,000 次。", "",
              "## 这次实验对方法选择的意义", ""]
    for model, name in MODELS.items():
        app, lab = shirt["models"][model], real["models"][model]
        best = max(app[k]["top10"] for k in ("official","sum"))
        best_lab = max(lab[k]["correct"] for k in ("official","sum"))
        lines += [f"{name} 在实拍四态题上按原文选择，相对较强固定方法的命中数变化为 {lab['routed']['correct'] - best_lab:+d}。"
                  f"直接提供真实项数再选时，变化为 {lab['known_count']['correct'] - best_lab:+d}。在完整衬衫图库中，前十命中数变化为 {app['routed']['top10'] - best:+d}。", ""]
    lines += [
              "本实验检查按指令选择方法能否改善初检。项目另一项实证结果是，对 LinCIR 实际找到的前十个候选逐图复核。它在固定 MA-CIR 留出集将首位命中率从 25.05% 提到 38.31%，在先前看过的 CIRCO 公开验证集将 mAP@10 从 12.27% 提到 22.21%。两项指标各自按数据集解释。候选中没有目标时，复核无法将它找回。[冻结配置的验证记录](../固定验证_20261118/README.md)",
              "", "[事前约定](测试前约定.md) · [路由提示](route_protocol.json) · [原话和分支选择](routes.json) · [统计与全部配对区间](汇总.json) · [逐题结果](路由逐题结果.json)"]
    (OUT / "实验结果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    routes = read(OUT / "routes.json")
    report, decisions = {}, {}
    for key in SETS:
        report[key], decisions[key] = test_choices(key, routes[key])
    report["shirt"], decisions["shirt"] = test_shirt(routes["shirt"])
    write(OUT / "路由逐题结果.json", decisions)
    write(OUT / "汇总.json", report)
    write_report(report)
    print({k: {m: s["routed"] for m, s in v["models"].items()} for k, v in report.items()})


if __name__ == "__main__":
    main()
