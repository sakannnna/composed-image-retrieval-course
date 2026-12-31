"""Audit the open-model predictions against FashionIQ IDs and the paired scene tasks."""
from collections import defaultdict

import numpy as np

from broad_edit_probe import ROOT, read, write
from summarize_validation_statistics import components, paired_interval

OUT = ROOT / "results/开源模型实测_20261126"
FASHION = ROOT / "data/fashioniq_dress_val"
SYNTHETIC = ROOT / "data/broad_edits_replication_20261125"
PREVIOUS = ROOT / "results/合成训练对照_20261125"
MODELS = ("clip4cir", "magiclens")
LABELS = {"LinCIR": "LinCIR", "lincir": "LinCIR", "clip4cir": "CLIP4Cir",
          "magiclens": "MagicLens", "qwen": "Qwen"}
RUNS = {"clip4cir": ("clip4cir", ""), "magiclens": ("magiclens", ""),
        "clip4cir_sum": ("clip4cir", "sum_"), "magiclens_sum": ("magiclens", "additive_"),
        "clip4cir_native": ("clip4cir", "native_sum_")}


def read_rows(path):
    data = read(path)
    return data["rows"] if isinstance(data, dict) else data


def audit_fashion():
    manifest = read(FASHION / "manifest.json")
    ids = manifest["query_indices"]
    gallery = set(manifest["ids"])
    assert ids == read(PREVIOUS / "query_order.json")["fashion"] and len(ids) == 2017
    official = read(FASHION / "cap.dress.val.json")
    assert gallery == set(read(FASHION / "split.dress.val.json")) and len(gallery) == 3817
    assert ids == list(range(len(official)))
    rows = [official[i] for i in ids]
    groups = components([dict(reference_img_id=r["candidate"], gt_img_ids=[r["target"]]) for r in rows], "fashion")
    baseline = np.array(read(PREVIOUS / "fashion_original.json")["ranks"])
    ranks = {"LinCIR": baseline}
    top1s = {}
    for name, (folder, prefix) in RUNS.items():
        predictions = read_rows(OUT / folder / (prefix + "ranks.json"))
        by_index = {r["query_index"]: r for r in predictions}
        assert len(predictions) == len(by_index) == len(ids) and set(by_index) == set(ids)
        for i in ids:
            r = by_index[i]
            q = official[i]
            top = r["top10"]
            assert (r["reference"], r["target"]) == (q["candidate"], q["target"])
            assert len(top) == len(set(top)) == 10 and set(top) <= gallery and r["reference"] not in top
            assert 1 <= r["rank"] < len(gallery)
            if r["target"] in top:
                assert r["rank"] == 1 + top.index(r["target"])
            else:
                assert r["rank"] > 10
        ranks[name] = np.array([by_index[i]["rank"] for i in ids])
        top1s[name] = [by_index[i]["top10"][0] for i in ids]
    metrics = {model: {f"top{k}": int((values <= k).sum()) for k in (1, 10, 50)} for model, values in ranks.items()}
    paired = {}
    for left, right in (("LinCIR", "clip4cir"), ("LinCIR", "magiclens"), ("magiclens", "clip4cir"),
                        ("clip4cir_sum", "clip4cir"), ("magiclens_sum", "magiclens"),
                        ("clip4cir_native", "clip4cir")):
        delta = (ranks[right] <= 10).astype(int) - (ranks[left] <= 10).astype(int)
        paired[f"{right} vs {left}"] = dict(gained=int((delta > 0).sum()), lost=int((delta < 0).sum()),
                                            **paired_interval(delta, groups))
    examples = []
    for winner, other in (("clip4cir", "magiclens"), ("magiclens", "clip4cir")):
        cases = np.flatnonzero((ranks[winner] == 1) & (ranks[other] > 10))
        if len(cases):
            j = int(cases[0])
            examples.append(dict(query_index=ids[j], reference=rows[j]["candidate"], target=rows[j]["target"],
                                 captions=rows[j]["captions"], winner=winner, other=other,
                                 other_rank=int(ranks[other][j]), other_first=top1s[other][j]))
    return dict(n=len(ids), gallery=len(gallery), metrics=metrics, paired=paired, examples=examples)


def audit_pairs():
    rows = read(SYNTHETIC / "queries.json")
    official = read(SYNTHETIC / "answers.json")
    old = read(ROOT / "results/多题型独立复测_20261125/outcomes.json")
    pred = {m: {r["qid"]: (r["candidates"],r["scores"][m]) for r in old} for m in ("lincir", "qwen")}
    for name, (folder, prefix) in RUNS.items():
        scored = read_rows(OUT / folder / (prefix + "broad_scores.json"))
        assert len(scored) == len(rows)
        pred[name] = {r["qid"]: (r["candidates"], r["scores"]) for r in scored}
    metrics = {}
    for name, outputs in pred.items():
        assert set(outputs) == set(official) and len(outputs) == 144
        grouped = defaultdict(list)
        by_type = defaultdict(lambda: [0, 0])
        hits = [0, 0]
        ties = 0
        for q in rows:
            key = q["qid"]
            names, values = outputs[key]
            assert names == q["candidates"] and len(values) == len(names) == 3 and np.isfinite(values).all()
            target = official[key]["target"]
            tied = sum(x == max(values) for x in values) > 1
            ties += tied
            won = (not tied and names[int(np.argmax(values))] == target)
            nd = len(official[key]["types"])
            hits[nd - 1] += int(won)
            if nd == 1:
                grouped[q["reference"]].append((target, won))
                counts = by_type[official[key]["types"][0]]
                counts[0] += int(won)
                counts[1] += 1
        assert len(grouped) == 48 and all(len(z) == len({t for t,_ in z}) == 2 for z in grouped.values())
        metrics[name] = dict(single=hits[0], double=hits[1], total=sum(hits), ties=ties,
                             both=sum(all(won for _, won in z) for z in grouped.values()),
                             single_by_type=dict(sorted(by_type.items())))
    return metrics


def main():
    fashion = audit_fashion()
    scenes = audit_pairs()
    real_winner = max(("LinCIR", *MODELS), key=lambda m: fashion["metrics"][m]["top10"])
    toy_winner = max(("lincir", *MODELS), key=lambda m: scenes[m]["total"])
    lines = ["# 两个公开检索模型在本地图库上的表现", "",
             f"在 3,817 件真实连衣裙中，{LABELS[real_winner]} 找回指定商品的次数最多，2,017 条查询有 {fashion['metrics'][real_winner]['top10']} 条排进前十。在同一批 144 道合成三选一中，三个检索模型里 {LABELS[toy_winner]} 答对最多，共 {scenes[toy_winner]['total']} 题。", "",
             "全部 FashionIQ 连衣裙验证查询使用同一图库、原始两条修改描述和商品编号。排除参考商品。模型按自己的图像预处理和编码方式搜索，以下均为初检结果。CLIP4Cir 使用 FashionIQ 监督训练权重，MagicLens 使用公开通用权重。两者的编码器和训练数据均有差异。LinCIR 和 Qwen 使用项目已保存的逐题结果。", "",
             "|模型|排第一 / 2,017|进前十 / 2,017|进前五十 / 2,017|", "|---|---:|---:|---:|"]
    for model in ("LinCIR", *MODELS):
        result = fashion["metrics"][model]
        cells = [f"{n}（{n/2017:.2%}）" for n in result.values()]
        lines.append("|" + "|".join([LABELS[model], *cells]) + "|")
    native = read(OUT / "clip4cir/summary.json")["metrics"]["include_reference_author_text"]
    lines += ["", f"沿用 CLIP4Cir 作者的文字处理、并把参考图保留在图库内，本机前十为 {native['10']/2017:.2%}，前五十为 {native['50']/2017:.2%}。作者报告的同款连衣裙模型为 39.46% 和 64.55%。[扩展论文表 9](https://u-pad.unimc.it/bitstream/11393/317970/1/compressed_manuscript.pdf#page=16)"]
    native = read(OUT / "magiclens/summary.json")["metrics"]["include_reference_author_text"]
    lines += ["", f"MagicLens 按作者的文字处理并保留参考图，本机前十为 {native['10']/2017:.2%}，前五十为 {native['50']/2017:.2%}。论文中对应的 4.65 亿参数 CLIP-L 版本为 25.5% 和 46.1%。[论文表 12](https://openreview.net/pdf?id=Zc22RDtsvP)"]
    lines += ["", "|前十命中的配对比较|纠正|丢失|净增百分点|95% 配对区间|", "|---|---:|---:|---:|---|"]
    for pair, r in fashion["paired"].items():
        if "_sum" in pair or "_native" in pair:
            continue
        lo, hi = r["paired_cluster_bootstrap_95_percentile_interval"]
        names = [LABELS[p] for p in pair.split(" vs ")]
        lines.append(f"|{' 对比 '.join(names)}|{r['gained']}|{r['lost']}|{r['difference_percentage_points']:+.2f}|[{lo:+.2f}, {hi:+.2f}]|")
    if fashion["examples"]:
        lines += ["", "## 两个模型选了什么", "",
                  "按原始题号选取每个方向的首例：一个模型把指定商品排第一，另一模型的前十漏掉该商品。"]
        for r in fashion["examples"]:
            links = [f"[{label}](../../data/fashioniq_dress_val/images/{r[key]}.jpg)" for key, label in
                     (("reference", "参考图"), ("target", "指定商品"), ("other_first", "另一模型的首选"))]
            lines += ["", f"第 {r['query_index']} 题（原文件索引），原文要求 “{' / '.join(r['captions'])}”。"
                      f"{LABELS[r['winner']]} 将指定商品排第一，{LABELS[r['other']]} 将其排在第 {r['other_rank']}。{' · '.join(links)}"]
    lines += ["", "## 同图换指令", "",
              "同一组 12 个合成场景、48 张参考图片，144 题。每张参考图对应两道单条件题和一道双条件题，都是三选一，独占首位才记对。Qwen 是逐候选双图复核，用来观察检索与给定候选后核验的差别。", "",
              "|模型|单条件 / 96|双条件 / 48|总计 / 144|成对两问都对 / 48|", "|---|---:|---:|---:|---:|"]
    methods = ("lincir", *MODELS, "qwen")
    for name in methods:
        r = scenes[name]
        lines.append(f"|{LABELS[name]}|{r['single']}|{r['double']}|{r['total']}|{r['both']}|")
    lines += ["", "这 144 题是项目已有的独立复测批次。成对两问都对，指的是同一张参考图配两条不同要求，两次都选中各自的目标。以下按单条修改要求拆开，题目共用场景，每类的结果适合定位差异。", "",
              "|单条件题型|" + "|".join(LABELS[m] for m in methods) + "|",
              "|---|" + "---:|" * len(methods)]
    for kind in scenes["lincir"]["single_by_type"]:
        cells = ["/".join(map(str, scenes[m]["single_by_type"][kind])) for m in methods]
        lines.append("|" + "|".join([kind, *cells]) + "|")
    lines += ["", "## 固定模型权重，改变图文组合方式", "",
              "每个模型各自复用完全相同的图像和文字编码。等权版本分别归一化参考图和文本向量后将它们相加，候选使用归一化的视觉向量。CLIP4Cir 的三种版本共用同一候选向量。MagicLens 的原方法还对候选图与空文本做融合，因此它的对照同时涉及查询与候选两端。", "",
              "|骨干及组合方式|前十命中 / 2,017|单条件 / 96|双条件 / 48|三选一合计 / 144|两问都对 / 48|", "|---|---:|---:|---:|---:|---:|"]
    for m in MODELS:
        variants = [(m + "_sum", "等权相加"), (m, "官方融合")]
        if m == "clip4cir":
            variants.insert(1, ("clip4cir_native", "作者的直接相加"))
        for method, title in variants:
            top = fashion["metrics"][method]["top10"]
            s = scenes[method]
            lines.append(f"|{LABELS[m]} {title}|{top}（{top/2017:.2%}）|{s['single']}|{s['double']}|{s['total']}|{s['both']}|")
    for m in MODELS:
        r = fashion["paired"][f"{m} vs {m}_sum"]
        lo, hi = r["paired_cluster_bootstrap_95_percentile_interval"]
        lines += ["", f"{LABELS[m]} 从等权相加切换到官方融合后，前十多找回 {r['gained']} 题，同时丢失 {r['lost']} 题，净变化 {r['difference_percentage_points']:+.2f} 个百分点。按共享商品分组重采样的配对区间为 [{lo:+.2f}, {hi:+.2f}]。"]
    lines += ["", "CLIP4Cir 作者的直接相加保留图文特征原始长度，再归一化合成向量。等权相加则先把两边的特征都缩放到单位长度。"]
    authored = fashion["paired"]["clip4cir vs clip4cir_native"]
    lines += ["", f"以作者自己的直接相加为基准，CLIP4Cir 官方融合的前十命中变化为 {authored['difference_percentage_points']:+.2f} 个百分点，额外命中 {authored['gained']} 题，丢失 {authored['lost']} 题。",
              "", f"合成题中，MagicLens 的等权相加在单条件为 {scenes['magiclens_sum']['single']}/96、双条件为 {scenes['magiclens_sum']['double']}/48；官方融合分别为 {scenes['magiclens']['single']}/96 和 {scenes['magiclens']['double']}/48。改变组合方式在两类题上呈现相反方向。这批场景可用于提出假设，确认能否推广需要换场景再测。"]
    lines += ["", "[CLIP4Cir 官方代码与权重说明](https://github.com/ABaldrati/CLIP4Cir) · [MagicLens 官方代码与权重说明](https://github.com/google-deepmind/magiclens)"]
    parity = read(OUT / "magiclens/parity.json")
    assert parity["passed"] and parity["token_ids_match"]
    error = max(r["max_abs"] for r in parity["per_example"])
    lines += ["", f"MagicLens 使用官方 Large 权重，Windows 显卡推理与作者的 JAX CPU 代码逐项比对了两条查询与一张候选的输出。三组分词一致，归一化向量的最大绝对偏差为 {error:.2g}。[移植核验](magiclens/parity.json)",
              "", "从项目的 experiments/cir_pilot 目录使用本地环境依次运行 scripts/clip4cir_fashion_run.py、scripts/magiclens_fashion_run.py。官方向量核对使用 scripts/magiclens_jax_parity.py 的 reference 和 compare 两步。最后运行 scripts/compare_open_cir.py 可重新生成本页。"]
    lines += ["", "[逐项核对汇总](comparison.json) · [CLIP4Cir 逐题名次](clip4cir/ranks.json) · [MagicLens 逐题名次](magiclens/ranks.json) · [LinCIR 局部输入对照](../局部区域上限对照_20261126/实验结果.md)"]
    write(OUT / "comparison.json", dict(fashion=fashion, scenes=scenes))
    (OUT / "实验结果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
