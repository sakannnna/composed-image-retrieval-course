"""Compare two frozen retrievers with the same two-clause reranker on fresh query IDs."""
import argparse
import hashlib
import random

import numpy as np

from broad_edit_probe import ROOT, read, write
from fashion_clause_transfer import DATA, OUT as FIRST
from fashion_top10_pipeline import OUT as SECOND
from summarize_validation_statistics import components, paired_interval

OUT = ROOT / "results/FashionIQ微调与原版端到端对照_20261125"
TRAINING = ROOT / "results/合成训练对照_20261125"
ARMS = ("original", "adapted")
SEED = 2026112504


def prepare():
    import torch
    from train_synthetic_transfer import Retriever, load_fashion, sha

    excluded = {r["qid"] for path in (FIRST / "fixed_pools.json", SECOND / "sample.json") for r in read(path)}
    ids = read(DATA / "manifest.json")["query_indices"]
    available = sorted(i for i in ids if f"f{i:04}" not in excluded)
    assert len(excluded) == 230 and len(available) == 1787
    sample = sorted(random.Random(SEED).sample(available, 200))
    checkpoint = TRAINING / "20261124/A.pt"
    assert sha(checkpoint) == read(TRAINING / "training.json")["runs"]["20261124"]["A"]["checkpoint_sha256"]
    write(OUT / "protocol.json", dict(seed=SEED, query_ids=sample, excluded_ids=sorted(excluded),
          checkpoint_sha256=sha(checkpoint), top_k=10, scoring="arithmetic mean of the two Yes-No margins",
          ties="keep retriever order", primary="paired difference in reranked official top-one hits"))
    model = Retriever()
    data = load_fashion(model)
    assert ids == data["query_ids"] == read(TRAINING / "query_order.json")["fashion"]
    rows = {}
    selected = set(sample)
    for arm in ARMS:
        previous = TRAINING / "fashion_original.json"
        if arm == "adapted":
            model.restore(torch.load(checkpoint, map_location="cpu", weights_only=True)["weights"])
            previous = checkpoint.parent / "fashion_A.json"
        expected = read(previous)
        embeddings = model.predict(data["x"], data["eos"])
        for start in range(0, len(ids), 64):
            block = ids[start:start + 64]
            scores = (embeddings[start:start + len(block)] @ data["gallery"].T).cpu().numpy()
            assert np.isfinite(scores).all()
            scores[np.arange(len(block)), data["ref"][start:start + len(block)]] = -np.inf
            for j, i in enumerate(block):
                if i not in selected:
                    continue
                pos = start + j
                item = data["rows"][pos]
                order = np.argsort(-scores[j], kind="stable")
                rank = int(np.flatnonzero(order == data["target"][pos])[0]) + 1
                assert rank == expected["ranks"][pos] and order[0] == expected["top1_columns"][pos]
                entry = rows.setdefault(i, dict(qid=f"f{i:04}", reference=item["candidate"], target=item["target"],
                    clauses=[c.strip().rstrip(" .,!?:;").strip() for c in item["captions"]]))
                entry[arm] = dict(rank=rank, candidates=[data["gallery_ids"][col] for col in order[:10]])
    ordered = [rows[i] for i in sample]
    write(OUT / "sample.json", ordered)
    inputs = []
    for r in ordered:
        # Each candidate score is independent. Share it across arms, and skip pools
        # where every possible permutation has zero official top-one credit.
        names = list(dict.fromkeys(n for arm in ARMS if r[arm]["rank"] <= 10 for n in r[arm]["candidates"]))
        if names:
            for j, clause in enumerate(r["clauses"]):
                inputs.append(dict(qid=f"{r['qid']}-{j}", reference=r["reference"], candidates=names,
                                   instruction=clause + ". Judge only this requirement. Other changes are allowed."))
    write(OUT / "inputs.json", inputs)
    print("Prepared", len(rows), "queries and", sum(len(r["candidates"]) for r in inputs), "pair scores", flush=True)


def score():
    from encode_external_change_pairs import score_direct_pairs

    path = OUT / "inputs.json"
    inputs = [dict(row, paths=[DATA / "images" / (n + ".jpg") for n in [row["reference"], *row["candidates"]]])
              for row in read(path)]
    score_direct_pairs(inputs, path, OUT / "records", OUT / "qwen.json")


def evaluate():
    rows = read(OUT / "sample.json")
    protocol = read(OUT / "protocol.json")
    assert [int(r["qid"][1:]) for r in rows] == protocol["query_ids"]
    assert len(rows) == len({r["qid"] for r in rows} - set(protocol["excluded_ids"])) == 200
    manifest = OUT / "inputs.json"
    inputs = read(manifest)
    scored = read(OUT / "qwen.json")
    assert scored["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert scored["new_or_reused_scores"] == sum(len(r["candidates"]) for r in inputs)
    per_clause = {}
    for item, output in zip(inputs, scored["rows"], strict=True):
        assert (item["qid"], item["reference"], item["candidates"]) == (
            output["query_id"], output["reference"], output["candidates"])
        margins = np.asarray(output["margins"])
        assert np.array_equal(margins, np.subtract(output["yes_logits"], output["no_logits"]))
        assert np.isfinite(margins).all()
        per_clause[item["qid"]] = dict(zip(item["candidates"], margins, strict=True))
    for r in rows:
        for arm in ARMS:
            pool = r[arm]
            names = pool["candidates"]
            assert len(set(names)) == len(names) == 10 and r["reference"] not in names
            pool["covered"] = r["target"] in names
            assert pool["covered"] == (pool["rank"] <= 10)
            pool["initial"] = names[0] == r["target"]
            pool["winner"] = None
            if pool["covered"]:
                a, b = (per_clause[f"{r['qid']}-{j}"] for j in range(2))
                pool["winner"] = max(names, key=lambda n: (a[n] + b[n]) / 2)
            pool["final"] = pool["winner"] == r["target"]
    groups = components([dict(reference_img_id=r["reference"], gt_img_ids=[r["target"]]) for r in rows], "fashion")
    results = {}
    for metric in ("covered", "initial", "final"):
        delta = np.array([int(r["adapted"][metric]) - int(r["original"][metric]) for r in rows])
        results[metric] = {arm: sum(r[arm][metric] for r in rows) for arm in ARMS}
        results[metric].update(gained=int((delta > 0).sum()), lost=int((delta < 0).sum()),
                               interval=paired_interval(delta, groups))
    lines = ["# 微调多找回的商品有多少排到了第一", "",
             "从 FashionIQ 连衣裙验证集的 2,017 题中剔除前两轮单独分析的 230 题，再从剩余 1,787 题中按固定种子抽 200 题。这是同一公开验证集上的新抽样。按官方指定商品编号计分。", "",
             "两个模型都用整句从 3,817 件商品里找前十，排除参考商品。微调版使用先前固定的第一份 A 版权重（训练种子 20261124）。Qwen 对两个候选池逐张核对两条原始描述，取两项分数的平均值，平分时沿用各自初检顺序。两边都按全部 200 题计分。目标未入围时首选必错，省略该候选池的复核。", "",
             "|指标（共 200 题）|原版|微调版|微调新增|微调丢失|",
             "|---|---:|---:|---:|---:|"]
    for label, metric in (("目标进入前十", "covered"), ("复核前目标第一", "initial"), ("复核后目标第一", "final")):
        m = results[metric]
        lines.append(f"|{label}|{m['original']}|{m['adapted']}|{m['gained']}|{m['lost']}|")
    lines += ["", "|正确商品进入谁的前十|题数|原版复核后第一|微调版复核后第一|", "|---|---:|---:|---:|"]
    strata = {}
    for label, left, right in (("仅微调版", False, True), ("仅原版", True, False),
                               ("两者都进入", True, True), ("两者都漏掉", False, False)):
        subset = [r for r in rows if (r["original"]["covered"], r["adapted"]["covered"]) == (left, right)]
        hits = {arm: sum(r[arm]["final"] for r in subset) for arm in ARMS}
        strata[label] = dict(n=len(subset), **hits)
        lines.append(f"|{label}|{len(subset)}|{hits['original']}|{hits['adapted']}|")
    interval = results["final"]["interval"]
    lo, hi = interval["paired_cluster_bootstrap_95_percentile_interval"]
    lines += ["", f"最终首选正确率相差 {interval['difference_percentage_points']:+.1f} 个百分点。按共享参考或目标商品的组配对重采样，描述性 95% 区间为 [{lo:+.1f}, {hi:+.1f}] 个百分点。", "",
              "[运行配置与抽样编号](protocol.json) · [逐题候选及复核结果](outcomes.json) · [分项得分](qwen.json)"]
    write(OUT / "outcomes.json", rows)
    write(OUT / "summary.json", dict(metrics=results, coverage_groups=strata))
    (OUT / "实验结果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "score", "evaluate"))
    {"prepare": prepare, "score": score, "evaluate": evaluate}[parser.parse_args().stage]()
