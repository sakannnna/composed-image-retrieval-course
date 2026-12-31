"""Compare fixed two-candidate scores on the original 50 independently reviewed pairs."""
import hashlib
import math
from collections import Counter

from score_change_operation import WEIGHT, edge_change, operation
from score_directional_change import OUT, RESULTS, read, save
from summarize_validation_statistics import paired_interval


REVIEW = RESULTS / "去参考图50对_20261118"
DEST = OUT / "review50"
LABELS = {"lincir": "LinCIR 初检", "no_reference": "去掉参考图", "full": "原双图核验",
          "aligned": "叠色标在实际变化处", "shifted": "同量叠色错位", "position": "原分数加指令方位",
          "reverse": "原分数加相反方位", "both": "原分数加方位与轮廓增减"}


def stats(matrix):
    matrix = [[float(score) for score in line] for line in matrix]
    differences = [matrix[0][0]-matrix[0][1], matrix[1][1]-matrix[1][0]]
    return {"matrix": matrix, "both_strict": all(d > 0 for d in differences),
            "instruction_hits": sum(d > 0 for d in differences), "ties": differences.count(0)}


def overlay(mode):
    summary = read(DEST / mode / "summary.json")
    assert summary["complete"] and summary["records"] == 200 and summary["invalid"] == 0
    records = {}
    for file in (DEST / mode / "records").glob("*.json"):
        r = read(file)
        key = r["query_id"], r["candidate"]
        assert key not in records and r["status"] == "ok" and r["mode"] == mode and r["config_hash"] == summary["config_hash"]
        assert 1 <= r["original_rank"] <= 10
        raw = r["parsed"]
        value = raw["yes_logit"] - raw["no_logit"]
        assert math.isfinite(value)
        records[key] = r["pair_id"], r["reference"], value
    assert len(records) == 200
    return records


def summarize(rows):
    counts = {m: {k: sum(r["methods"][m][k] for r in rows) for k in ("both_strict", "instruction_hits", "ties")}
              for m in LABELS}
    contrasts = {}
    for method, control in (("aligned","full"), ("aligned","shifted"), ("position","full"), ("reverse","full"), ("both","full"), ("both","position")):
        delta = [int(r["methods"][method]["both_strict"]) - int(r["methods"][control]["both_strict"]) for r in rows]
        contrasts[f"{method}_minus_{control}"] = {"gains":delta.count(1), "losses":delta.count(-1),
                "interval":paired_interval(delta, [r["family"] for r in rows])}
    return {"pairs":len(rows), "families":len({r["family"] for r in rows}),
            "active_queries_per_pair":dict(Counter(r["active_queries"] for r in rows)), "methods":counts, "contrasts":contrasts}


def main():
    plan = read(DEST / "inference_plan.json")
    manifest_file = REVIEW / "manifest.json"
    assert plan["manifest_sha256"] == hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    frozen = {r["pair_id"]:r for r in read(manifest_file)["pairs"]}
    ratings = {r["pair_id"]:r["category"] for r in read(REVIEW / "human_review_results.json")["pairs"]}
    geo = {r["qid"]:r for r in read(OUT / "directional_holdout.json")["rows"]}
    previous = read(REVIEW / "paired_model_results.json")["pairs"]
    assert set(frozen) == set(ratings) == {r["pair_id"] for r in previous} and len(frozen) == 50
    scored = {mode:overlay(mode) for mode in ("aligned", "shifted")}
    rows, used = [], set()
    for pair in previous:
        pid, targets = pair["pair_id"], pair["targets"]
        for field in ("reference_image", "query_ids", "targets", "instructions"):
            assert pair[field] == frozen[pid][field]
        matrices = {m:pair["methods"][m]["scores_by_instruction_and_target"] for m in ("lincir","no_reference","full")}
        matrices.update({m:[] for m in ("aligned","shifted","position","reverse","both")})
        active = 0
        for i, qid in enumerate(pair["query_ids"]):
            query = geo[qid]
            active += int(bool(query["direction"]))
            for mode in scored:
                line = []
                for target in targets:
                    p, reference, value = scored[mode][qid,target]
                    assert p == pid and reference == pair["reference_image"]
                    line.append(value)
                    used.add((qid,target))
                matrices[mode].append(line)
            pool = {c["image"]:c for c in query["top10_scores_when_active"]}
            for mode in ("position","reverse"):
                prev = matrices["full"][i]
                if pool:
                    assert [pool[t]["original"] for t in targets] == prev
                matrices[mode].append([pool[t][mode] for t in targets] if pool else prev)
            op = operation(pair["instructions"][i])
            values = matrices["position"][i]
            if op:
                sign = 1 if op=="add" else -1
                values = [s + WEIGHT*sign*edge_change(pair["reference_image"],t) for s,t in zip(values, targets)]
            matrices["both"].append(values)
        detail = {m:stats(mat) for m,mat in matrices.items()}
        for m in ("lincir","no_reference","full"):
            assert detail[m]["both_strict"] == pair["methods"][m]["both_strict"]
        rows.append({"pair_id":pid,"category":ratings[pid], "family":pair["source_family"],"active_queries":active,
                     "query_ids":pair["query_ids"], "targets":targets, "methods":detail})
    assert len(used) == 200 and all(used == set(records) for records in scored.values())
    clear = [r for r in rows if r["category"] == "clear_agrees_with_official"]
    assert len(clear) == 33
    groups = {"all": summarize(rows), "clear":summarize(clear), "any_direction":summarize([r for r in rows if r["active_queries"]])}
    assert groups["all"]["methods"]["full"]["both_strict"] == 22 and groups["clear"]["methods"]["full"]["both_strict"] == 17
    save(DEST / "复核样本比较.json", {"groups":groups, "rows":rows})
    lines = ["# 同一张参考图，换一句指令后能否两次都选对？","",
             "每对含两条指令与两张指定候选。两张图都在两条指令各自的初检前十。每条指令必须给自己的目标更高分，两次同时选对才算一对通过，同分保留在分母里。两名组员先前都明确认可原标注的 33 对是 50 对的子集。","",
             "| 方法 | 全部 50 对 | 人工明确的 33 对 |","|---|---:|---:|"]
    for method, label in LABELS.items():
        values = [groups[g]["methods"][method]["both_strict"] for g in ("all","clear")]
        lines.append(f"| {label} | {values[0]} / 50 | {values[1]} / 33 |")
    lines += ["", "## 相对原双图核验的逐对变化","",
              "| 样本 | 方法 | 新通过 | 原通过但失去 | 通过率差（百分点）与家族重采样 95% 区间 |","|---|---|---:|---:|---:|"]
    for group, title in (("all","全部"), ("clear","人工明确")):
        for m in ("aligned","position","both"):
            result = groups[group]["contrasts"][f"{m}_minus_full"]
            interval = result["interval"]
            lo,hi = interval["paired_cluster_bootstrap_95_percentile_interval"]
            diff = interval["difference_percentage_points"]
            lines.append(f"| {title} | {LABELS[m]} | {result['gains']} | {result['losses']} | {diff:+.1f} [{lo:+.1f}, {hi:+.1f}] |")
    lines += ["", "这批数据来自已观察过的留出集，比较限制在两张共同候选。对检索第一名的影响见完整留出集。原始组员判断保持不变。",
              "", "[逐对分数、平局与按来源家族重采样结果](复核样本比较.json)"]
    (DEST / "人工复核样本.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    print({g:{m:s["both_strict"] for m,s in v["methods"].items()} for g,v in groups.items()})


if __name__ == "__main__":
    main()
