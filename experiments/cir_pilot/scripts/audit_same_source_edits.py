"""Isolate comparisons between edits of one source photograph, using frozen retrieval scores."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
from statistics import median

import numpy as np

from diagnose_change_mask_amount import family
from score_change_operation import WEIGHT, edge_change, operation
from score_directional_change import DEV, KEY, OLD, OUT as PREVIOUS, RESULTS, read, save
from summarize_validation_statistics import paired_interval


DEST = RESULTS / "答辩补充_20261123"
METHODS = ("original","position","operation","combined")
LABELS = ("原双图核验","加变化方位","加轮廓增减","两项合用")


def summary(group):
    hits = {method:sum(r["restricted_ranks"][method]==1 for r in group) for method in METHODS}
    strict = {method:sum(r["strict_first"][method] for r in group) for method in METHODS}
    changes = [int(r["restricted_ranks"]["combined"]==1)-int(r["restricted_ranks"]["original"]==1) for r in group]
    delta = paired_interval(changes, [r["family"] for r in group])
    sizes = [r["pool_size"] for r in group]
    return {"n":len(group),"families":len({r["family"] for r in group}),
            "pool_size_median":median(sizes),"pool_size_distribution":dict(sorted(Counter(sizes).items())),
            "first_hits":hits,"strict_first_hits":strict,"gains":changes.count(1),"losses":changes.count(-1),
            "difference":delta}


def run(split, baseline, cache):
    queries=read(baseline)
    directions={r["qid"]:r for r in read(PREVIOUS/f"directional_{split}.json")["rows"]}
    old={r["qid"]:r for r in read(PREVIOUS/f"edge_{split}.json")["rows"]}
    no_direction={r["qid"]:r["rank_original_plus_operation"] for r in read(PREVIOUS/f"edge_without_direction_{split}.json")}
    files = {p.name.rsplit("_",1)[0]:p for p in cache.glob("*.json")}
    assert len(files)==len(queries)*10
    # All scores are computed on the pre-existing ten before restricting the evaluation pool.
    keys=sorted({(q["reference_image"],c["image"]) for q in queries if operation(q["relative_caption"]) for c in q["top100"][:10]})
    print(split, "computing fixed edge scores", len(keys), flush=True)
    def get_edge(key):
        return float(edge_change(*key))
    with ThreadPoolExecutor(max_workers=6) as workers:
        edges=dict(zip(keys,workers.map(get_edge,keys)))
    rows, competition=[], Counter()
    saved_names, saved_values = [], []
    for q in queries:
        qid, ref, target=q["query_id"],q["reference_image"],q["target_image"]
        d, existing=directions[qid],old[qid]
        names=[item["image"] for item in q["top100"][:10]]
        action=operation(q["relative_caption"])
        assert action==existing["operation"] and family(target)==family(ref)
        prior={v["image"]:v for v in d["top10_scores_when_active"]}
        scores={m:{} for m in METHODS}
        for i, image in enumerate(names):
            if prior:
                original, pos=prior[image]["original"],prior[image]["position"]
            else:
                raw=read(files[f"{qid}_{i:03d}"])
                assert (raw["query_id"],raw["reference"],raw["candidate"],raw["config_hash"],raw["status"])==(qid,ref,image,KEY,"ok")
                original=raw["parsed"]["yes_logit"]-raw["parsed"]["no_logit"]
                pos=original
            edge=WEIGHT*edges[ref,image]*(1 if action=="add" else -1) if action else 0.0
            for method,value in zip(METHODS,(original,pos,original+edge,pos+edge)):
                scores[method][image]=value
        full_ranks, first={}, {}
        for m,v in scores.items():
            order=sorted(names,key=v.get,reverse=True)
            first[m]=order[0]
            full_ranks[m]=order.index(target)+1 if target in order else q["target_rank"]
        saved_names.append(names)
        saved_values.append([[scores[m][name] for m in METHODS] for name in names])
        expected=existing["ranks"]
        assert (full_ranks["original"],full_ranks["position"],full_ranks["combined"])==(expected["original"],expected["position"],expected["edge"])
        expected_op=no_direction[qid] if qid in no_direction else expected["edge"] if action else expected["original"]
        assert full_ranks["operation"]==expected_op
        if first["original"]!=target and first["combined"]==target:
            kind="same" if family(first["original"])==family(ref) else "different"
            competition["gain_"+kind]+=1
        if first["original"]==target and first["combined"]!=target:
            kind="same" if family(first["combined"])==family(ref) else "different"
            competition["loss_"+kind]+=1
        common=[im for im in names if family(im)==family(ref)]
        ranks, strict={}, {}
        if target in common and len(common)>1:
            for m,values in scores.items():
                order=sorted(common,key=values.get,reverse=True)
                ranks[m]=order.index(target)+1
                strict[m]=all(values[target]>values[im] for im in common if im!=target)
        rows.append({"qid":qid,"family":d["family"],"pool_size":len(common),"target_recalled":target in names,
                     "restricted_ranks":ranks,"strict_first":strict,"original_winner":first["original"],
                     "combined_winner":first["combined"],"target":target,"full_ranks":full_ranks})
    eligible=[r for r in rows if r["restricted_ranks"]]
    facts=summary(eligible)
    count=len(rows)
    counts={"all_queries":count,"target_not_recalled":sum(not r["target_recalled"] for r in rows),
            "target_alone":sum(r["target_recalled"] and r["pool_size"]==1 for r in rows)}
    assert len(eligible)+counts["target_not_recalled"]+counts["target_alone"]==count
    np.savez_compressed(DEST/f"原前十各方法分数_{split}.npz",
                        query_ids=np.asarray([q["query_id"] for q in queries]), candidates=np.asarray(saved_names),
                        methods=np.asarray(METHODS), scores=np.asarray(saved_values,dtype=np.float64))
    return {"source_sha256":hashlib.sha256(baseline.read_bytes()).hexdigest(), "scope":counts, "restricted":facts,
            "full_top1_changes_by_competing_winner":{k:competition[k] for k in ("gain_same","loss_same","gain_different","loss_different")},
            "rows":rows}


def write_report(data):
    h=data["holdout"]["restricted"]
    dev=data["dev"]["restricted"]
    losses=data["holdout"]["full_top1_changes_by_competing_winner"]
    same=losses["gain_same"]-losses["loss_same"]
    other=losses["gain_different"]-losses["loss_different"]
    lo,hi=h["difference"]["paired_cluster_bootstrap_95_percentile_interval"]
    def cell(hits,n):
        return f"{hits}/{n}（{100*hits/n:.2f}%）"
    lines=["# 如果所有候选都来自同一张底图，方法还有效吗？","",
           "MA-CIR 同一张照片有多个编辑版本。为了检查模型会不会只靠相同背景选图，保留每条指令初检前十中与参考图来自同一张底图的版本，再检验能否选中指令指定的那次编辑。候选评分沿用原规则，使用文件名辨认底图的步骤仅用于划定诊断范围。","",
           "| 方法 | 开发集同源候选首位命中 | 留出集同源候选首位命中 |",
           "|---|---:|---:|"]
    for key,label in zip(METHODS,LABELS):
        lines.append(f"| {label} | {cell(dev['first_hits'][key],dev['n'])} | {cell(h['first_hits'][key],h['n'])} |")
    lines+=["",f"留出集纳入 **{h['n']:,} 条、{h['families']} 个来源家族**，每道题的候选数中位数为 {h['pool_size_median']:g}。两项合用相对原双图核验纠正 {h['gains']} 条，损失 {h['losses']} 条。差值为 {h['difference']['difference_percentage_points']:+.2f} 个百分点，按来源家族配对重采样一万次的 95% 描述区间为 [{lo:+.2f}, {hi:+.2f}]。同分时沿用原 LinCIR 次序。若要求目标严格高于每个同源干扰项，同分算失败，原核验与两项合用分别命中 {h['strict_first_hits']['original']} 和 {h['strict_first_hits']['combined']} 条。","",
            "## 完整留出集多排对的 172 条来自哪里？","",
            "完整前十的原排序和新排序仍可逐题对照。纠正时检查被目标挤下去的旧首位，退化时检查超过目标的新首位。这样可以把 172 条的净变化精确分到两种情况。","",
            "| 与标注目标竞争的首位候选 | 改对 | 改错 | 净增 |","|---|---:|---:|---:|",
            f"| 来自同一张底图的其他版本 | {losses['gain_same']} | {losses['loss_same']} | {same:+d} |",
            f"| 来自其他底图 | {losses['gain_different']} | {losses['loss_different']} | {other:+d} |",
            "",f"带来源的分解使用完整 1,621 条。前一张四方案表则只纳入官方目标已经在初检前十、且有至少一张其他同源候选的查询，两项分母不同。留出集中有 {data['holdout']['scope']['target_not_recalled']} 条的目标未进前十，另有 {data['holdout']['scope']['target_alone']} 条在前十里缺少同源干扰项。","",
            "本次是对已观察留出集的事后诊断。同背景条件排除了只挑相同场景这条简单捷径，合成编辑的其他规律仍可能影响结果。研究沿用 MA-CIR 指定的单一目标，其他编辑图有时也可能部分符合要求。","",
            "[逐条名次与核验结果](同源候选核验.json)"]
    (DEST/"同源候选核验.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    DEST.mkdir(exist_ok=True)
    config={"protocol":"Post-hoc, no model calls. Frozen top ten, ranks, weights and stable tie ordering. Restrict evaluation to target recalled with at least one different candidate sharing the source-root filename. For full gains/losses label the incorrect competing winner's source. Strict top1 excludes all target ties."}
    for split,ranking,folder in (("dev",RESULTS/"development/lincir_rankings.json",DEV/"vlm292/direct"/KEY/"records"),
                                 ("holdout",OLD/"baselines/macir_heldout/lincir_rankings.json",OLD/"macir-heldout/direct"/KEY/"records")):
        config[split]=run(split,ranking,folder)
        print(split,config[split]["restricted"]["first_hits"],config[split]["full_top1_changes_by_competing_winner"],flush=True)
    save(DEST/"同源候选核验.json",config)
    write_report(config)
