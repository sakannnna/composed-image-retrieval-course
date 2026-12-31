"""Build a local, source-backed report for the MA-CIR refinement experiments.

CPU only. Missing or incomplete experiments are shown as pending, never as zero.
Run again after each experiment finishes to refresh the HTML, README and summary.
"""
from __future__ import annotations

from datetime import datetime
import html
import json
from pathlib import Path
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "方案改进_20261118"
INITIAL = ROOT / "results" / "方案试跑_20261118" / "vlm100"
WARNINGS: list[str] = []
POLICY_LABELS = {
    "lincir": "LinCIR 原排序",
    "direct_pure": "旧提示 · 纯 VLM 重排",
    "gap0p25": "优势门槛 0.25",
    "gap0p50": "优势门槛 0.50",
    "gap1p00": "优势门槛 1.00",
    "agreement_guard": "双检索器一致保护",
    "agreement_gap0p50": "一致保护 + 门槛 0.50",
}
SCOPE_INFO = {
    "original100": ("最初 100 条", "方法探索与误伤审查；这些结果已经用于形成改进假设。", 100),
    "full292": ("完整 292 条开发查询", "包含最初 100 条和新增 192 条，不能与 100 条当作两个独立样本。", 292),
    "additional192": ("新增 192 条", "分别观察各路线的开发扩样表现；操作提示路线是在看到旧 292 条汇总后新增的探索。", 192),
}


def load(path: Path, required=False):
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        if required:
            raise
        WARNINGS.append(f"暂未读取完整文件 {path.relative_to(ROOT)}：{type(exc).__name__}")
        return None


def relative(path: Path):
    import os
    return Path(os.path.relpath(path, OUT)).as_posix()


def href(path: Path):
    return quote(relative(path), safe="/._-")


def esc(value):
    return html.escape(str(value), quote=True)


def normalized_reviews():
    a = load(OUT / "review_part_a.json", required=True)
    b = load(OUT / "review_part_b.json", required=True)
    clear = set(a["summary"]["clear_operation_or_referent_failures"])
    clear.update(b["summary"]["clear_operation_failure_ids"])
    extra = set(a["summary"]["positive_requirement_met_but_extra_changes"])
    extra.update(b["summary"]["extra_change_ids"])
    rows = []
    for part, source in [("a", a), ("b", b)]:
        for case in source["cases"]:
            qid = case["query_id"]
            row = {
                "query_id": qid,
                "review_group": "clear" if qid in clear else "extra",
                "review_group_label": "明确操作 / 指代失败" if qid in clear else "额外改变，含语义解释空间",
                "instruction": case["instruction"],
                "instruction_zh": case.get("instruction_zh"),
                "condition_type": case.get("condition_type", case.get("dataset_condition_type")),
                "composition_type": case.get("composition_type", case.get("dataset_composition_type")),
                "reference_image": case["reference_image"],
                "target_image": case["target_image"],
                "baseline_top1_image": case["baseline_top1_image"],
                "reranked_top1_image": case.get("reranked_top1_image", case.get("new_top1_image")),
                "baseline_target_rank": case["baseline_target_rank"],
                "reranked_target_rank": case.get("reranked_target_rank", case.get("new_target_rank")),
                "reference_observation": case.get("reference_evidence", case.get("reference_observation")),
                "baseline_observation": case.get("baseline_evidence", case.get("target_observation")),
                "reranked_observation": case.get("reranked_evidence", case.get("new_top1_observation")),
                "interpretation": case.get("judgment", case.get("semantic_plausibility")),
                "evidence": case.get("evidence", []),
                "certainty": case.get("certainty", case.get("confidence")),
                "improvement_direction": case.get("improvement_direction", [case.get("suggestion")]),
                "source": f"review_part_{part}.json",
            }
            if case.get("correction_note"):
                row["correction_note"] = case["correction_note"]
            rows.append(row)
    assert len(rows) == len({r["query_id"] for r in rows}) == 12
    assert clear.isdisjoint(extra) and clear | extra == {r["query_id"] for r in rows}
    return rows, {"clear_operation_failure_ids": sorted(clear), "extra_change_ids": sorted(extra)}


def make_entry(name, label, family, scope, metric, rescued, surrendered, source, kept=None, calls=None):
    gained = metric.get("gained_ids", metric.get("gained_top1_ids", []))
    lost = metric.get("lost_ids", metric.get("lost_top1_ids", []))
    return {
        "method": name, "label": label, "family": family, "scope": scope,
        "n": metric["n"], "R@1": metric["R@1"], "R@5": metric["R@5"],
        "R@10": metric["R@10"], "gained_ids": gained, "lost_ids": lost,
        "gains": len(gained), "losses": len(lost),
        "rescued_pure_damage_ids": rescued, "lost_pure_gain_ids": surrendered,
        "rescued_pure_damage": len(rescued) if rescued is not None else None,
        "lost_pure_gain": len(surrendered) if surrendered is not None else None,
        "kept_original_order": kept, "vlm_queries_required_estimate": calls,
        "source": relative(source),
    }


def conservative_results(initial_ids):
    grouped = {scope: [] for scope in SCOPE_INFO}
    status, pure_sets = [], {}
    for count in [100, 292]:
        directory = OUT / f"conservative{count}"
        metrics, run = load(directory / "metrics.json"), load(directory / "run.json")
        if metrics is None or run is None:
            status.append({"kind": "conservative", "n": count, "state": "pending", "message": "等待完整评分与保守策略回放结果"})
            continue
        assert run["n"] == count and len(set(run["query_ids"])) == count
        all_ids = set(run["query_ids"])
        scopes = {"original100": ("overall", all_ids)} if count == 100 else {
            "full292": ("overall", all_ids), "additional192": ("additional192", all_ids - initial_ids)}
        for scope, (field, ids) in scopes.items():
            assert len(ids) == SCOPE_INFO[scope][2]
            pure = metrics["direct_pure"][field]
            pure_sets[scope] = {"gained": set(pure["gained_ids"]), "lost": set(pure["lost_ids"])}
            for name, label in POLICY_LABELS.items():
                result = metrics[name]
                metric = result[field]
                assert metric["n"] == len(ids)
                versus = result["versus_pure"]
                rescued = sorted(set(versus["rescued_pure_damage_ids"]) & ids)
                surrendered = sorted(set(versus["lost_pure_gain_ids"]) & ids)
                if name == "lincir":
                    rescued = surrendered = None
                grouped[scope].append(make_entry(
                    name, label, "conservative", scope, metric, rescued, surrendered,
                    directory / "metrics.json", metric.get("kept_original_order"),
                    metric.get("vlm_queries_required_by_policy")))
        status.append({"kind": "conservative", "n": count, "state": "complete", "message": "缓存回放完成；本步骤没有新增模型推理", "run_source": relative(directory / "run.json")})
    return grouped, status, pure_sets


def pairwise_results(grouped, status, pure_sets, initial_ids, stop_record):
    for count in [100, 292]:
        directory = OUT / f"pairwise{count}"
        for prompt in ["generic", "edit-aware"]:
            path = directory / f"{prompt}_latest_summary.json"
            label = "通用成对比较" if prompt == "generic" else "操作核验成对比较"
            if count == 292 and stop_record:
                status.append({"kind": "pairwise", "n": count, "prompt": prompt, "label": label, "state": "stopped", "message": "100 条出现严重 A / B 位置偏好，已停止将当前格式扩大到 292 条；不是等待运行。", "source": "pairwise_stop.json"})
                continue
            result = load(path)
            if result is None:
                status.append({"kind": "pairwise", "n": count, "prompt": prompt, "label": label, "state": "pending", "message": "待运行 / 暂无完整记录"})
                continue
            eligible = len(result["probe"]["eligible_query_ids"])
            record = {
                "kind": "pairwise", "n": count, "prompt": prompt, "label": label,
                "state": "complete" if result.get("all_queries_complete") is True else "running",
                "completed_comparisons": result["comparison_queries_completed"],
                "eligible_comparisons": eligible,
                "new_calls_this_invocation": result.get("new_calls_this_invocation"),
                "cache_hits_this_invocation": result.get("cache_hits_this_invocation"),
                "invalid_records": result.get("invalid_records"),
                "new_model_inference_seconds": result.get("new_model_inference_seconds"),
                "message": f"{result['comparison_queries_completed']} / {eligible} 条需要比较的查询完成双顺序记录",
                "source": relative(path),
            }
            status.append(record)
            if stop_record and count == 100 and prompt in stop_record:
                diagnosis = stop_record[prompt]
                record["position_bias"] = diagnosis
                record["message"] += f"；{diagnosis['A_preferred']} / {diagnosis['calls']} 次偏好 A，{diagnosis['order_disagree_queries']} / {eligible} 条交换顺序后不一致"
            # A manifest's size is NOT a completed evaluation sample size.
            if result.get("all_queries_complete") is not True:
                continue
            assert len(set(result["probe"]["query_ids"])) == count
            run_dir = directory / prompt / result["config_hash"]
            for variant, suffix in [("mean_logit", "平均偏好"), ("both_orders", "双顺序均支持")]:
                rows = load(run_dir / f"{variant}_rankings.json")
                if rows is None:
                    record["state"] = "pending"
                    record["message"] = "推理记录完整，等待排名文件写入"
                    continue
                assert len(rows) == count and len({r["query_id"] for r in rows}) == count
                scopes = {"original100": rows} if count == 100 else {
                    "full292": rows, "additional192": [r for r in rows if r["query_id"] not in initial_ids]}
                for scope, subset in scopes.items():
                    n = len(subset)
                    assert n == SCOPE_INFO[scope][2]
                    metric = {
                        "n": n, **{f"R@{k}": 100 * sum(r["target_rank"] <= k for r in subset) / n for k in [1, 5, 10]},
                        "gained_ids": [r["query_id"] for r in subset if r["base_rank"] > 1 and r["target_rank"] == 1],
                        "lost_ids": [r["query_id"] for r in subset if r["base_rank"] == 1 and r["target_rank"] > 1],
                    }
                    byid = {r["query_id"]: r for r in subset}
                    pure = pure_sets.get(scope)
                    rescued = sorted(q for q in pure["lost"] if byid[q]["target_rank"] == 1) if pure else None
                    surrendered = sorted(q for q in pure["gained"] if byid[q]["target_rank"] > 1) if pure else None
                    grouped[scope].append(make_entry(
                        f"pairwise_{prompt}_{variant}", f"{label} · {suffix}", "pairwise", scope,
                        metric, rescued, surrendered, run_dir / f"{variant}_rankings.json",
                        sum(not r["guard_accepts_pure"] for r in subset)))


def direct_edit_results(grouped, status, pure_sets, initial_ids):
    variants = {
        "direct_semantic_only": ("direct_edit_pure", "操作提示 · 纯分数", False),
        "direct_prior0p20": ("direct_edit_prior0p20", "操作提示 · 20% 原排名先验", True),
        "direct_prior0p50": ("direct_edit_prior0p50", "操作提示 · 50% 原排名先验", True),
    }
    for count in [100, 292]:
        directory = OUT / f"vlm{count}_edit"
        raw = load(directory / "direct-edit_latest_summary.json")
        replay = directory / "score_ablation"
        run, metrics = load(replay / "run.json"), load(replay / "metrics.json")
        completed = len(raw.get("evaluation", {}).get("rows", [])) if raw else 0
        ready = run is not None and metrics is not None and raw is not None and completed == count
        state = {"kind": "direct_edit", "n": count, "label": "两图 Yes / No 操作提示", "state": "complete" if ready else "running" if raw else "pending", "completed_queries": completed, "message": f"{completed} / {count} 条查询完成候选评分" if raw else "待运行 / 暂无记录", "source": relative(directory / "direct-edit_latest_summary.json")}
        if raw:
            state["invalid_records"] = raw.get("invalid_records")
            state["new_calls_this_invocation"] = raw.get("new_calls_this_invocation")
            state["cache_hits_this_invocation"] = raw.get("cache_hits_this_invocation")
        status.append(state)
        if not ready:
            continue
        assert run["source_mode"] == "direct-edit" and len(set(run["query_ids"])) == count
        for variant, (name, label, secondary) in variants.items():
            rows = load(replay / f"{variant}_rankings.json", required=True)
            assert len(rows) == count and len({r["query_id"] for r in rows}) == count
            scopes = {"original100": rows} if count == 100 else {"full292": rows, "additional192": [r for r in rows if r["query_id"] not in initial_ids]}
            for scope, subset in scopes.items():
                n = len(subset)
                assert n == SCOPE_INFO[scope][2]
                metric = {"n": n, **{f"R@{k}": 100 * sum(r["target_rank"] <= k for r in subset) / n for k in [1, 5, 10]}, "gained_ids": [r["query_id"] for r in subset if r["base_rank"] > 1 and r["target_rank"] == 1], "lost_ids": [r["query_id"] for r in subset if r["base_rank"] == 1 and r["target_rank"] > 1]}
                if scope != "additional192":
                    assert abs(metric["R@1"] - metrics[variant]["overall"]["R@1"]) < 1e-9
                    assert abs(metric["R@5"] - metrics[variant]["overall"]["R@5"]) < 1e-9
                byid = {r["query_id"]: r for r in subset}
                pure = pure_sets.get(scope)
                rescued = sorted(q for q in pure["lost"] if byid[q]["target_rank"] == 1) if pure else None
                surrendered = sorted(q for q in pure["gained"] if byid[q]["target_rank"] > 1) if pure else None
                entry = make_entry(name, label, "direct_edit", scope, metric, rescued, surrendered, replay / f"{variant}_rankings.json")
                entry["secondary_ablation"] = secondary
                entry["development_timing"] = "Added after reviewing original292 aggregate results and pairwise100 position bias; development exploration, not blind validation."
                grouped[scope].append(entry)


def pct(value):
    return f"{value:.1f}%" if value is not None else "待完成"


def takeaways(grouped):
    text = []
    for scope in ["original100", "full292", "additional192"]:
        rows = {r["method"]: r for r in grouped[scope]}
        if not {"lincir", "direct_pure"} <= rows.keys():
            continue
        base, pure = rows["lincir"], rows["direct_pure"]
        text.append({"scope": scope, "text": f"{SCOPE_INFO[scope][0]}：纯 VLM 将 R@1 从 {pct(base['R@1'])} 改为 {pct(pure['R@1'])}，相对 LinCIR 新增 {pure['gains']} 次首位命中，也损失 {pure['losses']} 次原有命中。"})
        for name in ["gap0p25", "gap0p50", "agreement_guard"]:
            if name not in rows:
                continue
            row = rows[name]
            text.append({"scope": scope, "text": f"{row['label']}：R@1 {pct(row['R@1'])}；救回纯 VLM 的 {row['rescued_pure_damage']} 次误伤，同时放弃其 {row['lost_pure_gain']} 次原有增益。"})
        if "direct_edit_pure" in rows:
            row = rows["direct_edit_pure"]
            text.append({"scope": scope, "text": f"加入操作检查文字后，纯分数 R@1 为 {pct(row['R@1'])}，R@5 为 {pct(row['R@5'])}；救回旧纯 VLM {row['rescued_pure_damage']} 次误伤，也丢失其 {row['lost_pure_gain']} 次增益。需要分别看前五覆盖与首位选择，不能只用一个指标概括。"})
    return text


def current_findings(grouped):
    scope = "full292" if grouped["full292"] else "original100"
    rows = {r["method"]: r for r in grouped[scope]}
    pure = rows.get("direct_pure")
    guards = [r for r in rows.values() if r["method"] not in ("lincir", "direct_pure")]
    if not pure or not guards:
        return ["等待完整结果后再比较效果。"]
    best = max(guards, key=lambda r: r["R@1"])
    if best["R@1"] <= pure["R@1"] + 1e-9:
        findings = [f"在{SCOPE_INFO[scope][0]}上，当前已完成的改动方案尚未超过旧纯 VLM 的 R@1。减少误伤可能伴随放弃有效增益，不能只看救回了多少条。"]
    else:
        findings = [f"在{SCOPE_INFO[scope][0]}上，当前已完成方案中 {best['label']} 的 R@1 为 {pct(best['R@1'])}，比纯 VLM 高 {best['R@1'] - pure['R@1']:.1f} 个百分点；这仍是开发结果。"]
    if "direct_edit_pure" in rows:
        edit = rows["direct_edit_pure"]
        count = pure["n"]
        old_first, edit_first = [round(r["R@1"] * count / 100) for r in [pure, edit]]
        old_five, edit_five = [round(r["R@5"] * count / 100) for r in [pure, edit]]
        findings.insert(0, f"{SCOPE_INFO[scope][0]}呈现不同取舍：旧提示首位命中 {old_first}/{count}（{pure['R@1']:.2f}%），操作提示为 {edit_first}/{count}（{edit['R@1']:.2f}%）；操作提示的前五命中则为 {edit_five}/{count}（{edit['R@5']:.2f}%），旧提示为 {old_five}/{count}（{pure['R@5']:.2f}%）。操作提示扩大了前五覆盖，但首位选择没有改善。")
    if "gap0p50" in rows:
        guarded = rows["gap0p50"]
        first = round(guarded["R@1"] * guarded["n"] / 100)
        old_first = round(pure["R@1"] * pure["n"] / 100)
        findings.insert(1, f"0.50 门槛保留 {first} 次首位命中，旧纯 VLM 为 {old_first} 次；相对 LinCIR 的误伤由 {pure['losses']} 次降到 {guarded['losses']} 次。其 R@5 也由 {pure['R@5']:.2f}% 降到 {guarded['R@5']:.2f}%，属于降低误伤、牺牲部分召回的保守取舍。")
    a = {r["method"]: r for r in grouped["original100"]}
    b = {r["method"]: r for r in grouped["additional192"]}
    if all(k in a and k in b for k in ["direct_pure", "gap0p25"]):
        first = a["gap0p25"]["R@1"] - a["direct_pure"]["R@1"]
        extra = b["gap0p25"]["R@1"] - b["direct_pure"]["R@1"]
        if first > 0 and extra <= 0:
            findings.append(f"0.25 门槛在最初 100 条比纯 VLM 高 {first:.1f} 个百分点，在新增 192 条却低 {-extra:.1f} 个百分点；初始小幅提升没有在开发扩样中保持。")
    if "direct_edit_pure" in a and "direct_pure" in a:
        new, old = a["direct_edit_pure"], a["direct_pure"]
        findings.append(f"新增两图操作提示在最初 100 条的 R@1 为 {pct(new['R@1'])}（旧提示 {pct(old['R@1'])}），R@5 为 {pct(new['R@5'])}（旧提示 {pct(old['R@5'])}）；原 12 次误伤中救回 {new['rescued_pure_damage']} 次。更明确的规则文字没有自动修复多数已知失败。")
    return findings


CSS = """
:root{color-scheme:light;--ink:#172b3b;--muted:#657683;--line:#dce4e9;--green:#167760;--red:#a94437;--blue:#22658a;--paper:#f3f6f8}*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.7 'Microsoft YaHei','PingFang SC',system-ui,sans-serif}a{color:var(--blue);text-underline-offset:3px}a:focus-visible,button:focus-visible,summary:focus-visible{outline:3px solid #49a2bb;outline-offset:4px}header{background:#153246;color:white;padding:48px max(24px,calc((100vw - 1220px)/2)) 34px}header .eyebrow{font-size:12px;letter-spacing:2px;color:#a9d1d9}h1{font-size:clamp(26px,3.3vw,42px);line-height:1.35;margin:14px 0}header p{max-width:930px;color:#c5d7e2;margin:12px 0 20px}.tag{display:inline-block;padding:3px 10px;border-radius:5px;font-size:12px;border:1px solid #aec1ce}.tag.dark{border-color:#526d80;color:#cfe1e8;margin-right:8px}nav{display:flex;gap:24px;flex-wrap:wrap;margin-top:24px}nav a{color:#e3f0f3;font-size:14px}main{max-width:1270px;margin:auto;padding:30px 24px 56px}section{scroll-margin-top:20px;margin:0 0 28px}.panel{background:white;border:1px solid var(--line);border-radius:12px;padding:26px}h2{font-size:24px;line-height:1.4;margin:0 0 12px}h3{font-size:19px;margin:0 0 10px}p{margin:8px 0 14px}.muted,small{color:var(--muted)}.notice{border-left:4px solid #d5a85d;background:#fff7e9;padding:14px 18px;margin:18px 0;border-radius:0 7px 7px 0}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.statgrid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}.stat{background:white;border:1px solid var(--line);padding:20px;border-radius:10px}.stat strong{display:block;font-size:32px;line-height:1.3;margin:6px 0;color:var(--green)}.stat span{font-size:13px;color:var(--muted)}.subcard{background:#f6f8fa;border:1px solid var(--line);padding:20px;border-radius:9px}.subcard .number{font-size:31px;font-weight:bold;margin-right:10px}.caption{font-size:13px;color:var(--muted)}.summarylist{padding-left:22px;margin:10px 0}.summarylist li{margin:8px 0}.tablewrap{overflow:auto;border:1px solid var(--line);border-radius:8px;margin:16px 0}table{width:100%;border-collapse:collapse;font-size:14px;min-width:860px}th{text-align:left;background:#edf3f6;font-size:12px;color:#506572;white-space:nowrap}td,th{padding:12px 13px;border-bottom:1px solid var(--line)}tbody tr:last-child td{border-bottom:0}tbody tr:hover{background:#f6fafb}td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}td:first-child{min-width:190px}.pure{background:#eaf5f3}.delta{font-size:12px;color:var(--muted)}.good{color:var(--green)}.bad{color:var(--red)}.scopehead{display:flex;align-items:flex-start;justify-content:space-between;gap:14px}.scopehead .tag{white-space:nowrap}.pending{padding:18px;border:1px dashed #b5c4cd;border-radius:8px;background:#f8fafb;color:var(--muted);margin:14px 0}.statuslist{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.status{border:1px solid var(--line);padding:12px 16px;border-radius:8px;font-size:13px}.status b{display:block;font-size:14px}.status em{font-style:normal;color:var(--green)}details{border:1px solid var(--line);border-radius:8px;background:white;margin:12px 0}summary{cursor:pointer;padding:16px 18px;font-weight:600}details[open]>summary{border-bottom:1px solid var(--line);background:#f7f9fb}.casebody{padding:20px}.casegrid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:20px 0}.casegrid figure{margin:0;padding:8px;border:1px solid var(--line);border-radius:8px;background:#f7f9fb}.casegrid figure.target{border:2px solid var(--green);background:#f0f8f5}.casegrid img{display:block;width:100%;height:230px;object-fit:contain;background:#fff}.casegrid figcaption{font-size:13px;margin:7px 0 2px}.casegrid figcaption b{display:block}.casegrid .filename{font:11px/1.5 ui-monospace,monospace;color:var(--muted);overflow-wrap:anywhere}.casebody dl{display:grid;grid-template-columns:100px 1fr;gap:9px 16px;margin:16px 0;font-size:14px}.casebody dt{color:var(--muted)}.casebody dd{margin:0}.filterbar{display:flex;gap:8px;flex-wrap:wrap;margin:16px 0}button{font:inherit;font-size:14px;padding:8px 15px;border:1px solid #bdcbd3;background:white;color:var(--ink);border-radius:7px;cursor:pointer}button[aria-pressed=true]{background:#153246;color:white;border-color:#153246}.foot{font-size:13px;color:var(--muted);border-top:1px solid var(--line);padding-top:20px}.links{display:flex;gap:18px;flex-wrap:wrap}.strategy{counter-increment:strategy}.strategy h3::before{content:'0' counter(strategy);color:#4a8c9b;font-size:14px;letter-spacing:1px;margin-right:12px}code{font-family:ui-monospace,monospace;background:#edf2f5;padding:2px 5px;border-radius:3px;font-size:.9em}@media(max-width:850px){.statgrid{grid-template-columns:repeat(2,minmax(0,1fr))}.grid,.statuslist{grid-template-columns:1fr}.casegrid{grid-template-columns:1fr}.casegrid img{height:290px}.casebody dl{grid-template-columns:1fr;gap:3px}.casebody dd{margin-bottom:12px}.panel{padding:20px}main{padding:22px 16px}.scopehead{display:block}}@media print{header{background:white;color:var(--ink)}header p,header .eyebrow,header a{color:var(--muted)}nav,.filterbar{display:none}main{max-width:none;padding:0}.panel{break-inside:avoid}details{break-inside:avoid}.casegrid img{height:160px}body{font-size:12px}}
"""


def results_table(rows):
    baseline = next((r["R@1"] for r in rows if r["method"] == "lincir"), None)
    body = []
    for r in rows:
        delta = "" if baseline is None else f'<span class="delta">（{r["R@1"] - baseline:+.1f} pp）</span>'
        rescue = "—" if r["rescued_pure_damage"] is None else f'<span class="good">{r["rescued_pure_damage"]}</span> / <span class="bad">{r["lost_pure_gain"]}</span>'
        gain = "—" if r["method"] == "lincir" else f'<span class="good">+{r["gains"]}</span> / <span class="bad">−{r["losses"]}</span>'
        kept = "—" if r["kept_original_order"] is None else str(r["kept_original_order"])
        body.append(f'<tr class="{"pure" if r["method"] in ("direct_pure", "direct_edit_pure") else ""}"><td>{esc(r["label"])}</td><td class="num">{pct(r["R@1"])} {delta}</td><td class="num">{pct(r["R@5"])}</td><td class="num">{gain}</td><td class="num">{rescue}</td><td class="num">{kept}</td></tr>')
    return '<div class="tablewrap"><table><thead><tr><th>方法</th><th>R@1 · 相对 LinCIR</th><th>R@5</th><th>新增命中 / 误伤</th><th>救回旧纯 VLM 误伤 / 损失其增益</th><th>保留原排序</th></tr></thead><tbody>' + "".join(body) + '</tbody></table></div>'


def case_html(case):
    qid = case["query_id"]
    title = case.get("instruction_zh") or case["instruction"]
    figures = []
    for key, label, observation in [
        ("reference_image", "参考图", "reference_observation"),
        ("baseline_top1_image", "LinCIR 原首位 · 官方指定目标", "baseline_observation"),
        ("reranked_top1_image", "纯 VLM 新首位 · 未标为目标", "reranked_observation"),
    ]:
        name = case[key]
        path = ROOT / "data" / "MACIR_dataset" / "images" / name
        assert path.is_file(), path
        target = key != "reference_image" and name == case["target_image"]
        figures.append(f'<figure class="{"target" if target else ""}"><a href="{href(path)}" target="_blank" rel="noopener"><img data-src="{href(path)}" loading="lazy" decoding="async" alt="{esc(label)}：{esc(case[observation])}"></a><figcaption><b>{esc(label)}</b>{esc(case[observation])}</figcaption><div class="filename">{esc(name)}</div></figure>')
    evidence = "".join(f'<li>{esc(x)}</li>' for x in case["evidence"])
    improvements = "；".join(x for x in case["improvement_direction"] if x)
    followup = f'<p class="notice">后续两图操作提示：指定目标排第 {case["direct_edit_target_rank"]} 名，{"救回首位命中" if case["direct_edit_rescued_top1"] else "仍未救回首位命中"}。上方三联仍是旧纯 VLM 输出。</p>' if 'direct_edit_target_rank' in case else ''
    correction = f'<p class="notice">{esc(case["correction_note"])}</p>' if case.get("correction_note") else ""
    return f'''<details class="case" data-group="{case['review_group']}" id="case-{qid}"><summary>#{qid} · {esc(title)}<br><small>{esc(case['review_group_label'])}　指定目标排名 {case['baseline_target_rank']} → {case['reranked_target_rank']}</small></summary><div class="casebody"><p><b>原始要求：</b>{esc(case['instruction'])}</p><p class="caption">数据元信息：{esc(case['condition_type'])} / {esc(case['composition_type'])}。元信息仅用于说明，不用于按类别选规则。</p><div class="casegrid">{''.join(figures)}</div><p><b>判断：</b>{esc(case['interpretation'])}</p>{'<ul>'+evidence+'</ul>' if evidence else ''}<dl><dt>确定性</dt><dd>{esc(case['certainty'])}</dd><dt>可验证的改进</dt><dd>{esc(improvements)}</dd></dl>{followup}{correction}</div></details>'''


def build_html(summary):
    grouped = summary["results_by_scope"]
    display_scope = "full292" if grouped["full292"] else "original100"
    current = {r["method"]: r for r in grouped[display_scope]}
    pure = current.get("direct_pure", {})
    scope_title = SCOPE_INFO[display_scope][0]
    lead = next((x["text"] for x in summary["takeaways"] if x["scope"] == display_scope), "当前等待完整结果。")
    finding_html = ''.join(f'<li>{esc(x)}</li>' for x in summary['current_findings'])
    cards = [
        (scope_title + " · 旧提示纯 VLM R@1", pct(pure.get("R@1")), "比较基准为同一批候选与官方单目标标签"),
        (scope_title + " · 旧提示纯 VLM 得失", f"+{pure['gains']} / −{pure['losses']}" if pure else "待完成", "新增首位命中 / 原本正确却被改错"),
        ("12 次误伤 · 明确失败", str(len(summary["review_summary"]["clear_operation_failure_ids"])), "删除、替换、属性或指代没有正确执行"),
        ("12 次误伤 · 额外变化", str(len(summary["review_summary"]["extra_change_ids"])), "所需对象出现，但伴随未请求的主要变化"),
    ]
    stat_html = ''.join(f'<div class="stat"><small>{esc(a)}</small><strong>{esc(b)}</strong><span>{esc(c)}</span></div>' for a, b, c in cards)
    scopes = {}
    for scope, (title, meaning, expected) in SCOPE_INFO.items():
        rows = grouped[scope]
        points = [x['text'] for x in summary['takeaways'] if x['scope'] == scope]
        main_rows = [r for r in rows if not r.get("secondary_ablation")]
        secondary_rows = [r for r in rows if r.get("secondary_ablation")]
        table = results_table(main_rows) if rows else '<div class="pending">结果待完成。未完成的实验不填 0，也不把当前已处理的一部分查询当作完整结果。</div>'
        if secondary_rows:
            table += '<details><summary>补充消融：操作提示 + 原排名先验（2 个权重，保留完整数字）</summary><div class="casebody"><p class="caption">20% / 50% 为原排名先验的混合权重，余下部分使用新提示的单候选分数；不是新增训练。</p>' + results_table(secondary_rows) + '</div></details>'
        if scope == "full292" and (OUT / "refinement_comparison.png").is_file():
            table += '<figure style="margin:20px 0"><a href="refinement_comparison.png" target="_blank" rel="noopener"><img src="refinement_comparison.png" loading="lazy" alt="完整292条的R@1和纠正/误伤对照" style="display:block;width:100%;height:auto;border:1px solid #dce4e9;border-radius:8px"></a><figcaption class="caption">完整 292 条的命中与误伤取舍。<a href="refinement_comparison.png">打开PNG</a> · <a href="refinement_comparison.svg">打开SVG</a></figcaption></figure>'
        scopes[scope] = (f'<section class="panel" id="{scope}"><div class="scopehead"><div><h3>{title}</h3><p class="muted">{meaning}</p></div><span class="tag">n = {expected} · 开发数据</span></div>{table}<ul class="summarylist">'+''.join(f'<li>{esc(x)}</li>' for x in points)+f'</ul><p class="caption">R@1 / R@5：指定目标进入前 1 / 5 名的查询比例。新增命中和误伤相对 LinCIR；救回与损失相对旧提示纯 VLM。保留原排序是回退整条 LinCIR 排序的次数，不等同于首位未变化次数。操作提示还可能带来旧提示之外的新得失，因此“救回/损失”不是其完整净变化。</p></section>')
    states = []
    for s in summary['experiment_status']:
        label = '保守策略回放' if s['kind'] == 'conservative' else s['label']
        label = f'{s["n"]} 条 · {label}'
        state = {'complete':'已完成','pending':'待完成','running':'进行中','stopped':'已停止扩样'}[s['state']]
        detail = s['message']
        if s.get('invalid_records'):
            detail += f'；{s["invalid_records"]} 条无效记录按原排序回退'
        states.append(f'<div class="status"><b>{esc(label)}　<em>{state}</em></b>{esc(detail)}</div>')
    failure_html = ''
    stop = summary.get('pairwise_stop')
    if stop:
        failure_rows = []
        for prompt, label in [('generic', '通用提问'), ('edit-aware', '操作检查提问')]:
            d = stop[prompt]
            failure_rows.append(f'<tr><td>{label}</td><td>{d["A_preferred"]} / {d["calls"]}</td><td>{d["order_disagree_queries"]} / 63</td><td>{pct(d["mean_R1"])}</td><td>{pct(d["both_orders_R1"])}</td></tr>')
        failure_html = '<section class="panel"><h2>A / B 比较已失败：停止扩大当前格式</h2><p>在最初 100 条中，63 条需要比较新旧首位。两种提问均交换候选顺序各问两次，结果仍全部偏好候选 A。</p><div class="tablewrap"><table><thead><tr><th>提示</th><th>偏好 A 的次数</th><th>交换顺序后分歧</th><th>平均偏好 R@1</th><th>双顺序规则 R@1</th></tr></thead><tbody>'+''.join(failure_rows)+'</tbody></table></div><p>双顺序规则没有接受任何新首位，25% 只是完全回到 LinCIR，不能称为核验成功。当前三图 A/B 首 token 评分存在严重位置/标签偏好，因此不再扩到 292 条；这不等于所有成对比较方法均无效。</p><p class="caption">后续改为原两图 Yes/No 形式加入操作检查文字。该路线是在看到旧 292 条汇总及此失败后新增的开发探索，不能当作预先冻结的盲测。</p><a href="pairwise_stop.json">查看停止依据与开发过程披露</a></section>'
    case_rows = ''.join(case_html(c) for c in summary['review_cases'])
    warning = ''.join(f'<p class="notice">{esc(x)}</p>' for x in summary['read_warnings'])
    return f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>候选核验改进实验 · MA-CIR</title><style>{CSS}</style></head><body>
<header><div class="eyebrow">COMPOSED IMAGE RETRIEVAL / DEVELOPMENT REFINEMENT</div><h1>重排带来了提升，也改错了一些答案</h1><p>这一轮先逐条看清错误，再比较保守回退、成对比较和两图操作提示。成对比较暴露了严重位置偏好；操作规则写得更明确，也要看真实指标是否改善。</p><span class="tag dark">固定 LinCIR 前 10 候选</span><span class="tag dark">不训练新模型</span><span class="tag dark">开发实验 · 非正式测试成绩</span><nav><a href="#audit">12 条误伤审查</a><a href="#methods">改了什么</a><a href="#results">量化结果</a><a href="#cases">查看原图</a><a href="#boundary">范围与依据</a></nav></header>
<main><section class="panel" id="results"><h2>当前结果</h2><p><b>{esc(lead)}</b></p><ul class="summarylist">{finding_html}</ul><p>下表只展示完整运行的方案，尚未完成的比较留在状态区。</p><p class="caption">所有结果均属开发探索。保守和 A/B 方案在原 100 条后确定；操作提示路线是在看到旧 292 条汇总及 A/B 失败后加入。新增 192 条不视为盲测。</p></section><section class="statgrid">{stat_html}</section>{scopes["full292"]}{failure_html}
<section class="panel" id="methods"><h2>这轮具体比较什么</h2><div class="grid"><div class="subcard strategy"><h3>保守地决定是否重排</h3><p>设置 0.25、0.50、1.00 三个优势门槛：新首位的 Yes−No logit 比原首位至少高出门槛，才接受纯 VLM 排序。</p><p>另一条规则检查 LinCIR 与 SEARLE 的首位是否一致。一致时保留 LinCIR；再与 0.50 门槛组合观察代价。</p><small>使用已有分数回放，没有新推理。门槛是开发设置，不是校准置信度。</small></div><div class="subcard strategy"><h3>直接比较两个首位</h3><p>输入参考图、修改句、LinCIR 首位和纯 VLM 首位。先用通用提问，再用明确检查指代、删除、替换和属性改变的提问。</p><p>候选交换位置问两次；分别用平均偏好、两次都支持新候选两种规则。不支持或失败时回到整条 LinCIR 排序。</p><small>只在首位不同的查询上新增比较；没有提供目标标签、类别真值或按 query ID 定制规则。</small></div><div class="subcard strategy" style="grid-column:1/-1"><h3>回到两图评分，加入操作检查文字</h3><p>保留参考图 + 单个候选图的 Yes/No 评分，只把指代、删除、替换、属性改变与额外变化检查加入提示。主表报告纯分数；20% / 50% 原排名先验混合保留为折叠消融。</p><small>这是看过旧292条汇总和A/B失败后新增的开发探索，不预设一定优于旧提示。</small></div></div><p class="notice">少改几次通常能少误伤，也可能同时放弃有效提升。因此要同时看总命中、救回几次误伤，以及丢掉几次原有增益。救回数量更高，不自动意味着方法更好。</p></section>
<section><h2>把探索部分和新增部分分开看</h2><p class="muted">原始保守与成对比较方案先在 100 条探索。操作提示路线随后新增，分别展示100/292/新增192，全部仍是开发探索，不称为独立测试或泛化证明。</p></section>{scopes["original100"]}{scopes["additional192"]}
<section class="panel"><h2>完成情况</h2><div class="statuslist">{''.join(states)}</div><p class="caption">成对比较必须等全部需要比较的查询完成双顺序记录，才加入结果表。无效推理按原排序回退。此页是生成时的静态快照；运行报告脚本可更新。</p>{warning}</section>
<section class="panel" id="audit"><h2>先确认：分数下降，到底错在哪里</h2><p>由 Codex 查看当前原图、供组员复核。这是案例分析，不是独立真人标注或一致性验证。这里只审查<b>最初 100 条里纯 VLM 相对 LinCIR 的全部 12 次首位退化</b>。它们用于形成改进假设，不代表完整 292 条的错误分布。</p><div class="grid"><div class="subcard"><h3><span class="number">7</span>操作或指代明确失败</h3><p>出现了新对象，却没删掉应该替换的旧对象；把近处对象认成远处；将改变颜色做成删除。仅检查“画面里有没有关键词对象”不够。</p><p class="caption">例：#981 的海豹出现了，但应该被替换的近处鱼还在。</p></div><div class="subcard"><h3><span class="number">5</span>正向要求成立，但有额外改变</h3><p>所要求的人或物确实出现，同时多出其他人物或主要对象。按最小修改理解，额外变化不理想；按宽松检索语义，部分候选仍然合理。</p><p class="caption">例：#1555 确有站凳竖握滑板的人，另多出两个人，不能说指定姿态缺失。</p></div></div><div class="notice">逐图审查解释模型行为，不修改官方标签或分数。“未标为目标”也不自动等于“语义不相关”。第 #1572 条的数据操作类别与文字不一致，保留记录原样，改进规则依据原始文字而非类别真值。</div></section>
<section class="panel" id="cases"><h2>展开看 12 条原图与判断</h2><p class="muted">每条均显示参考图、原首位和新首位。绿色边框表示官方指定目标；点击图片打开完整原图。这里展示的是初始纯 VLM 的误伤，不是后续保护方案的输出。</p><div class="filterbar"><button type="button" data-filter="all" aria-pressed="true">全部 12 条</button><button type="button" data-filter="clear" aria-pressed="false">明确失败 7 条</button><button type="button" data-filter="extra" aria-pressed="false">额外变化 5 条</button><button type="button" id="open-visible">展开当前列表</button></div>{case_rows}</section>
<section class="panel" id="boundary"><h2>这些结果能说明什么</h2><p>它们能检验“小型视觉模型是否真正理解修改”、不同保护方案的收益与代价，并提供可复核的成功和失败证据。它们还不能证明正式测试表现、跨数据集效果或方法具有普遍提升。</p><ul class="summarylist"><li>同一条查询始终使用 LinCIR 原始前 10 候选，后续策略没有按标签补入正确答案；前 10 外的目标无法由本轮重排救回。</li><li>最初 100 条参与方法探索，新增 192 条仍属开发扩样。1621 条留出数据保持未评价。</li><li>数据集单目标指标与Codex 逐图观察分开；“最小修改”是需要验证的偏好，不能把所有背景或细节差异都判错。</li><li>一致性门控的模型调用节省来自缓存回放估算；实际比较已经计算完整直接分数，不能冒充本轮实测加速。</li><li>所有实验保留失败结果；不根据某几个 query ID 制定特例，也不把 logit 或 A/B 偏好当作校准概率。</li></ul><div class="links"><a href="summary.json">合并结果 JSON</a><a href="README.md">文字摘要</a><a href="experiment_choices.json">固定方案记录</a><a href="review_part_a.json">逐图审查 A</a><a href="review_part_b.json">逐图审查 B</a></div></section>
<footer class="foot">生成时间：{esc(summary['generated_at'])}。所有图像直接引用本地原始数据，没有复制或修饰。数值来源列于 summary.json。</footer></main>
<script>document.querySelectorAll(".case").forEach(c=>c.addEventListener("toggle",()=>{{if(c.open)c.querySelectorAll("img[data-src]").forEach(img=>{{img.src=img.dataset.src;delete img.dataset.src;}});}}));const buttons=document.querySelectorAll('[data-filter]');buttons.forEach(button=>button.addEventListener('click',()=>{{buttons.forEach(b=>b.setAttribute('aria-pressed',String(b===button)));document.querySelectorAll('.case').forEach(c=>{{c.hidden=button.dataset.filter!=='all'&&c.dataset.group!==button.dataset.filter;}});}}));document.querySelector('#open-visible').addEventListener('click',()=>{{const visible=[...document.querySelectorAll('.case')].filter(c=>!c.hidden);const open=visible.some(c=>!c.open);visible.forEach(c=>c.open=open);document.querySelector('#open-visible').textContent=open?'收起当前列表':'展开当前列表';}});</script></body></html>'''


def build_readme(summary):
    lines = ["# MA-CIR 候选核验改进实验", "", "打开 [index.html](index.html) 查看量化结果与可展开的原图三联。", "", "最初 100 条用于方法探索；完整 292 条包含这 100 条；新增 192 条是开发扩样，不是独立测试。操作提示路线在看到旧292条汇总和A/B失败后新增，不属于预先冻结的盲测。", "", "## 初始误伤的逐图审查", "", "由 Codex 查看当前原图，形成供组员复核的案例分析：12 条初始纯 VLM 误伤中，7 条明确操作或指代失败，5 条包含请求对象但伴随额外变化。后者部分具有合理的宽松语义解释，不能一律称为完全不符合文字。逐图审查不改标签和指标。", ""]
    lines += ["## 当前取舍", "", *["- " + x for x in summary['current_findings']], ""]
    if summary.get('pairwise_stop'):
        lines += ["## 成对比较已停止扩样", "", "两种提示各126次均偏好A，63条交换顺序后全部分歧；通用平均偏好R@1为27%，操作提示平均偏好为25%，双顺序规则均25%且零次接受新首位。双顺序全部回退不等于核验有效。当前格式不再扩至292条。详见 [pairwise_stop.json](pairwise_stop.json)。", ""]
    for scope, (title, meaning, _) in SCOPE_INFO.items():
        lines.extend([f"## {title}", "", meaning, ""])
        rows = summary['results_by_scope'][scope]
        if not rows:
            lines.extend(["结果待完成；不将缺失或部分运行结果填为 0。", ""])
            continue
        lines += ["| 方法 | R@1 | R@5 | 新增命中 / 误伤 | 救回旧纯 VLM 误伤 / 损失其增益 |", "|---|---:|---:|---:|---:|"]
        for r in rows:
            gain = "—" if r['method'] == 'lincir' else f"+{r['gains']} / −{r['losses']}"
            rescue = "—" if r['rescued_pure_damage'] is None else f"{r['rescued_pure_damage']} / {r['lost_pure_gain']}"
            lines.append(f"| {r['label']} | {pct(r['R@1'])} | {pct(r['R@5'])} | {gain} | {rescue} |")
        lines += ["", *["- " + p['text'] for p in summary['takeaways'] if p['scope'] == scope], ""]
    lines += ["## 比较与解释", "", "优势门槛使用原始 Yes−No logit 差，不是置信度；一致性保护指 LinCIR 与 SEARLE 的首位相同则保留 LinCIR。成对比较交换两个候选的位置问两次，分别报告平均偏好和双顺序一致策略。规则不使用目标标签、类别真值或 query ID 特例。", "", "误伤减少可能以丢失原有提升为代价。应同时看总命中、救回与损失，而不是只挑一个更好看的数字。前 10 外目标无法靠本轮重排找回。", "", "## 文件与更新", "", "- [summary.json](summary.json)：合并指标、案例依据、状态和来源。", "- [experiment_choices.json](experiment_choices.json)：初始保守和A/B方案记录；后续操作提示调整见 [pairwise_stop.json](pairwise_stop.json)。", "- [review_part_a.json](review_part_a.json)、[review_part_b.json](review_part_b.json)：原始逐图审查记录。", "", "在项目根目录运行 `python experiments/cir_pilot/scripts/build_refinement_report.py` 可刷新本页。脚本只读已有结果，使用 CPU，不启动模型。", "", f"生成时间：{summary['generated_at']}。1621 条留出保持未评价；本轮不宣称测试成绩。", ""]
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = load(INITIAL / "probe_manifest.json", required=True)
    initial_ids = set(manifest["query_ids"])
    assert len(initial_ids) == 100
    cases, review_summary = normalized_reviews()
    grouped, status, pure_sets = conservative_results(initial_ids)
    stop_record = load(OUT / "pairwise_stop.json")
    pairwise_results(grouped, status, pure_sets, initial_ids, stop_record)
    direct_edit_results(grouped, status, pure_sets, initial_ids)
    edit100 = load(OUT / "vlm100_edit/score_ablation/direct_semantic_only_rankings.json")
    if edit100 is not None and len(edit100) == 100:
        byid = {r['query_id']: r for r in edit100}
        for case in cases:
            row = byid[case['query_id']]
            case['direct_edit_target_rank'] = row['target_rank']
            case['direct_edit_rescued_top1'] = row['target_rank'] == 1
    for scope, rows in grouped.items():
        baseline = next((r for r in rows if r['method'] == 'lincir'), None)
        if baseline:
            for row in rows:
                reconstructed = baseline['R@1'] + 100 * (row['gains'] - row['losses']) / row['n']
                assert abs(reconstructed - row['R@1']) < 1e-8, (scope, row['method'])
    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": "Development only; original100 informed initial methods. direct-edit was added after inspecting original292 aggregate and pairwise failures. additional192 is development expansion, not blind/independent validation.",
        "pairwise_stop": stop_record,
        "scope_definitions": {key: {"title": value[0], "description": value[1], "expected_n": value[2]} for key, value in SCOPE_INFO.items()},
        "review_method": "Codex查看当前原图后形成案例分析，供组员复核；不是独立真人标注或一致性验证，不构建新标注集、不改官方标签。",
        "review_summary": review_summary, "review_cases": cases,
        "results_by_scope": grouped, "experiment_status": status,
        "takeaways": takeaways(grouped), "current_findings": current_findings(grouped), "experiment_choices": load(OUT / "experiment_choices.json"),
        "metric_definitions": {"R@1": "官方指定目标排第1名的查询比例，百分数", "R@5": "官方指定目标在前5名的查询比例，百分数", "gains_losses": "相对同范围LinCIR，新增首位命中/丢失原有首位命中", "rescued_surrendered": "救回纯VLM误伤/放弃纯VLM相对LinCIR的首位增益", "missing": "缺失或未完成结果保留为空/待完成，不填零"},
        "read_warnings": WARNINGS,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "index.html").write_text(build_html(summary), encoding="utf-8")
    (OUT / "README.md").write_text(build_readme(summary), encoding="utf-8")
    print(json.dumps({"report": str(OUT / "index.html"), "reviewed_cases": len(cases), "completed_rows_by_scope": {k: len(v) for k, v in grouped.items()}, "read_warnings": WARNINGS}, ensure_ascii=True))


if __name__ == "__main__":
    main()
