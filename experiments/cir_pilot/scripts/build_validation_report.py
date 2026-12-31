"""Report the four frozen configurations without tuning or model calls.

Only completed ranking files contribute method scores. Source labels are used
for evaluation and factual examples, never to produce a new ranking.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import hashlib
import html
import io
import json
from pathlib import Path
from urllib.parse import quote
import zipfile

from PIL import Image, ImageOps

from build_refinement_report import CSS
from summarize_validation_statistics import per_query


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/固定验证_20261118"
METHODS = {
    "lincir": "LinCIR 原排序",
    "direct_pure": "旧提示 · 直接核验",
    "gap0p50": "旧提示 · 0.5 优势回退",
    "edit_pure": "操作提示 · 直接核验",
}
DATASETS = {
    "macir-heldout": {"title": "MA-CIR 固定留出", "key": "query_id", "main": "R@1", "metrics": ["R@1", "R@5", "R@10"], "baseline": ROOT / "results/固定验证_20261118/baselines/macir_heldout/lincir_rankings.json", "scope": "1,621 条预先按来源图片家族隔离的留出查询；本轮不再调阈值或提示。"},
    "circo-val": {"title": "CIRCO 公开验证迁移", "key": "id", "main": "mAP@10", "metrics": ["mAP@10", "mAP@5", "mAP@25", "mAP@50", "positive_top1"], "baseline": ROOT / "results/circo/lincir_rankings.json", "scope": "220 条公开验证查询。此前已经观察过基线和案例，本轮是固定配置迁移检查，不是新的盲测。"},
}
WARNINGS = []


def read(path, required=False):
    path = Path(path)
    if not path.is_file():
        if required:
            raise FileNotFoundError(path)
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        if required:
            raise
        WARNINGS.append(f"文件暂未读取完整：{path.name} ({type(exc).__name__})")
        return None


def rel(path):
    import os
    return Path(os.path.relpath(path, OUT)).as_posix()


def link(path):
    return quote(rel(path), safe="/._-")


def esc(value):
    return html.escape(str(value), quote=True)


def number(value):
    return "待完成" if value is None else f"{value:.2f}%"


def image_id(dataset, row, role):
    if role == "reference":
        return row["reference_image"] if dataset == "macir-heldout" else row["reference_img_id"]
    return row["top100"][0]["image"] if dataset == "macir-heldout" else row["top100"][0]


def annotated(dataset, row, image):
    return image == row["target_image"] if dataset == "macir-heldout" else image in row["gt_img_ids"]


def summarize_rows(dataset, rows, baseline):
    key, main = DATASETS[dataset]["key"], DATASETS[dataset]["main"]
    old = {r[key]: r for r in baseline}
    assert len(rows) == len(old) and {r[key] for r in rows} == set(old)
    values = [per_query(r, dataset) for r in rows]
    means = {m: 100 * sum(v[m] for v in values) / len(rows) for m in values[0]}
    deltas = [(r[key], v[main] - per_query(old[r[key]], dataset)[main]) for r, v in zip(rows, values)]
    gains = [q for q, d in deltas if d > 1e-12]
    losses = [q for q, d in deltas if d < -1e-12]
    return {"n": len(rows), **means, "improved_query_ids": gains, "worsened_query_ids": losses,
            "unchanged_queries": len(rows) - len(gains) - len(losses),
            "change_definition": "首位命中变化" if dataset == "macir-heldout" else "逐查询 AP@10 增减（不是答对/答错数量）",
            "kept_original_order": sum(bool(r.get("kept_original_order")) for r in rows) if "kept_original_order" in rows[0] else None,
            "invalid_query_fallbacks": sum(bool(r.get("invalid_query_fallback")) for r in rows)}


def candidate_ceiling(dataset, rows):
    n = len(rows)
    if dataset == "macir-heldout":
        covered = sum(r["target_rank"] <= 10 for r in rows)
        return {"covered_queries": covered, "uncovered_queries": n - covered, "query_coverage_percent": 100 * covered / n, "ideal_main_metric_percent": 100 * covered / n}
    counts = [sum(image in set(r["gt_img_ids"]) for image in r["top100"][:10]) for r in rows]
    covered = sum(c > 0 for c in counts)
    ideal = 100 * sum(c / min(len(r["gt_img_ids"]), 10) for c, r in zip(counts, rows)) / n
    return {"covered_queries": covered, "uncovered_queries": n - covered, "query_coverage_percent": 100 * covered / n, "ideal_main_metric_percent": ideal}


def grouped_metrics(dataset, method_rows):
    fields = ["condition_type", "composition_type"] if dataset == "macir-heldout" else ["semantic_aspects"]
    key, main = DATASETS[dataset]["key"], DATASETS[dataset]["main"]
    baseline = method_rows.get("lincir")
    if baseline is None:
        return {}
    result = {}
    for field in fields:
        labels = sorted({value for row in baseline for value in (row[field] if field == "semantic_aspects" else [row[field]])})
        groups = []
        for value in labels:
            ids = {r[key] for r in baseline if value in r[field]} if field == "semantic_aspects" else {r[key] for r in baseline if r[field] == value}
            scores = {}
            for name, rows in method_rows.items():
                selected = [r for r in rows if r[key] in ids]
                assert len(selected) == len(ids)
                scores[name] = 100 * sum(per_query(r, dataset)[main] for r in selected) / len(selected)
            groups.append({"label": value, "n": len(ids), "scores": scores})
        result[field] = groups
    return result


def load_dataset(dataset, plan):
    info, expected = DATASETS[dataset], plan["datasets"][dataset]["queries"]
    method_rows, statuses, sources, runner_metrics = {}, [], {}, {}
    base = read(info["baseline"])
    if base is not None:
        assert len(base) == expected and len({r[info['key']] for r in base}) == expected
        method_rows["lincir"] = base
        sources["lincir"] = rel(info["baseline"])
    for mode in ["direct", "direct-edit"]:
        path = OUT / dataset / f"{mode}_latest_summary.json"
        summary = read(path)
        if summary is None:
            statuses.append({"mode": mode, "state": "pending", "complete_queries": None, "expected_queries": expected})
            continue
        done = summary.get("all_queries_complete") is True
        statuses.append({"mode": mode, "state": "complete" if done else "running",
                         **{k: summary.get(k) for k in ["config_hash", "complete_queries", "expected_queries", "expected_calls", "new_calls_this_invocation", "cache_hits_this_invocation", "invalid_records", "new_model_inference_seconds", "cached_inference_seconds_reused", "wall_seconds_this_invocation", "wall_time_scope"]},
                         "source": rel(path)})
        if not done:
            continue
        assert summary["complete_queries"] == expected and summary["expected_queries"] == expected
        policies = ["lincir", "direct_pure", "gap0p50"] if mode == "direct" else ["direct_pure"]
        for policy in policies:
            ranking_path = Path(summary["ranking_paths"][policy])
            rows = read(ranking_path, required=True)
            assert len(rows) == expected
            name = "edit_pure" if mode == "direct-edit" else policy
            if name == "lincir" and "lincir" in method_rows:
                old = {r[info['key']]: r for r in method_rows['lincir']}
                assert all(r['top100'] == old[r[info['key']]]['top100'] for r in rows)
            method_rows[name] = rows
            sources[name] = rel(ranking_path)
            runner_metrics[name] = summary["metrics"][policy]["overall"]
    base = method_rows.get("lincir")
    results = {}
    if base:
        for name, rows in method_rows.items():
            metric = summarize_rows(dataset, rows, base)
            if name in runner_metrics:
                for key in info["metrics"]:
                    runner_key = "any_annotated_positive_top1_percent" if key == "positive_top1" else key
                    assert abs(metric[key] - runner_metrics[name][runner_key]) < 1e-8, (dataset, name, key)
            results[name] = {"label": METHODS[name], "source": sources[name], **metric}
    return {"title": info["title"], "expected_queries": expected, "main_metric": info["main"], "scope": info["scope"],
            "all_four_complete": all(name in results for name in METHODS), "methods": results, "status": statuses,
            "candidate_ceiling": candidate_ceiling(dataset, base) if base else None,
            "subgroups": grouped_metrics(dataset, method_rows)}, method_rows


def resource_usage(datasets):
    """Summarize completed invocations; cached records include historical peaks."""
    previous = read(OUT / 'resource_usage.json') or {}
    cached = {(r['dataset'], r['mode']): r for r in previous.get('rows', [])}
    rows = []
    for dataset, item in datasets.items():
        for status in item['status']:
            row = {'dataset': dataset, 'dataset_label': item['title'], 'mode': status['mode'],
                   'mode_label': '旧提示' if status['mode'] == 'direct' else '操作提示',
                   'state': status['state'], 'expected_queries': item['expected_queries'],
                   'complete_queries': status.get('complete_queries'), 'source': status.get('source')}
            if status['state'] != 'complete':
                # Do not present partial elapsed time or a partial peak as final cost.
                rows.append(row)
                continue
            expected_calls = item['expected_queries'] * 10
            assert status['expected_calls'] == expected_calls
            assert status['new_calls_this_invocation'] + status['cache_hits_this_invocation'] == expected_calls
            source = OUT / status['source']
            source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
            records_dir = OUT / dataset / status['mode'] / status['config_hash'] / 'records'
            record_paths = list(records_dir.glob('*.json'))
            assert len(record_paths) == expected_calls, (dataset, status['mode'], len(record_paths))
            old = cached.get((dataset, status['mode']), {})
            if old.get('source_sha256') == source_sha and old.get('record_count') == expected_calls:
                peak, total_forward = old['peak_allocated_MiB'], old['all_records_forward_seconds']
            else:
                peak, total_forward = 0.0, 0.0
                for path in record_paths:
                    record = read(path, required=True)
                    assert record['dataset'] == dataset and record['config_hash'] == status['config_hash']
                    peak = max(peak, record['peak_allocated_MiB'])
                    total_forward += record['seconds']
            assert abs(total_forward - status['new_model_inference_seconds'] - status['cached_inference_seconds_reused']) < 1e-4
            wall = status['wall_seconds_this_invocation']
            row.update(config_hash=status['config_hash'], source_sha256=source_sha,
                       record_source=rel(records_dir), record_count=expected_calls,
                       new_calls=status['new_calls_this_invocation'], cache_hits=status['cache_hits_this_invocation'],
                       wall_seconds=wall, wall_minutes=wall / 60,
                       wall_seconds_per_query=wall / item['expected_queries'],
                       new_forward_seconds=status['new_model_inference_seconds'],
                       new_forward_minutes=status['new_model_inference_seconds'] / 60,
                       cached_forward_seconds=status['cached_inference_seconds_reused'],
                       all_records_forward_seconds=total_forward, peak_allocated_MiB=peak,
                       wall_time_scope=status['wall_time_scope'])
            rows.append(row)
    return {'source': 'resource_usage.json', 'rows': rows,
            'scope': 'Completed reranking invocations only; excludes earlier dataset/model download and LinCIR feature extraction/retrieval.',
            'forward_scope': 'Synchronized model forward plus Yes/No score extraction; excludes image loading and processor work.',
            'peak_scope': 'Maximum peak_allocated_MiB across all completed candidate records, including reused cache; PyTorch allocated memory, not total GPU usage.',
            'gap_policy': 'gap0p50 reuses the direct scores and does not avoid any of its model calls.',
            'circo_direct_resume_note': 'CIRCO direct: 2199 new calls + 1 cached smoke call; the current wall time excludes the earlier approximately 10-second smoke invocation, so it is not a wholly cold full run.'}


def resource_cells(row):
    if row['state'] != 'complete':
        return ['待完成'] * 6
    return [f"{row['new_calls']:,}", f"{row['cache_hits']:,}", f"{row['wall_minutes']:.2f}",
            f"{row['wall_seconds_per_query']:.2f}", f"{row['new_forward_minutes']:.2f}",
            f"{row['peak_allocated_MiB']:.0f}"]


RESOURCE_NOTES = [
    '本机 RTX 4060 Laptop / 8GB 显存，Qwen3-VL-2B，逐候选双图核验。表中是重排脚本本次运行，不含此前下载、LinCIR 图库特征提取与初检。未完成模式不填最终资源值。',
    '端到端计时包含初始化/加载、缓存检查、图片读入、预处理、推理、评价和排名写入，不含最后 summary 文件写入；每查询均摊秒=本次端到端秒数÷完整查询数，不是独立单条交互的延迟。',
    '模型前向累计只计本次新推理，含 Yes/No 分数提取与 CUDA 同步，不含读图与预处理，因此不能当成整轮耗时。峰值取该模式全部候选记录（含复用缓存）的 PyTorch allocated 最大值，不是任务管理器总显存，也不包含其他进程。',
    'CIRCO 旧提示是 2,199 次新推理＋1 次先前冒烟缓存；本次壁钟不含前次单候选冒烟约 10 秒，不能称完全冷启动的全量耗时。',
    'MA-CIR 操作提示在约第 1,040 条查询后出现前向及预处理等环节耗时升高；当时 AC 供电、空闲内存未见明显故障。这是运行过程观察，跨模式壁钟差不能全部归因于提示长度，也不能据快照断定频率因果；未调整系统、优先级或模型设置。详见 runtime_slowdown_observation.json。',
    '0.5 优势回退复用旧提示全部候选分数，不节省模型调用；额外排序计算很轻，但这里未单独计时。',
]


def resource_html(resources):
    rows = []
    for row in resources['rows']:
        cells = ''.join(f'<td class="num">{esc(value)}</td>' for value in resource_cells(row))
        state = '' if row['state'] == 'complete' else f' · {row.get("complete_queries") or 0}/{row["expected_queries"]} 条完成'
        rows.append(f'<tr><td>{esc(row["dataset_label"])}</td><td>{esc(row["mode_label"] + state)}</td>{cells}</tr>')
    notes = ''.join(f'<p class="caption">{esc(note)}</p>' for note in RESOURCE_NOTES)
    return '<section class="panel" id="resources"><h2>4060 本机实测：时间与显存</h2><div class="tablewrap"><table><thead><tr><th>数据</th><th>实际推理模式</th><th>新调用</th><th>缓存</th><th>本次端到端/分钟</th><th>均摊/秒每查询</th><th>新前向累计/分钟</th><th>峰值 allocated/MiB</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'+notes+'<a href="resource_usage.json">核对资源原始数值与 summary / records 来源</a></section>'


class Thumbnails:
    def __init__(self):
        self.archive = None
        self.root = OUT / "images"
        self.root.mkdir(parents=True, exist_ok=True)

    def make(self, dataset, image):
        name = str(image)
        if dataset == "macir-heldout":
            source = ROOT / "data/MACIR_dataset/images" / name
            stamp = f"{source.stat().st_size}/{source.stat().st_mtime_ns}"
        else:
            source = ROOT / "data/circo/unlabeled2017.zip"
            stamp = str(source.stat().st_size)
        digest = hashlib.sha256(f"{dataset}/{name}/{stamp}/720x480".encode()).hexdigest()[:20]
        dest = self.root / f"{dataset}_{digest}.jpg"
        if not dest.exists():
            if dataset == "macir-heldout":
                raw = source.read_bytes()
            else:
                if self.archive is None:
                    self.archive = zipfile.ZipFile(source)
                raw = self.archive.read(f"unlabeled2017/{int(image):012d}.jpg")
            with Image.open(io.BytesIO(raw)) as original:
                im = ImageOps.exif_transpose(original).convert("RGB")
                im.thumbnail((720, 480), Image.Resampling.LANCZOS)
                im.save(dest, quality=88)
        return rel(dest)

    def close(self):
        if self.archive:
            self.archive.close()


def select_cases(dataset, rows_by_method, thumbnails):
    if "lincir" not in rows_by_method:
        return []
    key, main = DATASETS[dataset]["key"], DATASETS[dataset]["main"]
    base = {r[key]: r for r in rows_by_method["lincir"]}
    cases, used = [], set()
    for method in ["direct_pure", "edit_pure"]:
        rows = rows_by_method.get(method, [])
        for sign, label in [(1, "指标上升"), (-1, "指标下降")]:
            eligible = [r for r in rows if sign * (per_query(r, dataset)[main] - per_query(base[r[key]], dataset)[main]) > 1e-12]
            # Prefer a changed first image for a three-image view, then a new query.
            eligible.sort(key=lambda r: (r[key] in used, image_id(dataset, r, 'winner') == image_id(dataset, base[r[key]], 'winner'), r[key]))
            if not eligible:
                continue
            row = eligible[0]
            old, qid = base[row[key]], row[key]
            used.add(qid)
            pictures = []
            for role, r in [("reference", old), ("baseline", old), ("new", row)]:
                image = image_id(dataset, r, 'reference' if role == 'reference' else 'winner')
                pictures.append({"role": role, "image": image, "thumbnail": thumbnails.make(dataset, image),
                                 "is_annotated_positive": False if role == "reference" else annotated(dataset, row, image)})
            case = {"dataset": dataset, "query_id": qid, "method": method, "method_label": METHODS[method], "selection": label,
                    "instruction": row["relative_caption"], "main_metric": main,
                    "baseline_value_percent": 100 * per_query(old, dataset)[main], "new_value_percent": 100 * per_query(row, dataset)[main], "images": pictures,
                    "interpretation": "仅报告保存的排序与官方标注关系；未对图片内容作新的视觉判断。"}
            if dataset == "macir-heldout":
                case.update(baseline_target_rank=old["target_rank"], new_target_rank=row["target_rank"])
            else:
                case.update(baseline_positive_ranks=old["positive_ranks"], new_positive_ranks=row["positive_ranks"])
            cases.append(case)
    return cases


def prompt_comparison_sentence(comparison):
    lo, hi = comparison['paired_cluster_bootstrap_95_percentile_interval']
    qualification = '区间跨过 0，尚不足以认定操作提示稳定优于旧提示。' if lo <= 0 <= hi else '这是当前公开验证的描述区间，不是跨数据泛化保证。'
    return f"CIRCO 操作提示相对旧提示仅有 {comparison['difference_percentage_points']:+.2f} 个百分点的点估计变化；按关联图片组计算的 95% 配对区间为 [{lo:+.2f}, {hi:+.2f}] 个百分点。{qualification}"


def load_prompt_comparison(datasets):
    path = OUT / 'circo-val/edit_vs_direct_ap10.json'
    comparison = read(path)
    methods = datasets['circo-val']['methods']
    if not comparison or not all(m in methods for m in ('direct_pure', 'edit_pure')):
        return None
    assert comparison['n_queries'] == datasets['circo-val']['expected_queries']
    assert abs(comparison['direct_mAP10_percent'] - methods['direct_pure']['mAP@10']) < 1e-8
    assert abs(comparison['direct_edit_mAP10_percent'] - methods['edit_pure']['mAP@10']) < 1e-8
    assert abs(comparison['difference_percentage_points'] - (methods['edit_pure']['mAP@10'] - methods['direct_pure']['mAP@10'])) < 1e-8
    return {**comparison, 'source': rel(path)}


def load_macir_prompt_comparison(datasets, raw):
    path = OUT / 'macir-heldout/edit_vs_direct.json'
    comparison = read(path)
    item = datasets['macir-heldout']
    completed_modes = {x['mode'] for x in item['status'] if x['state'] == 'complete'}
    if not comparison or completed_modes != {'direct', 'direct-edit'}:
        return None
    methods = item['methods']
    if not all(m in methods for m in ('lincir', 'direct_pure', 'edit_pure')):
        return None
    assert comparison['n_queries'] == item['expected_queries'] == 1621
    rows = {m: {r['query_id']: r for r in raw['macir-heldout'][m]} for m in ('lincir', 'direct_pure', 'edit_pure')}
    assert set(rows['lincir']) == set(rows['direct_pure']) == set(rows['edit_pure'])
    for k in (1, 5):
        name = f'R@{k}'
        metric = comparison['metrics'][name]
        old_hits = {q for q, r in rows['direct_pure'].items() if r['target_rank'] <= k}
        new_hits = {q for q, r in rows['edit_pure'].items() if r['target_rank'] <= k}
        assert abs(metric['direct_score_percent'] - methods['direct_pure'][name]) < 1e-8
        assert abs(metric['direct_edit_score_percent'] - methods['edit_pure'][name]) < 1e-8
        assert abs(metric['difference_percentage_points'] - (methods['edit_pure'][name] - methods['direct_pure'][name])) < 1e-8
        assert metric['direct_hits'] == len(old_hits) and metric['direct_edit_hits'] == len(new_hits)
        assert set(metric['edit_gain_ids']) == new_hits - old_hits
        assert set(metric['edit_loss_ids']) == old_hits - new_hits
        assert metric['edit_gains'] == len(new_hits - old_hits) and metric['edit_losses'] == len(old_hits - new_hits)
        assert metric['unchanged_queries'] == 1621 - len(new_hits ^ old_hits)
        lo, hi = metric['paired_cluster_bootstrap_95_percentile_interval']
        assert -100 <= lo <= hi <= 100 and metric['clusters'] == comparison['clusters']
    base = {q for q, r in rows['lincir'].items() if r['target_rank'] == 1}
    direct = {q for q, r in rows['direct_pure'].items() if r['target_rank'] == 1}
    edit = {q for q, r in rows['edit_pure'].items() if r['target_rank'] == 1}
    expected_sets = {
        'original_direct_damage': base - direct,
        'rescued_original_direct_damage': (base - direct) & edit,
        'remaining_original_direct_damage': (base - direct) - edit,
        'newly_damaged_formerly_safe': (base & direct) - edit,
        'direct_edit_total_damage': base - edit,
        'original_direct_gain': direct - base,
        'lost_original_direct_gain': (direct - base) - edit,
        'new_edit_gain_over_both_baseline_and_direct': edit - (base | direct),
    }
    accounting = comparison['top1_damage_and_gain_accounting']
    for name, ids in expected_sets.items():
        assert accounting[name+'_count'] == len(ids)
        assert set(accounting[name+'_ids']) == ids
    assert [x['query_id'] for x in comparison['fixed_examples']] == [208, 369, 177, 623]
    for example in comparison['fixed_examples']:
        qid = example['query_id']
        for name, key in [('lincir', 'lincir_target_rank'), ('direct_pure', 'direct_target_rank'), ('edit_pure', 'direct_edit_target_rank')]:
            assert example[key] == rows[name][qid]['target_rank']
    for mode in ('direct', 'direct-edit'):
        source = OUT / 'macir-heldout' / f'{mode}_latest_summary.json'
        current = read(source, required=True)
        assert current['all_queries_complete'] is True
        assert current['config_hash'] == comparison['source_config_hashes'][mode]
        assert comparison['input_sha256'][str(source.resolve())] == hashlib.sha256(source.read_bytes()).hexdigest()
    return {**comparison, 'source': rel(path)}


def interval_description(metric):
    lo, hi = metric['paired_cluster_bootstrap_95_percentile_interval']
    if lo <= 0 <= hi:
        return '区间跨0，尚不支持稳定差异'
    return '当前固定集的描述区间高于0' if lo > 0 else '当前固定集的描述区间低于0'


def macir_comparison_sentences(comparison):
    lines = []
    for key in ('R@1', 'R@5'):
        metric = comparison['metrics'][key]
        lo, hi = metric['paired_cluster_bootstrap_95_percentile_interval']
        lines.append(f'MA-CIR 操作提示减旧提示：{key} 差值 {metric["difference_percentage_points"]:+.2f} 个百分点，95% 配对区间 [{lo:+.2f}, {hi:+.2f}]；{interval_description(metric)}。')
    return lines


def macir_damage_sentence(comparison):
    d = comparison['top1_damage_and_gain_accounting']
    return (f'原提示误伤的 {d["original_direct_damage_count"]} 条中，操作提示救回 {d["rescued_original_direct_damage_count"]} 条、仍误伤 {d["remaining_original_direct_damage_count"]} 条；'
            f'同时新误伤 {d["newly_damaged_formerly_safe_count"]} 条此前 LinCIR 和原提示都正确的查询，总误伤为 {d["direct_edit_total_damage_count"]} 条。'
            f'它还丢掉原提示新增命中的 {d["lost_original_direct_gain_count"]} 条，并新增纠正 {d["new_edit_gain_over_both_baseline_and_direct_count"]} 条此前两者都未命中的查询。'
            '这里的误伤专指丢失 LinCIR 原有首位命中，与两种提示之间所有名次退化不是同一个数量。')


def research_sources():
    folder = ROOT.parents[1] / '选题调研/组合图像检索'
    return [{'label': label, 'source': rel(folder / name)} for label, name in [
        ('本轮论文与模型：7 项机制、资源和创新边界', '01_研究条目与代码核查.md'),
        ('本轮数据核查：CIRCUS、FISD、PinPoint、i-CIR、EDIR', '03_原始数据实际访问核查.md'),
    ] if (folder / name).is_file()]


def load_posthoc_diagnostics(raw):
    coverage_path = OUT / 'candidate_coverage.json'
    coverage = read(coverage_path)
    if coverage:
        for name, data in coverage['datasets'].items():
            dataset = 'circo-val' if name == 'circus42' else name
            ids = set(data['query_ids'])
            key = DATASETS[dataset]['key']
            rows = [r for r in raw[dataset]['lincir'] if r[key] in ids]
            assert len(rows) == data['n'] == len(ids)
            for k in coverage['k_values']:
                if dataset == 'macir-heldout':
                    count = sum(r['target_rank'] <= k for r in rows)
                else:
                    count = sum(any(image in r['gt_img_ids'] for image in r['top100'][:k]) for r in rows)
                expected = data['coverage_by_k'][str(k)]
                assert expected['queries_with_annotated_answer'] == count
                assert abs(expected['coverage_percent'] - 100 * count / len(rows)) < 1e-8
        coverage = {**coverage, 'source': rel(coverage_path)}

    ref_path = OUT / 'circo-val/reference_last_diagnostic.json'
    reference_last = read(ref_path)
    if reference_last and all(m in raw['circo-val'] for m in ('lincir', 'direct_pure')):
        rows = read(reference_last['rankings_path'], required=True)
        originals = {r['id']: r for r in raw['circo-val']['lincir']}
        assert len(rows) == len(originals) == reference_last['n']
        for row in rows:
            old = originals[row['id']]
            first = old['top100'][:10]
            ref = old['reference_img_id']
            expected = [image for image in first if image != ref] + [ref] if ref in first else first
            assert row['top100'] == expected + old['top100'][10:]
            positives = set(old['gt_img_ids'])
            for k in (5, 10, 25, 50):
                hits, numerator = 0, 0.0
                for rank, image in enumerate(row['top100'][:k], 1):
                    if image in positives:
                        hits += 1
                        numerator += hits / rank
                assert abs(row['ap'][str(k)] - numerator / min(len(positives), k)) < 1e-10
        for method in ('lincir', 'direct_pure', 'reference_last'):
            source = rows if method == 'reference_last' else raw['circo-val'][method]
            for k in (5, 10, 25, 50):
                score = 100 * sum(r['ap'][str(k)] for r in source) / len(source)
                assert abs(reference_last['metrics'][method][f'mAP@{k}'] - score) < 1e-8
        reference_last = {**reference_last, 'source': rel(ref_path)}
    else:
        reference_last = None
    return {'candidate_coverage': coverage, 'reference_last': reference_last}


def conclusions(datasets, prompt_comparison=None, macir_comparison=None):
    lines = []
    for dataset, item in datasets.items():
        methods, main = item['methods'], item['main_metric']
        if 'lincir' not in methods or 'direct_pure' not in methods:
            continue
        base, pure = methods['lincir'], methods['direct_pure']
        lines.append(f"{item['title']}：固定旧提示核验的 {main} 为 {number(pure[main])}，LinCIR 为 {number(base[main])}，相差 {pure[main]-base[main]:+.2f} 个百分点。")
        if 'gap0p50' in methods:
            gate = methods['gap0p50']
            unit = "首位误伤" if dataset == "macir-heldout" else "AP@10 下降查询"
            lines.append(f"同一数据上，0.5 回退的 {main} 为 {number(gate[main])}；{unit} {len(pure['worsened_query_ids'])} → {len(gate['worsened_query_ids'])}，同时指标上升查询 {len(pure['improved_query_ids'])} → {len(gate['improved_query_ids'])}。这是固定规则的取舍，不重新选阈值。")
        if 'edit_pure' in methods:
            edit = methods['edit_pure']
            secondary = "R@5" if dataset == "macir-heldout" else "mAP@5"
            lines.append(f"操作提示的 {main} 为 {number(edit[main])}，{secondary} 为 {number(edit[secondary])}；旧提示对应为 {number(pure[main])}、{number(pure[secondary])}。主指标和辅助指标分别判断。")
    if prompt_comparison:
        lines.append(prompt_comparison_sentence(prompt_comparison))
    if macir_comparison:
        lines.extend(macir_comparison_sentences(macir_comparison))
    if not all(x['all_four_complete'] for x in datasets.values()):
        lines.append("四配置尚未在两套数据上全部完成，当前不形成最终跨数据结论，也不从部分运行记录外推成绩。")
    else:
        lines.append("两套数据使用不同指标与参考图协议，不平均分数。MA-CIR 是预先隔离的留出检查；CIRCO 是此前看过的公开验证迁移，不能共同包装为两套全新盲测。")
    return lines


def table(dataset, item):
    info, rows = DATASETS[dataset], []
    labels = {'positive_top1': '首位为任一标注正例'}
    for method, name in METHODS.items():
        r = item['methods'].get(method)
        if r is None:
            rows.append(f'<tr><td>{esc(name)}</td><td colspan="{len(info["metrics"])+1}" class="muted">待完整运行结束</td></tr>')
            continue
        cells = ''.join(f'<td class="num">{number(r[m])}</td>' for m in info['metrics'])
        changes = '—' if method == 'lincir' else f'<span class="good">+{len(r["improved_query_ids"])}</span> / <span class="bad">−{len(r["worsened_query_ids"])}</span>'
        rows.append(f'<tr class="{"pure" if method == "direct_pure" else ""}"><td>{esc(name)}</td>{cells}<td class="num">{changes}</td></tr>')
    header = ''.join(f'<th>{esc(labels.get(m,m))}</th>' for m in info['metrics'])
    definition = '新增首位命中 / 丢失原有首位命中' if dataset == 'macir-heldout' else '逐查询 AP@10 上升 / 下降；不是简单答对数'
    return f'<div class="tablewrap"><table><thead><tr><th>固定配置</th>{header}<th>相对 LinCIR 上升 / 下降</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div><p class="caption">所有分数为百分数。末列表示{definition}。没有新增模型训练或按本轮结果搜索超参数。</p>'


def subgroup_html(dataset, item):
    names = {'condition_type':'修改操作', 'composition_type':'组合条件', 'semantic_aspects':'语义属性（可重叠）'}
    parts = []
    for field, groups in item['subgroups'].items():
        rows = ''.join('<tr><td>'+esc(g['label'])+'</td><td>'+str(g['n'])+'</td>'+''.join(f'<td class="num">{number(g["scores"].get(m))}</td>' for m in METHODS)+'</tr>' for g in groups)
        head = ''.join('<th>'+esc(v)+'</th>' for v in METHODS.values())
        parts.append(f'<details><summary>分项：{names[field]} · {esc(item["main_metric"])}</summary><div class="casebody"><div class="tablewrap"><table><thead><tr><th>类别</th><th>n</th>{head}</tr></thead><tbody>{rows}</tbody></table></div><p class="caption">类别只用于事后统计，不输入模型或决定规则。CIRCO 语义属性可重叠，不能把各行 n 相加当总样本数；小分组只作描述。</p></div></details>')
    return ''.join(parts)


def statistics_html(dataset, stats):
    data = (stats or {}).get('datasets',{}).get(dataset,{})
    if not data.get('methods'):
        return '<p class="caption">关联图片组的配对描述区间待完整统计后补入，不把未完成统计填成零。</p>'
    main = DATASETS[dataset]['main']
    rows = []
    for method, label in METHODS.items():
        if method not in data['methods']:
            continue
        metric = data['methods'][method][main]
        lo, hi = metric['paired_cluster_bootstrap_95_percentile_interval']
        rows.append(f'<tr><td>{esc(label)}</td><td class="num">{metric["difference_percentage_points"]:+.2f} pp</td><td class="num">[{lo:+.2f}, {hi:+.2f}] pp</td></tr>')
    return '<details><summary>补充：相对 LinCIR 的配对描述区间</summary><div class="casebody"><p>按关联图片组重采样，避免把同源查询全部当作独立样本。这里是描述性不确定性分析，不是泛化保证或多重比较校正。</p><div class="tablewrap"><table><thead><tr><th>方法</th><th>主指标差值</th><th>95% 分位数区间</th></tr></thead><tbody>'+''.join(rows)+f'</tbody></table></div><p class="caption">关联组数 {data["cluster_count"]}；最大组 {data["largest_cluster_queries"]} 条查询。MA-CIR 按来源家族连通，CIRCO 按参考图与标注正例连通；未标注语义关系不可见。</p></div></details>'


def cases_html(cases):
    pieces = []
    for index, case in enumerate(cases):
        figures = []
        labels = {'reference':'参考图', 'baseline':'LinCIR 首位', 'new':'固定方案首位'}
        for image in case['images']:
            positive = image['is_annotated_positive']
            tag = '检索输入' if image['role']=='reference' else '官方标注正例' if positive else '未标为正例'
            figures.append(f'<figure class="{"target" if positive else ""}"><img data-src="{esc(image["thumbnail"])}" loading="lazy" decoding="async" alt="{esc(labels[image["role"]])}"><figcaption><b>{labels[image["role"]]} · {tag}</b><span class="filename">{esc(image["image"])}</span></figcaption></figure>')
        rank = f'指定目标排名 {case["baseline_target_rank"]} → {case["new_target_rank"]}' if case['dataset']=='macir-heldout' else f'逐查询 AP@10 {case["baseline_value_percent"]:.2f}% → {case["new_value_percent"]:.2f}%；标注正例排名 {case["baseline_positive_ranks"]} → {case["new_positive_ranks"]}'
        pieces.append(f'<details class="validation-case"><summary>#{case["query_id"]} · {esc(case["method_label"])} · {case["selection"]}</summary><div class="casebody"><p><b>修改要求：</b>{esc(case["instruction"])}</p><p>{esc(rank)}</p><div class="casegrid">{"".join(figures)}</div><p class="caption">{case["interpretation"]} 三联只展示首位图片，AP@10 的变化还可能来自第 2—10 名。“未标为正例”不代表已证实语义错误。</p></div></details>')
    return ''.join(pieces) or '<p class="muted">完整方法结果生成后再选择实际排序案例。</p>'


def load_visual_review(raw, thumbnails):
    path = OUT / 'circo-val/visual_review/observations.json'
    review = read(path)
    if review is None:
        return None
    old_rows = raw.get('circo-val', {}).get('lincir')
    new_rows = raw.get('circo-val', {}).get('direct_pure')
    if old_rows is None or new_rows is None:
        return None
    old = {r['id']: r for r in old_rows}
    new = {r['id']: r for r in new_rows}
    changes = [(qid, new[qid]['ap']['10'] - old[qid]['ap']['10']) for qid in old]
    positive = sorted((x for x in changes if x[1] > 1e-12), key=lambda x: (-x[1], x[0]))[:2]
    negative = sorted((x for x in changes if x[1] < -1e-12), key=lambda x: (x[1], x[0]))[:2]
    assert [c['query_id'] for c in review['cases']] == [q for q, _ in positive + negative]
    for case in review['cases']:
        qid = case['query_id']
        assert abs(old[qid]['ap']['10'] - case['ap10_before']) < 1e-10
        assert abs(new[qid]['ap']['10'] - case['ap10_after']) < 1e-10
        assert old[qid]['top100'][0] == case['images']['lincir_top1']
        assert new[qid]['top100'][0] == case['images']['direct_top1']
        assert old[qid]['reference_img_id'] == case['images']['reference']
        assert set(case['gt_img_ids']) == set(old[qid]['gt_img_ids'])
        case['thumbnails'] = {role: thumbnails.make('circo-val', image) for role, image in case['images'].items()}
        assert all(Path(p).is_file() for p in case['paths'].values())
    return {'source': rel(path), 'review_boundary': '由 Codex 查看完整原图后的 AI 视觉复核，供组员复核；不是独立真人标注。不改变标签、排名或评分，不推断全体失败比例。', **review}


def visual_review_html(review):
    if not review:
        return ''
    cards = []
    for case in review['cases']:
        figures = []
        labels = {'reference': '参考图', 'lincir_top1': 'LinCIR 首位', 'direct_top1': '旧提示直接核验首位'}
        for role, name in labels.items():
            hit = False if role == 'reference' else case['lincir_top1_annotated' if role == 'lincir_top1' else 'direct_top1_annotated']
            annotation = '检索输入' if role == 'reference' else '官方标注正例' if hit else '未标为正例'
            figures.append(f'<figure class="{"target" if hit else ""}"><a href="{link(Path(case["paths"][role]))}" target="_blank" rel="noopener"><img data-src="{esc(case["thumbnails"][role])}" loading="lazy" decoding="async" alt="{esc(name)}"></a><figcaption><b>{name} · {annotation}</b><span class="filename">{case["images"][role]}</span></figcaption></figure>')
        state = '改善' if case['kind']=='improved' else '退化'
        cards.append(f'<details class="validation-case"><summary>#{case["query_id"]} · AP@10 {state} · {case["ap10_before"]*100:.2f}% → {case["ap10_after"]*100:.2f}%</summary><div class="casebody"><p><b>修改要求：</b>{esc(case["caption"])}</p><div class="casegrid">{"".join(figures)}</div><p><b>Codex 图像观察：</b>{esc(case["observation"])}</p><p><b>解释及边界：</b>{esc(case["interpretation"])}</p><p class="caption">{esc(case["positive_rank_change"])} 点击图片可查看完整原 JPEG；此处为单查询 AP@10，不是整体 mAP@10。</p></div></details>')
    return '<section style="margin-top:28px"><h3>CIRCO：按指标变化极值选出的 4 例 AI 视觉复核</h3><p>在全部 220 条中，按旧提示直接核验相对同一 LinCIR 的逐查询 ΔAP@10，选最大两次改善和最大两次退化；同差值按查询 ID 升序。规则选例后由 Codex 查看完整原图，供组员复核，<b>不是人工独立标注</b>。</p><div class="notice">这 4 例不是代表性抽样，不能据此推断全 220 条的失败类型占比。视觉解释不改变官方标签、排名或分数；未标注图片仍可能有合理语义。</div>'+''.join(cards)+f'<p>{esc(review["conclusion"])}</p><a href="{quote(review["source"],safe="/._-")}">查看选例规则与原始观察记录</a></section>'


def load_macir_visual_review(raw, thumbnails):
    path = OUT / 'macir-heldout/visual_review/observations.json'
    review = read(path)
    methods = raw.get('macir-heldout', {})
    if not review or not all(m in methods for m in ('lincir', 'direct_pure')):
        return None
    old = {r['query_id']: r for r in methods['lincir']}
    new = {r['query_id']: r for r in methods['direct_pure']}
    assert review['all_queries_complete'] is True and review['total_queries'] == len(old) == len(new) == 1621
    selection = read(review['selection_file'], required=True)
    assert selection['no_image_based_selection'] is True and selection['no_direct_edit_results_read'] is True
    positive = sorted((qid for qid in old if 2 <= old[qid]['target_rank'] <= 10 and new[qid]['target_rank'] == 1), key=lambda qid: (-old[qid]['target_rank'], qid))[:2]
    negative = sorted((qid for qid in old if old[qid]['target_rank'] == 1 and new[qid]['target_rank'] > 1), key=lambda qid: (-new[qid]['target_rank'], qid))[:2]
    assert [c['query_id'] for c in review['cases']] == positive + negative
    assert [c['query_id'] for c in selection['cases']] == positive + negative
    for case in review['cases']:
        qid = case['query_id']
        assert case['target_rank_before'] == old[qid]['target_rank']
        assert case['target_rank_after'] == new[qid]['target_rank']
        assert case['caption'] == old[qid]['relative_caption']
        expected = {'reference': old[qid]['reference_image'], 'lincir_top1': old[qid]['top100'][0]['image'],
                    'direct_top1': new[qid]['top100'][0]['image'], 'target': old[qid]['target_image']}
        assert case['images'] == expected
        for role, name in expected.items():
            source = ROOT / 'data/MACIR_dataset/images' / name
            assert Path(case['paths'][role]).resolve() == source.resolve() and source.is_file()
        assert Path(case['paths']['comparison']).is_file()
        case['thumbnails'] = {role: thumbnails.make('macir-heldout', name) for role, name in expected.items()}
    return {**review, 'source': rel(path), 'selection_source': rel(Path(review['selection_file']))}


def macir_visual_review_html(review):
    if not review:
        return ''
    cases = {c['query_id']: c for c in review['cases']}
    display_order = [208, 623, 369, 177]
    assert set(cases) == set(display_order)
    headlines = {208:'替换的是鼠标，还是键盘？', 623:'要求替换，却只添加了新动物', 369:'从只有地面到正确添加鸟', 177:'删除对象选错；原句也有歧义'}
    cards = []
    for qid in display_order:
        case = cases[qid]
        figures = []
        for role, label in [('reference','参考图'), ('lincir_top1','LinCIR 首位'), ('direct_top1','旧提示 VLM 首位')]:
            hit = role != 'reference' and case['images'][role] == case['images']['target']
            mark = '检索输入' if role == 'reference' else '官方指定目标' if hit else '非指定目标'
            figures.append(f'<figure class="{"target" if hit else ""}"><a href="{link(Path(case["paths"][role]))}" target="_blank" rel="noopener"><img data-src="{esc(case["thumbnails"][role])}" loading="lazy" decoding="async" alt="{label}"></a><figcaption><b>{label} · {mark}</b><span class="filename">{esc(case["images"][role])}</span></figcaption></figure>')
        state = '改善' if case['kind'] == 'improved' else '退化'
        cards.append(f'<details class="validation-case"><summary>#{qid} · {state} · 目标排名 {case["target_rank_before"]} → {case["target_rank_after"]} · {headlines[qid]}</summary><div class="casebody"><p><b>原修改要求：</b>{esc(case["caption"])}</p><div class="casegrid">{"".join(figures)}</div><p><b>Codex 图像观察：</b>{esc(case["observation"])}</p><p><b>解释：</b>{esc(case["interpretation"])}</p><p class="notice"><b>限定与歧义：</b>{esc(case["annotation_ambiguity"])}</p><p class="caption">{esc(case["review_focus"])} 此处只评价旧提示的实际排序，不作为操作提示的成功证据。</p><a href="{link(Path(case["paths"]["comparison"]))}">查看含指定目标的完整比例对照图</a></div></details>')
    return '<section style="margin-top:28px"><h3>MA-CIR：旧提示完整留出结果的 4 例 AI 视觉复核</h3><p>从全部 1,621 条旧提示结果中固定选取：目标升到首位的查询按原名次从后到前取两条；原本首位正确、后来退后的查询按新名次从后到前取两条；并列按查询 ID 升序。下面先呈现一成一败（208/623），保留另外两例。</p><div class="notice">选例在操作提示完成前确定，仅使用原提示完整排名；不是根据图片好看与否挑选，也不是总体错误率抽样。Codex 查看原图后的观察供组员复核，<b>不是独立真人标注</b>，不改官方标签或排名；不能由案例推出模型内部机制。</div>'+''.join(cards)+f'<p><a href="{quote(review["source"],safe="/._-")}">原始图像观察</a> · <a href="{quote(review["selection_source"],safe="/._-")}">固定选例规则与来源校验</a></p></section>'


def load_circus_diagnostic(raw):
    path = OUT / 'circo-val/circus42_diagnostic.json'
    diagnostic = read(path)
    if not diagnostic:
        return None
    methods = raw['circo-val']
    if not all(m in methods for m in METHODS):
        return None
    ids = set(diagnostic['query_ids'])
    assert len(ids) == 42 and ids <= {r['id'] for r in methods['lincir']}
    groups = diagnostic['groups']
    assert set(groups['all42']['query_ids']) == ids
    assert set(groups['solved39']['query_ids']).isdisjoint(groups['unsolved3']['query_ids'])
    assert set(groups['solved39']['query_ids']) | set(groups['unsolved3']['query_ids']) == ids
    for group in groups.values():
        selected_ids = set(group['query_ids'])
        assert group['n'] == len(selected_ids)
        for method, rows in methods.items():
            name = 'direct_edit_pure' if method == 'edit_pure' else method
            values = group['methods'][name]
            selected = [r for r in rows if r['id'] in selected_ids]
            assert values['n'] == len(selected)
            for k in (5, 10, 25, 50):
                score = 100 * sum(r['ap'][str(k)] for r in selected) / len(selected)
                assert abs(values[f'mAP@{k}'] - score) < 1e-8, (group['n'], name, k)
    for method, rows in methods.items():
        name = 'direct_edit_pure' if method == 'edit_pure' else method
        by_id = {r['id']: r for r in rows}
        for case in diagnostic['per_query']:
            assert abs(case['methods'][name]['ap']['10'] - by_id[case['query_id']]['ap']['10']) < 1e-10
    return {**diagnostic, 'source': rel(path)}


def circus_table(group):
    rows = []
    for method, label in METHODS.items():
        name = 'direct_edit_pure' if method == 'edit_pure' else method
        values = group['methods'][name]
        cells = ''.join(f'<td class="num">{number(values[m])}</td>' for m in ('mAP@5', 'mAP@10', 'mAP@25', 'mAP@50', 'any_positive_R@1'))
        rows.append(f'<tr><td>{esc(label)}</td>{cells}</tr>')
    return '<div class="tablewrap"><table><thead><tr><th>固定配置</th><th>mAP@5</th><th>mAP@10</th><th>mAP@25</th><th>mAP@50</th><th>任一正例 R@1</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'


def circus_html(diagnostic):
    if not diagnostic:
        return ''
    group = diagnostic['groups']['all42']
    ceiling = group['candidate_ceiling']
    details = ''.join(f'<h3>{label} · n={diagnostic["groups"][key]["n"]}</h3>'+circus_table(diagnostic['groups'][key]) for key, label in [('solved39', '作者划分：solved'), ('unsolved3', '作者划分：unsolved')])
    small_rows = []
    for case in diagnostic['per_query']:
        if case['external_group'] == 'unsolved':
            values = [case['methods']['direct_edit_pure' if m == 'edit_pure' else m]['ap']['10'] for m in METHODS]
            small_rows.append(f'<tr><td>{case["query_id"]}</td>'+''.join(f'<td class="num">{number(100*v)}</td>' for v in values)+'</tr>')
    small_head = ''.join(f'<th>{esc(v)}</th>' for v in METHODS.values())
    details += '<h3>unsolved 3 条逐查询 AP@10</h3><div class="tablewrap"><table><thead><tr><th>查询 ID</th>'+small_head+'</tr></thead><tbody>'+''.join(small_rows)+'</tbody></table></div><p class="caption">直接显示每条数值，避免把一条查询的变化当作稳定的分组优势。</p>'
    return '<section class="panel" id="circus42"><h2>补充诊断：CIRCUS 复核过的 CIRCO 42 条</h2><p>外部作者先依据 11 个模型的检索表现筛选，再人工复核并公开查询 ID；这里从本地 CIRCO 220 条验证结果中取出同一切片，复用四配置的既有排名，零新增模型推理。</p><div class="notice"><b>不是第三个独立测试集。</b>42 条的原指令、参考图、目标与多正例标注已逐项匹配；这里沿用本项目官方 CIRCO AP 口径，<b>不是 CIRCUS 论文的全库 nDCG 复现</b>，也不是本组新增人工标注。</div>'+circus_table(group)+f'<p class="caption">原前10候选中无标注正例：{ceiling["queries_without_annotated_positive_in_top10"]}/42 条；同候选池理想 mAP@10 上限 {ceiling["mAP@10_oracle_top10_percent"]:.2f}%。上限不代表模型得分。</p><details><summary>作者原有 solved 39 / unsolved 3 分组</summary><div class="casebody"><p>沿用作者划分，不按本轮方法的表现重分组。尤其 3 条组仅作描述，不能据此概括总体。</p>{details}</div></details><p class="caption">筛选条件来自外部研究，但使用的是本组此前观察过的数据；小切片分数可能不稳定，不据此重调提示或阈值。</p><a href="{quote(diagnostic["source"],safe="/._-")}">查看映射来源、指标定义与逐查询分数</a></section>'


def comparison_html(comparison):
    if not comparison:
        return ''
    return f'<div class="notice"><b>两种提示的直接比较：</b>{esc(prompt_comparison_sentence(comparison))}<br><span class="caption">{comparison["n_queries"]} 条查询、{comparison["clusters"]} 个关联组；描述性区间，未作多重比较校正。<a href="{quote(comparison["source"],safe="/._-")}">统计依据</a></span></div>'


def macir_comparison_html(comparison):
    if not comparison:
        return ''
    rows = []
    for key in ('R@1', 'R@5'):
        m = comparison['metrics'][key]
        lo, hi = m['paired_cluster_bootstrap_95_percentile_interval']
        rows.append(f'<tr><td>{key}</td><td class="num">{number(m["direct_score_percent"])}</td><td class="num">{number(m["direct_edit_score_percent"])}</td><td class="num">{m["difference_percentage_points"]:+.2f} pp</td><td class="num">[{lo:+.2f}, {hi:+.2f}] pp</td><td>{interval_description(m)}</td></tr>')
    examples = ''.join(f'<tr><td>{c["query_id"]}</td><td class="num">{c["lincir_target_rank"]}</td><td class="num">{c["direct_target_rank"]}</td><td class="num">{c["direct_edit_target_rank"]}</td></tr>' for c in comparison['fixed_examples'])
    return '<div style="margin-top:20px"><h3>两种提示的直接比较：操作提示 − 旧提示</h3><div class="tablewrap"><table><thead><tr><th>指标</th><th>旧提示</th><th>操作提示</th><th>差值</th><th>95%组配对区间</th><th>读法</th></tr></thead><tbody>'+''.join(rows)+f'</tbody></table></div><p class="caption">{comparison["n_queries"]} 条完整查询、{comparison["clusters"]} 个来源家族关联组、{comparison["bootstrap_replicates"]:,} 次重采样。区间描述当前固定集差异，未作多重比较校正；首位和前五分别判断，不把跨0的小涨写成稳定提升。</p><details><summary>误伤救回、新增误伤与丢失旧收益</summary><div class="casebody"><p>{esc(macir_damage_sentence(comparison))}</p></div></details><details><summary>四个事先选定案例：只比较指定目标名次</summary><div class="casebody"><div class="tablewrap"><table><thead><tr><th>查询ID</th><th>LinCIR</th><th>旧提示</th><th>操作提示</th></tr></thead><tbody>{examples}</tbody></table></div><p class="caption">208/369/177/623 在操作提示完成前已按旧提示名次变化固定；这里不重新挑有利案例，也不根据新名次自动写语义成功解释。下面的图像观察仍针对当时的旧提示输出。</p></div></details><a href="{quote(comparison["source"],safe="/._-")}">查看完整差值、误伤集合与来源校验</a></div>'


def figure_html(summary):
    figure = summary.get('comparison_figure')
    if not figure:
        return ''
    return f'<section class="panel"><h2>固定配置结果对照</h2><a href="{quote(figure,safe="/._-")}"><img src="{quote(figure,safe="/._-")}" alt="MA-CIR 与 CIRCO 四配置结果，分数据集显示各自指标" loading="lazy" style="display:block;width:100%;height:auto"></a><p class="caption">两张图采用不同评价指标，数值不跨数据集比较。点击可查看原图。</p></section>'


def research_html(summary):
    sources = summary.get('research_sources', [])
    if not sources:
        return ''
    links = ''.join(f'<a href="{quote(x["source"],safe="/._-")}">{esc(x["label"])}</a>' for x in sources)
    return '<section class="panel"><h2>后续材料：先核实，再决定扩展</h2><p>本轮文献与数据调研已更新到原有资料中。执行时，在 CIRCO 全部完成后、MA-CIR 固定推理仍运行期间并行核查了新资料；四个配置、提示和门槛始终未变。是否接入新模型或数据，在固定验证结束后决定。</p><div class="links">'+links+'</div></section>'


def posthoc_html(diagnostics):
    if not diagnostics or not any(diagnostics.values()):
        return ''
    parts = []
    coverage = diagnostics.get('candidate_coverage')
    if coverage:
        labels = {'macir-heldout':'MA-CIR 留出', 'circo-val':'CIRCO 公开验证', 'circus42':'CIRCUS 42 条切片'}
        rows = []
        for name, item in coverage['datasets'].items():
            cells = ''.join(f'<td class="num">{number(item["coverage_by_k"][str(k)]["coverage_percent"])}<br><small>{item["coverage_by_k"][str(k)]["queries_with_annotated_answer"]}/{item["n"]}</small></td>' for k in coverage['k_values'])
            rows.append(f'<tr><td>{labels[name]}</td>{cells}</tr>')
        head = ''.join(f'<th>前 {k} 候选</th>' for k in coverage['k_values'])
        parts.append('<details><summary>候选池大小：已有初检能覆盖多少查询？</summary><div class="casebody"><p>只读取已有 LinCIR 排名，统计指定目标（MA-CIR）或任一标注正例（CIRCO）是否出现在前 K。<b>本轮实际重排仍为前 10，下面不是 K=20/50/100 的重排成绩。</b></p><div class="tablewrap"><table><thead><tr><th>范围</th>'+head+'</tr></thead><tbody>'+''.join(rows)+f'</tbody></table></div><p>若未来逐候选打分，K=20/50/100 的判断次数分别约为当前的 2/5/10 倍；这里只计算数量，没有测量这些设置的耗时。候选更多也可能带来更多困难负例，覆盖率提高不保证最终排名提高。</p><p class="caption">CIRCUS42 是现有 CIRCO 的切片；未标注但语义合理的图片不计入覆盖。<a href="{quote(coverage["source"],safe="/._-")}">完整计数、正例分布与来源 SHA</a></p></div></details>')
    reference = diagnostics.get('reference_last')
    if reference:
        rows = []
        for method, label in [('lincir', 'LinCIR 原排序'), ('reference_last', '事后弱对照：将参考图移到前10末位'), ('direct_pure', '冻结配置：旧提示 VLM 核验')]:
            values = reference['metrics'][method]
            rows.append(f'<tr><td>{label}</td>'+''.join(f'<td class="num">{number(values[k])}</td>' for k in ('mAP@5','mAP@10','any_annotated_positive_top1_percent'))+'</tr>')
        parts.append(f'<details><summary>CIRCO 弱对照：是否只是把原图往后放？</summary><div class="casebody"><p>这是看过完整 CIRCO 结果后新增的事后诊断。仅当参考图本身已经位于前 10 时，把它移到第 10 位，其余候选保序，11–100 名不变；不删除图片、不补新候选、不使用目标标签决定排序。</p><div class="tablewrap"><table><thead><tr><th>方法／诊断规则</th><th>mAP@5</th><th>mAP@10</th><th>首位为任一正例</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div><p>VLM 核验高于这个简单弱对照，因此它的结果不能仅用这一条规则等同解释；但这<b>不是因果贡献分解</b>，不能将差值换算成“多少收益来自去参考图、多少来自理解修改”。</p><p class="caption">原首位为参考图 {reference["original_top1_is_reference_queries"]}/{reference["n"]} 条，参考图位于前10的有 {reference["original_reference_present_top10_queries"]} 条；简单规则实际改变 {reference["changed_order_queries"]} 条顺序。官方 AP 已独立核对。<a href="{quote(reference["source"],safe="/._-")}">规则、指标与输入依据</a></p></div></details>')
    return '<section class="panel" id="posthoc"><h2>补充：只读 CPU 诊断</h2><p>下面用于解释候选与简单规则的边界，均为已有结果的事后分析；不加入正式四配置主表，不改本轮推理或参数。</p>'+''.join(parts)+'</section>'


def render_html(summary):
    sections = [resource_html(summary['resource_usage'])]
    for dataset, item in summary['datasets'].items():
        expected = item['expected_queries']
        ceiling = item['candidate_ceiling']
        coverage = '<p class="pending">候选覆盖待完整基线文件就绪。</p>'
        if ceiling:
            positive = '指定目标' if dataset=='macir-heldout' else '任一标注正例'
            coverage = f'<div class="notice"><b>先看候选覆盖：</b>LinCIR 前 10 中包含{positive}的查询为 {ceiling["covered_queries"]}/{expected}（{ceiling["query_coverage_percent"]:.2f}%）；另 {ceiling["uncovered_queries"]} 条在前 10 中没有{positive}。仅重排这 10 张不能救回这些缺失目标。<br>假设完美排列同一候选池，{item["main_metric"]} 的事后理想上限为 {ceiling["ideal_main_metric_percent"]:.2f}%。<b>这是标注计算的上限，不是模型成绩，也没有把答案加入候选。</b></div>'
        states=[]
        for s in item['status']:
            title = '旧提示' if s['mode']=='direct' else '操作提示'
            state={'complete':'已完成','running':'进行中','pending':'待开始'}[s['state']]
            progress = f'{s["complete_queries"]}/{expected} 条完成' if s.get('complete_queries') is not None else '暂无完整记录'
            invalid = f'；无效记录 {s["invalid_records"]}，按整条原排序回退' if s.get('invalid_records') else ''
            states.append(f'<div class="status"><b>{title} · {state}</b>{progress}{invalid}</div>')
        cases = [c for c in summary['cases'] if c['dataset']==dataset]
        visual = visual_review_html(summary.get('circo_visual_review')) if dataset == 'circo-val' else macir_visual_review_html(summary.get('macir_visual_review'))
        sections.append(f'<section class="panel" id="{dataset}"><div class="scopehead"><div><h2>{item["title"]}</h2><p class="muted">{item["scope"]}</p></div><span class="tag">n = {expected} · 主指标 {item["main_metric"]}</span></div>{table(dataset,item)}{comparison_html(summary.get("circo_prompt_comparison")) if dataset == "circo-val" else macir_comparison_html(summary.get("macir_prompt_comparison"))}{coverage}{subgroup_html(dataset,item)}{statistics_html(dataset,summary.get("paired_statistics"))}<details><summary>运行进度与完成范围</summary><div class="casebody statuslist">{"".join(states)}</div></details><h3 style="margin-top:24px">实际排序案例</h3><p class="caption">每个直接核验提示各取一条指标上升、一条下降；按固定查询 ID 顺序，优先首位变化且不重复的查询。自动挑选只为解释数值，未声称具有代表性或已完成人工语义标注。</p>{cases_html(cases)}{visual}</section>')
    leads=''.join(f'<li>{esc(x)}</li>' for x in summary['conclusions'])
    warning=''.join(f'<p class="notice">{esc(x)}</p>' for x in summary['warnings'])
    return f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>组合图像检索 · 固定配置验证</title><style>{CSS}</style></head><body><header><div class="eyebrow">COMPOSED IMAGE RETRIEVAL / FIXED CONFIGURATION CHECK</div><h1>固定四个配置，看提升能否延续</h1><p>在 MA-CIR 留出与 CIRCO 公开验证上检查四个固定配置。本轮不改提示、不重选阈值、不引入新模型；后续文献与数据调研单列，不改变这轮实验。</p><span class="tag dark">两套数据 · 指标分开</span><span class="tag dark">同一前 10 候选池</span><span class="tag dark">完整结果才入表</span><nav><a href="#macir-heldout">MA-CIR 留出</a><a href="#circo-val">CIRCO 迁移</a><a href="#scope">协议与边界</a></nav></header><main><section class="panel"><h2>本轮结论</h2><ul class="summarylist">{leads}</ul>{warning}</section>{figure_html(summary)}{''.join(sections)}{circus_html(summary.get("circus42_diagnostic"))}{posthoc_html(summary.get("posthoc_diagnostics"))}<section class="panel" id="scope"><h2>固定了什么，结论止于哪里</h2><ul class="summarylist"><li>四配置：LinCIR；旧提示纯分数；旧提示 0.5 logit 优势回退；操作提示纯分数。所有设置来自开发阶段，当前不根据留出结果增删配置。</li><li>候选固定为原 LinCIR 前 10，后续名次保持原顺序。模型只接收参考图、原修改句、候选图；标签只用于评价。任何候选推理失败时整条回退。</li><li>MA-CIR 使用完整 2,298 张图库并剔除参考图；CIRCO 使用 123,403 张图库，按原官方协议保留参考图。CIRCO 采用多正例 mAP，不把某个单独目标当成全部正确答案。</li><li>MA-CIR 的留出划分以来源图片家族隔离；CIRCO 公开验证此前已观察，不能称为新增盲测。两个主指标不平均，也不直接相减。</li><li>描述区间按关联图片组重采样；不代替外部数据证据，也未校正多方法比较。上限和案例均使用公开评价标签作事后分析，不能当作模型新增能力。</li><li>自动排序样例只记录指标事实；另列两套数据的AI视觉观察，供组员复核，不是真人独立标注。完整图像按比例缩小，未裁掉主体。</li></ul><div class="links"><a href="frozen_plan.json">冻结方案</a><a href="summary.json">合并指标与案例</a><a href="README.md">文字摘要</a>{'<a href="paired_statistics.json">配对统计与候选上限</a>' if summary.get('paired_statistics') else ''}</div></section>{research_html(summary)}<footer class="foot">生成时间 {esc(summary['generated_at'])}。页面为静态结果快照；脚本只读取已保存排名并制作少量缩图，不调用 GPU 或修改标签。</footer></main><script>document.querySelectorAll('.validation-case').forEach(c=>c.addEventListener('toggle',()=>{{if(c.open)c.querySelectorAll('img[data-src]').forEach(im=>{{im.src=im.dataset.src;delete im.dataset.src;}});}}));</script></body></html>'''


def render_readme(summary):
    lines=['# 固定配置验证', '', '打开 [index.html](index.html) 查看两套数据分开的主表、分项和实际排序案例。', '', '## 本轮结论', '', *['- '+x for x in summary['conclusions']], '']
    lines += ['## 4060 本机实测：时间与显存', '', '| 数据 | 实际推理模式 | 新调用 | 缓存 | 本次端到端/分钟 | 均摊/秒每查询 | 新前向累计/分钟 | 峰值 allocated/MiB |', '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in summary['resource_usage']['rows']:
        state = '' if row['state'] == 'complete' else f" · {row.get('complete_queries') or 0}/{row['expected_queries']} 条完成"
        lines.append('| '+row['dataset_label']+' | '+row['mode_label']+state+' | '+' | '.join(resource_cells(row))+' |')
    lines += ['', *['- '+note for note in RESOURCE_NOTES], '', '[资源原始数值、summary 与 records 来源](resource_usage.json)。', '']
    for dataset, item in summary['datasets'].items():
        metrics = DATASETS[dataset]['metrics']
        lines += ['## '+item['title'], '', item['scope'], '', '| 配置 | '+' | '.join(metrics)+' | 指标上升 / 下降查询 |', '|---|'+'---:|'*(len(metrics)+1)]
        for method, label in METHODS.items():
            m=item['methods'].get(method)
            if m:
                lines += ['| '+label+' | '+' | '.join(number(m[k]) for k in metrics)+f" | +{len(m['improved_query_ids'])} / −{len(m['worsened_query_ids'])} |"]
            else:
                lines += ['| '+label+' | '+' | '.join(['待完成']*len(metrics))+' | — |']
        c=item['candidate_ceiling']
        if c:
            lines += ['', f"前10候选覆盖 {c['covered_queries']}/{item['expected_queries']} 条查询；{c['uncovered_queries']} 条无指定目标/标注正例。固定候选的理想 {item['main_metric']} 上限 {c['ideal_main_metric_percent']:.2f}%，只是事后标注分析，不是模型得分。", '']
        lines += ['MA-CIR 末列为首位得失，CIRCO 末列为逐查询 AP@10 增减，二者不能混用。', '']
    if summary.get('macir_prompt_comparison'):
        comparison = summary['macir_prompt_comparison']
        lines += ['## MA-CIR 两种提示的直接比较', '', '操作提示减旧提示；只有两次运行及配对统计全部完整才显示。', '', '| 指标 | 旧提示 | 操作提示 | 差值/百分点 | 95%组配对区间/百分点 | 读法 |', '|---|---:|---:|---:|---:|---|']
        for key in ('R@1', 'R@5'):
            m = comparison['metrics'][key]
            lo, hi = m['paired_cluster_bootstrap_95_percentile_interval']
            lines.append(f'| {key} | {number(m["direct_score_percent"])} | {number(m["direct_edit_score_percent"])} | {m["difference_percentage_points"]:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {interval_description(m)} |')
        lines += ['', macir_damage_sentence(comparison), '', '事先选定的四例目标名次对照在页面折叠区；不据新提示结果重新挑案例。描述区间未作多重比较校正，不代表对外部数据的泛化保证。', '', f'[完整配对统计及来源]({comparison["source"]})。', '']
    if summary.get('macir_visual_review'):
        lines += ['## MA-CIR 四例 AI 视觉复核', '', '从旧提示的完整1,621条留出结果按目标名次变化的固定规则选出208/369（10→1）、177/623（1→9）。规则在操作提示完成前确定，不作为新提示成功证据，也不推断总体错误类型比例。Codex查看完整原图；观察供组员复核，不是独立真人标注。', '', '优先对照208与623：前者成功区分替换鼠标和替换键盘，后者把指定狐狸换成鬣狗的要求近似成只在角落添加鬣狗。177的原句Clear有歧义，必须在将其解释为删除的前提下讨论选错对象；369单帧只支持站姿观察，不严格证明运动学意义的静止。', '', '[查看原始观察](macir-heldout/visual_review/observations.json) · [固定选例与来源](macir-heldout/visual_review/selection.json)。', '']
    if summary.get('circo_visual_review'):
        lines += ['## CIRCO 四例 AI 视觉复核', '', '按全220条逐查询ΔAP@10最大两次改善、最大两次退化选出59/27/129/174，同差值按ID升序。Codex查看完整原图后记录观察；不是人工独立标注，不改变标签/排名，不据四例推断全体失败比例。129仍可能是语义可接受但未标注的图片，174描述为空间相邻匹配较弱，不能将非标注图一律判错。', '', '[查看原始观察与选例规则](circo-val/visual_review/observations.json)。', '']
    if summary.get('circus42_diagnostic'):
        diagnostic = summary['circus42_diagnostic']
        lines += ['## CIRCUS 42 条诊断切片', '', '外部作者人工复核并公开的 CIRCO 查询切片，全部与本地原始标注匹配。复用现有排名，不是第三个独立测试集，不是本组新增人工标注。以下沿用本项目官方 CIRCO AP 口径，不是原论文的全库 nDCG。', '', '| 配置 | mAP@5 | mAP@10 | mAP@25 | mAP@50 | 任一正例 R@1 |', '|---|---:|---:|---:|---:|---:|']
        for method, label in METHODS.items():
            name = 'direct_edit_pure' if method == 'edit_pure' else method
            values = diagnostic['groups']['all42']['methods'][name]
            lines.append('| '+label+' | '+' | '.join(number(values[m]) for m in ('mAP@5','mAP@10','mAP@25','mAP@50','any_positive_R@1'))+' |')
        lines += ['', '作者 solved 39 / unsolved 3 分组详见页面；3 条小组只作描述，不据此调参。', '', f'[查看诊断定义、来源与逐查询分数]({diagnostic["source"]})。', '']
    if summary.get('comparison_figure'):
        lines += ['## 结果图', '', f'![四配置结果对照]({summary["comparison_figure"]})', '']
    diagnostics = summary.get('posthoc_diagnostics') or {}
    if diagnostics.get('candidate_coverage') or diagnostics.get('reference_last'):
        lines += ['## 补充：事后 CPU 诊断', '', '这两项只读已有结果，不加入正式四配置，不改变本轮推理。完整表格和定义在页面的折叠区。', '']
        coverage = diagnostics.get('candidate_coverage')
        if coverage:
            for name, item in coverage['datasets'].items():
                scores = item['coverage_by_k']
                lines.append(f'- {name}：前10→前20已有答案覆盖率 {scores["10"]["coverage_percent"]:.2f}%→{scores["20"]["coverage_percent"]:.2f}%；是初检覆盖，不是扩大候选后重排的实测成绩。')
            lines += ['', f'[查看 K=10/20/50/100 覆盖及候选判断次数]({coverage["source"]})。更多候选可能增加误排，不能直接由覆盖预测最终效果。', '']
        reference = diagnostics.get('reference_last')
        if reference:
            metrics = reference['metrics']
            lines += [f'CIRCO mAP@10：LinCIR {metrics["lincir"]["mAP@10"]:.2f}% → 将已有参考图移到前10末位 {metrics["reference_last"]["mAP@10"]:.2f}%；冻结的旧提示 VLM 为 {metrics["direct_pure"]["mAP@10"]:.2f}%。VLM 高于这一事后简单弱对照，但不能做因果贡献百分比分解。', '', f'[查看参考图后移诊断]({reference["source"]})。', '']
    if summary.get('research_sources'):
        lines += ['## 后续文献与数据入口', '', *[f'- [{x["label"]}]({x["source"]})' for x in summary['research_sources']], '', '上述调研不改变本轮配置；验证结束后再决定接入。', '']
    lines += ['## 可复核依据', '', '- [frozen_plan.json](frozen_plan.json)：四个配置、图库、参考图协议与冻结边界。', '- [summary.json](summary.json)：逐方法来源、分项、覆盖与自动选择的事实案例。', '- `paired_statistics.json`：完整结果后的关联组配对描述区间和理想候选上限（若已生成）。', '', 'CIRCO 公开验证此前已被观察；不称全新盲测。新文献和数据仅完成访问调研；不改变本轮固定配置，也未下载或运行新方法。自动排序样例只描述指标事实；另列两套数据的AI视觉观察，供组员复核。', '', '刷新：`python -X utf8 experiments/cir_pilot/scripts/build_validation_report.py`。只读已有结果、CPU制作缩图，不启动模型。', '', f"生成时间：{summary['generated_at']}", '']
    return '\n'.join(lines)


def main():
    plan = read(OUT / 'frozen_plan.json', required=True)
    assert plan['top_k']==10
    datasets, raw = {}, {}
    for name in DATASETS:
        datasets[name], raw[name] = load_dataset(name, plan)
    resources = resource_usage(datasets)
    stats = read(OUT / 'paired_statistics.json')
    if stats:
        for dataset, item in datasets.items():
            s=stats.get('datasets',{}).get(dataset,{})
            if s.get('methods'):
                for method, values in s['methods'].items():
                    if method in item['methods']:
                        key=item['main_metric']
                        assert abs(values[key]['score_percent']-item['methods'][method][key])<1e-8
    prompt_comparison = load_prompt_comparison(datasets)
    macir_comparison = load_macir_prompt_comparison(datasets, raw)
    circus = load_circus_diagnostic(raw)
    posthoc = load_posthoc_diagnostics(raw)
    thumbnails=Thumbnails()
    try:
        cases=[case for dataset in DATASETS for case in select_cases(dataset,raw[dataset],thumbnails)]
        visual_review = load_visual_review(raw, thumbnails)
        macir_review = load_macir_visual_review(raw, thumbnails)
    finally:
        thumbnails.close()
    summary={'generated_at':datetime.now().astimezone().isoformat(timespec='seconds'), 'frozen_plan':plan,
             'datasets':datasets, 'conclusions':conclusions(datasets, prompt_comparison, macir_comparison), 'cases':cases,
             'paired_statistics':stats, 'circo_visual_review':visual_review, 'warnings':WARNINGS,
             'macir_visual_review':macir_review,
             'circo_prompt_comparison':prompt_comparison, 'circus42_diagnostic':circus,
             'macir_prompt_comparison':macir_comparison,
             'posthoc_diagnostics':posthoc,
             'resource_usage':resources,
             'research_sources':research_sources(),
             'comparison_figure':'validation_comparison.png' if (OUT/'validation_comparison.png').is_file() and all(x['all_four_complete'] for x in datasets.values()) else None,
             'case_selection':'For each direct prompt, one positive and one negative main-metric delta; prefer distinct queries and changed first image, then ascending query ID. No visual-correctness annotation.',
             'evaluation_boundary':'Only completed runs are scored. MA-CIR heldout and previously observed CIRCO public validation remain distinct; no retuning.'}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'resource_usage.json').write_text(json.dumps(resources,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (OUT/'index.html').write_text(render_html(summary),encoding='utf8')
    (OUT/'README.md').write_text(render_readme(summary),encoding='utf8')
    print(json.dumps({'methods':{k:list(v['methods']) for k,v in datasets.items()},'cases':len(cases),'warnings':WARNINGS},ensure_ascii=True))


if __name__=='__main__':
    main()
