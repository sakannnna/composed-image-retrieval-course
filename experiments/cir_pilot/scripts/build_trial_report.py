"""Build a local, dependency-free browser for the 2026-11-18 development trials.

Always compare the exact shared probe IDs. Incomplete VLM runs are shown as
pending, never mixed with complete 25-query metrics. Images remain in data/.
"""
import html
import json
import os
import statistics
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/方案试跑_20261118'
LABELS = {
    'lincir': 'LinCIR 原检索', 'searle_xl': 'SEARLE-XL',
    'image_only': '仅图像', 'text_only': '仅文字', 'equal_image_text': '等权图文',
    'score_lin_searle_a0p25': '分数融合 · Lin 25%',
    'score_lin_searle_a0p50': '分数融合 · Lin 50%',
    'score_lin_searle_a0p75': '分数融合 · Lin 75%',
    'rrf_lin_searle_a0p25': 'RRF · Lin 25%', 'rrf_lin_searle_a0p50': 'RRF · Lin 50%',
    'rrf_lin_searle_a0p75': 'RRF · Lin 75%',
    'image_text_a0p25': '图文融合 · 图像 25%', 'image_text_a0p75': '图文融合 · 图像 75%',
    'target_description': '目标描述 · 纯重排', 'soft_constraints': '软约束 · 纯重排',
    'direct': '直接核验 · 初始20%先验', 'structured': '原版分项核验',
    'structured-v2': '简化分项核验',
    'direct_semantic_only': '直接核验 · 纯 Yes/No 分数',
    'direct_prior0p20': '直接核验 · 原排名权重 20%',
    'direct_prior0p50': '直接核验 · 原排名权重 50%',
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def label(name):
    if '_mix' in name:
        signal, alpha = name.rsplit('_mix', 1)
        return ('目标描述' if signal == 'target_description' else '软约束') + f' · 核验权重 {float(alpha):.0%}'
    return LABELS.get(name, name)


def quantile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    index = (len(values)-1)*fraction
    lo = int(index)
    hi = min(lo+1, len(values)-1)
    return values[lo] + (values[hi]-values[lo])*(index-lo)


def metrics(rows, base):
    n = len(rows)
    if not n:
        return None
    return {'n': n, **{f'R@{k}': 100*sum(r.get('target_rank') is not None and r['target_rank'] <= k for r in rows)/n for k in (1,5,10)},
            'gained': sum(r.get('target_rank') == 1 and base[r['query_id']]['target_rank'] != 1 for r in rows),
            'lost': sum(r.get('target_rank') != 1 and base[r['query_id']]['target_rank'] == 1 for r in rows)}


def vlm_resources(folder, mode, summary, query_ids):
    record_dir = folder / mode / summary['config_hash'] / 'records'
    records = {}
    # Retain only the current configuration and shared query subset.
    for path in sorted(record_dir.glob('*.json'), key=lambda p: p.stat().st_mtime_ns):
        r = read(path)
        qid = r.get('query_id')
        candidate = r.get('candidate')
        allowed = candidate is None if mode == 'constraints' else candidate in summary['probe']['candidates'].get(str(qid), [])
        if qid in query_ids and allowed:
            records[(r['query_id'], r.get('candidate'))] = r
    rows = list(records.values())
    seconds = [r['seconds'] for r in rows if isinstance(r.get('seconds'), (float,int))]
    return {'record_count': len(rows), 'invalid_records': sum(r.get('status') != 'ok' for r in rows),
            'model_call_seconds_total': sum(seconds), 'model_call_seconds_median': statistics.median(seconds) if seconds else None,
            'model_call_seconds_p95': quantile(seconds, .95),
            'peak_allocated_MiB': max((r.get('peak_allocated_MiB', 0) for r in rows), default=0),
            'model_load_seconds_latest': summary.get('load_seconds'),
            'timing_scope': 'saved model-call timing only; excludes image loading/tokenization, CLIP retrieval and condition generation'}


def save_chart(summary):
    """Optional static scientific plot; never install plotting dependencies."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except ImportError:
        return None
    families = {f.name for f in font_manager.fontManager.ttflist}
    if 'Microsoft YaHei' in families:
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), facecolor='#f8f5ef')
    wanted = ['image_only', 'equal_image_text', 'lincir', 'searle_xl', 'rrf_lin_searle_a0p50', 'target_description_mix0.50',
              'soft_constraints_mix0.50', 'direct_semantic_only', 'direct', 'structured-v2']
    completed = {m['id']: m for m in summary['methods'] if m['complete']}
    left = [(completed[i]['label'], completed[i]['metrics']['R@1']) for i in wanted if i in completed]
    wanted_292 = ['image_only','text_only','equal_image_text','lincir','searle_xl','score_lin_searle_a0p50','rrf_lin_searle_a0p50']
    right = [(label(i), summary['development_292_metrics'][i]['overall']['R@1']) for i in wanted_292 if i in summary['development_292_metrics']]
    titles = ['固定25条开发查询 · 已完成方案', '完整292条开发查询 · 基础与等权融合']
    extension = summary.get('direct_extension_100', {})
    if extension.get('complete'):
        extended = {m['id']:m for m in extension['methods']}
        wanted_100 = ['image_only','equal_image_text','lincir','searle_xl','rrf_lin_searle_a0p50','direct_semantic_only','direct_prior0p20']
        left = [(extended[i]['label'],extended[i]['all100']['R@1']) for i in wanted_100]
        wanted_25 = ['lincir','direct_semantic_only','target_description','soft_constraints','soft_constraints_mix0.50','structured-v2']
        right = [(completed[i]['label'],completed[i]['metrics']['R@1']) for i in wanted_25 if i in completed]
        titles = ['100条开发查询 · 扩大样本确认', '25条开发查询 · 不同核验方案']
    axis_limit = max(50, max((value for _,value in left+right), default=0)+8)
    for ax, data, title in zip(axes, [left, right], titles):
        ax.set_facecolor('#f8f5ef')
        if not data:
            ax.text(.5,.5,'尚未完成',ha='center',va='center',transform=ax.transAxes)
            ax.set_axis_off()
            continue
        labs, values = zip(*data)
        bars = ax.barh(labs, values, color=['#152b38' if 'LinCIR' in x or 'SEARLE' in x else '#c25b32' for x in labs], height=.62)
        ax.invert_yaxis()
        ax.set_xlim(0, axis_limit)
        ax.set_xlabel('R@1 (%)')
        ax.set_title(title, loc='left', pad=18, fontsize=13, fontweight='bold')
        ax.grid(axis='x',alpha=.18)
        ax.set_axisbelow(True)
        for bar,value in zip(bars,values):
            ax.text(value+.5,bar.get_y()+bar.get_height()/2,f'{value:.1f}',va='center',fontsize=10)
        for side in ['top','right','left']:
            ax.spines[side].set_visible(False)
        ax.tick_params(axis='y',length=0)
    fig.suptitle('组合图像检索 · 开发试跑', x=.035, ha='left', fontsize=19, fontweight='bold', color='#152b38')
    footnote = ('100条包含右侧25条；两面板查询范围不同，不直接比较。均为开发探索，不代表正式测试或显著提升。'
                if extension.get('complete') else '两面板查询范围不同，不直接比较。未完成方案不作图；小样本探索不代表正式测试或显著提升。')
    fig.text(.035,.025,footnote,fontsize=10,color='#60717b')
    fig.tight_layout(rect=[.02,.07,.99,.92],w_pad=4)
    target=OUT/'comparison.png'
    fig.savefig(target,dpi=150,facecolor=fig.get_facecolor())
    plt.close(fig)
    return target.name


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / 'vlm/probe_manifest.json'
    assert manifest_path.exists(), 'Shared probe manifest is required'
    manifest = read(manifest_path)
    ids = manifest['query_ids']
    assert len(ids) == len(set(ids))
    split = read(ROOT / 'results/frozen_split.json')
    assert set(ids) <= set(split['development_ids']) and not set(ids)&set(split['heldout_ids'])
    all_base = {r['query_id']: r for r in read(ROOT / 'results/pilot/lincir_rankings.json')}
    base = {qid: all_base[qid] for qid in ids}
    methods, rankings = [], {}
    notes_path = OUT / 'trial_notes.json'
    trial_notes = read(notes_path) if notes_path.exists() else {}

    def add(name, rows, source, complete=True, extra=None):
        lookup = {r['query_id']: r for r in rows}
        chosen = [lookup[q] for q in ids if q in lookup]
        complete = complete and len(chosen) == len(ids)
        methods.append({'id': name, 'label': label(name), 'source': source, 'complete': complete,
                        'n_completed': len(chosen), 'metrics': metrics(chosen, base) if complete else None,
                        **(extra or {})})
        rankings[name] = {str(r['query_id']): {
            'target_rank': r.get('target_rank'), 'query_fallback': r.get('query_fallback', False),
            'top5': (r.get('top_k') or r.get('top100') or [])[:5],
        } for r in chosen}

    # Replay/score fusion can change the candidate set; visually separate its scope.
    fusion_folder = OUT / 'fusion'
    if (fusion_folder / 'metrics.json').exists():
        fusion_metrics = read(fusion_folder / 'metrics.json')
        for name in fusion_metrics:
            path = fusion_folder / f'{name}_rankings.json'
            if path.exists():
                add(name, read(path), '基础与融合', extra={'candidate_scope': 'full gallery or two-method top100 union', 'resources': None})
    else:
        fusion_metrics = {}
        add('lincir', list(base.values()), '基础与融合')

    soft_folder = OUT / 'soft_constraints'
    if (soft_folder / 'metrics.json').exists():
        soft_metrics = read(soft_folder / 'metrics.json')
        soft_run = read(soft_folder / 'run.json')
        for name in soft_metrics:
            if name == 'lincir':
                continue
            path = soft_folder / f'{name}_rankings.json'
            add(name, read(path), '固定 top10 轻量重排', extra={
                'candidate_scope': 'fixed LinCIR top10',
                'resources': {'device': soft_run.get('device', 'CPU'), 'shared_clip_text_encoding_seconds': soft_run.get('text_encoding_seconds'),
                              'shared_run_wall_seconds': soft_run.get('wall_seconds'),
                              'timing_scope': 'shared across all soft variants; excludes VLM condition generation'},
            })
    else:
        add('soft_constraints', [], '固定 top10 轻量重排', complete=False)

    for mode in ('direct', 'structured', 'structured-v2'):
        path = OUT / 'vlm' / f'{mode}_latest_summary.json'
        note = trial_notes.get('modes', {}).get(mode, {})
        stopped = note.get('state') == 'stopped'
        if path.exists():
            source = read(path)
            assert source['probe']['query_ids'] == ids and source['probe']['top_k'] == manifest['top_k'], 'VLM manifest mismatch'
            ev = source.get('evaluation', {})
            rows = ev.get('rows', [])
            add(mode, rows, '固定 top10 视觉核验', complete=not stopped, extra={
                'resources': vlm_resources(OUT / 'vlm', mode, source, ids),
                'candidate_scope': 'fixed LinCIR top10', 'scoring': ev.get('scoring'),
                'query_fallbacks': ev.get('overall', {}).get('query_fallbacks'),
                'config_hash': source['config_hash'],
                'stopped': stopped, 'state_reason': note.get('reason', ''),
            })
        elif mode != 'structured-v2' or note:
            add(mode, [], '固定 top10 视觉核验', complete=False)

    direct_ablation = {}
    ablation_folder = OUT / 'direct_ablation'
    if (ablation_folder / 'metrics.json').exists():
        direct_ablation = read(ablation_folder / 'run.json')
        assert direct_ablation['query_ids'] == ids, 'Direct replay manifest mismatch'
        for name in read(ablation_folder / 'metrics.json'):
            add(name, read(ablation_folder / f'{name}_rankings.json'), '固定 top10 · 直接核验评分消融', extra={
                'candidate_scope': 'fixed LinCIR top10', 'posthoc': True,
                'resources': {'new_model_calls': 0, 'shared_inference_method': 'direct'},
            })

    condition_path = OUT / 'vlm/constraints_latest.json'
    constraints = read(condition_path) if condition_path.exists() else {}
    conditions = {str(q): {'status': constraints.get(str(q), {}).get('status', 'pending'),
                           'parsed': constraints.get(str(q), {}).get('parsed'),
                           'error': constraints.get(str(q), {}).get('error')}
                  for q in ids}
    conditions_summary_path = OUT / 'vlm/constraints_latest_summary.json'
    conditions_resources = vlm_resources(OUT / 'vlm', 'constraints', read(conditions_summary_path), ids) if conditions_summary_path.exists() else None
    dataset = Path(read(ROOT / 'results/data_audit.json')['dataset_root']) / 'images'
    image_relative = os.path.relpath(dataset, OUT).replace('\\', '/')
    query_data = {str(q): {k: v for k,v in base[q].items() if k != 'top100'} for q in ids}
    development_path = ROOT / 'results/development/metrics.json'
    development_metrics = read(development_path) if development_path.exists() else {}
    development_fusion_path = OUT / 'fusion_development/metrics.json'
    development_fusion = read(development_fusion_path) if development_fusion_path.exists() else {}
    if development_fusion:
        dev_run = read(OUT / 'fusion_development/run.json')
        assert set(dev_run['query_ids']) == set(split['development_ids']), '292 fusion must use exactly the frozen development set'
        for name, values in development_fusion.items():
            assert values['overall']['n'] == len(split['development_ids'])
            if name in development_metrics:
                for metric_name in ('R@1','R@5','R@10'):
                    assert abs(values['overall'][metric_name] - development_metrics[name]['overall'][metric_name]) < 1e-8, 'Baseline replay mismatch'
            development_metrics[name] = values
    # The extension includes the original 25. Its disjoint 75 are a development
    # confirmation subset, not an independent test set or a second tuning pool.
    extension = {'complete': False, 'n_completed': 0, 'n_expected': 100, 'methods': []}
    extension_folder = OUT / 'vlm100'
    extension_source_path = extension_folder / 'direct_latest_summary.json'
    if extension_source_path.exists():
        ext_source = read(extension_source_path)
        ext_manifest = read(extension_folder / 'probe_manifest.json')
        ext_ids = ext_manifest['query_ids']
        assert ext_source['probe'] == ext_manifest
        assert set(ids) <= set(ext_ids) <= set(split['development_ids'])
        assert len(ext_ids) == 100 and len(set(ext_ids)) == 100
        ext_rows = ext_source.get('evaluation', {}).get('rows', [])
        extension.update(n_completed=len(ext_rows), resources=vlm_resources(extension_folder, 'direct', ext_source, ext_ids))
        ext_ablation = extension_folder / 'score_ablation'
        if (ext_ablation / 'metrics.json').exists():
            ext_run = read(ext_ablation / 'run.json')
            assert ext_run['query_ids'] == ext_ids
            assert set(r['query_id'] for r in ext_rows) == set(ext_ids)
            extra_ids = set(ext_ids) - set(ids)
            ext_base = {q:all_base[q] for q in ext_ids}
            sources = [(name, fusion_folder/f'{name}_rankings.json') for name in ('image_only','equal_image_text','lincir','searle_xl','rrf_lin_searle_a0p50')]
            sources += [(name, ext_ablation/f'{name}_rankings.json') for name in read(ext_ablation/'metrics.json')]
            for name, path in sources:
                lookup = {r['query_id']:r for r in read(path)}
                rows = [lookup[q] for q in ext_ids]
                extension['methods'].append({'id':name,'label':label(name),
                    'all100':metrics(rows,ext_base),
                    'additional75':metrics([r for r in rows if r['query_id'] in extra_ids],ext_base)})
            extension.update(complete=True, ablation=ext_run, additional_ids=sorted(extra_ids))

    by_method = {m['id']:m for m in methods}
    conclusions = ['R@1 表示“返回的第一张图就是数据集指定目标”的比例；其余候选即使未命中，也不一定完全不合语义。']
    if extension['complete']:
        by_ext = {m['id']:m for m in extension['methods']}
        pure, lin = by_ext['direct_semantic_only'], by_ext['lincir']
        conclusions.append(f"扩到100条开发查询后，纯 Yes/No 核验的第一名命中 {round(pure['all100']['R@1'])}/100，原 LinCIR 为 {round(lin['all100']['R@1'])}/100；其中把 {pure['all100']['gained']} 条改对、{pure['all100']['lost']} 条改错。新增75条上分别命中 {round(pure['additional75']['R@1']*.75)}/75 和 {round(lin['additional75']['R@1']*.75)}/75。100条包含最初25条，新增75条也属于开发集，这还不是正式测试结论。")
    elif by_method.get('direct_semantic_only',{}).get('complete'):
        pure, lin = by_method['direct_semantic_only']['metrics'], by_method['lincir']['metrics']
        prior = by_method['direct_prior0p20']['metrics']
        conclusions.append(f"先看25条：纯 Yes/No 核验第一名命中 {round(pure['R@1']*len(ids)/100)}/{len(ids)}，原 LinCIR 为 {round(lin['R@1']*len(ids)/100)}/{len(ids)}；但加入20%原排名先验只命中 {round(prior['R@1']*len(ids)/100)}/{len(ids)}。这说明当前融合配方会影响结论，不能把某个配方退化直接说成视觉模型无效。纯分数方案是看到结果后做的开发消融，需扩大样本确认。")
        if by_method.get('image_only',{}).get('complete'):
            image_control=by_method['image_only']['metrics']
            conclusions.append(f"同样25条上，仅图像检索也命中 {round(image_control['R@1']*len(ids)/100)}/{len(ids)}。因此这批样本还不能说明视觉核验比简单方法更好，应以扩大样本后的对照决定后续投入。")
    if development_metrics:
        lin, rrf = development_metrics.get('lincir'), development_metrics.get('rrf_lin_searle_a0p50')
        if lin and rrf:
            conclusions.append(f"便宜融合在292条完整开发查询上已有可复查收益：等权 RRF 的 R@1 为 {rrf['overall']['R@1']:.1f}%，原 LinCIR 为 {lin['overall']['R@1']:.1f}%。这是可用的低成本对照，权重仍是开发探索结果。")
    if by_method.get('structured-v2',{}).get('complete'):
        m=by_method['structured-v2']; v=m['metrics']
        conclusions.append(f"简化分项核验已完成25条，R@1={v['R@1']:.1f}%，其中 {m.get('query_fallbacks',0)} 条回退原排名。成功输出结构化答案只证明格式可运行，是否有效仍以命中、改善和退化共同判断。")
    conclusions.append('当前最有价值的工作不是再加更多模型名字，而是查清哪些修改条件能被核验、哪些会被误判，以及分数与原排名怎样组合才稳定。软约束与分项核验保留为对照和失败分析。')
    summary = {
        'scope': 'exploratory MA-CIR development probe; no heldout evaluation or significance claims',
        'manifest': manifest, 'methods': methods,
        'fusion_100_query_metrics': fusion_metrics,
        'development_292_metrics': development_metrics,
        'development_292_fusion_included': bool(development_fusion),
        'condition_generation_resources': conditions_resources,
        'conditions_ready': sum(c['status'] == 'ok' for c in conditions.values()),
        'conditions_seen': sum(c['status'] != 'pending' for c in conditions.values()),
        'image_relative_base': image_relative,
        'notes': ['Main comparison always uses precisely the shared probe IDs.',
                  'Incomplete VLM metrics are withheld; partial cases may be inspected.',
                  'Fusion is full-gallery or candidate-union; VLM/soft changes only fixed LinCIR top10.',
                  'SoFT-inspired method, not exact paper reproduction. Model judgments are not ground truth.',
                  'Only the designated benchmark target is highlighted; other images may still be semantically reasonable.',
                  'Kernel/model timing does not equal end-to-end latency. Shared preprocessing and generation costs are separate.'],
        'trial_notes': trial_notes,
        'direct_score_ablation': direct_ablation,
        'direct_extension_100': extension,
        'conclusions': conclusions,
        'case_review_file': 'case_review.json' if (OUT/'case_review.json').exists() else None,
        'case_comparison_image': 'case_comparison.png' if (OUT/'case_comparison.png').exists() else None,
        'case_review_preview': [{'query_id':c['query_id'],'title':c.get('display_title',''),
                                'line':c.get('presentation_line','')} for c in
                               (read(OUT/'case_review.json').get('cases',[]) if (OUT/'case_review.json').exists() else [])],
        'structured_score_ablation_file': 'vlm/structured_score_ablation.json' if (OUT/'vlm/structured_score_ablation.json').exists() else None,
    }
    summary['comparison_chart'] = save_chart(summary)
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    payload = {'summary': summary, 'queries': query_data, 'rankings': rankings, 'conditions': conditions}
    json_payload = json.dumps(payload, ensure_ascii=False).replace('</', '<\\/')
    page = TEMPLATE.replace('__PAYLOAD__', json_payload)
    (OUT / 'index.html').write_text(page, encoding='utf-8')
    lines = ['# 方案试跑 · 2026-11-18', '', *[part for text in conclusions for part in (text,'')],
             f'统一比较：MA-CIR 固定 {len(ids)} 条开发查询。候选由 LinCIR 完整图库检索得到，视觉核验和软约束只重排前 {manifest["top_k"]} 名。未运行正式留出评价。', '',
             '[打开结果浏览页](index.html)', '', '| 方法 | R@1 | R@5 | R@10 | 改善/退化 |', '|---|---:|---:|---:|---:|']
    for m in methods:
        v = m['metrics']
        if v:
            lines.append(f"| {m['label']} | {v['R@1']:.1f} | {v['R@5']:.1f} | {v['R@10']:.1f} | {v['gained']}/{v['lost']} |")
        else:
            state = '已停止：格式失败' if m.get('stopped') else '未完成'
            lines.append(f"| {m['label']} | {state} {m['n_completed']}/{len(ids)} | — | — | — |")
    lines += ['', '上表不混用100条融合成绩。完整100条融合开发结果单列在 fusion/README.md 和 summary.json。',
              '这是小样本开发探索，混合权重也在开发数据查看，不作为泛化或显著提升证据。VLM解释是模型判断，目标标签只用于评分。',
              '浏览页直接引用已有原图，不复制数据。模型记录的计时不包含完整端到端过程；条件生成和CLIP编码成本单列。',
              '后续结果写入后重新运行 scripts/build_trial_report.py 即可更新页面。']
    if summary['structured_score_ablation_file']:
        lines += ['', '另保存了[分项核验的25条评分消融](vlm/structured_score_ablation.json)：原排名权重0/0.2/0.5的R@1分别为24%/24%/28%。这是复用同一批预测的事后开发探索，不把最高值挑进主结论，也未在新增75条上确认。']
    if extension['complete']:
        lines += ['', '## 直接核验扩到100条（包含原25条）', '',
                  '新增75条与最初25条不重叠，但仍属于开发集；不是独立测试。三个先验权重固定为0、0.2、0.5，共用同一批VLM评分，不增加模型调用。', '',
                  '| 方法 | 第一名命中/100 | R@5 | R@10 | 新增75条第一名命中 |', '|---|---:|---:|---:|---:|']
        for m in extension['methods']:
            v=m['all100']; a=m['additional75']
            lines.append(f"| {m['label']} | {round(v['R@1'])}/100 | {v['R@5']:.1f} | {v['R@10']:.1f} | {round(a['R@1']*.75)}/75 |")
    if development_metrics:
        lines += ['', '## 完整开发基线与融合（292条，单独口径）', '',
                  '| 方法 | n | R@1 | R@5 | R@10 | 添加R@1 | 删除R@1 | 替换R@1 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for name, m in development_metrics.items():
            o=m['overall']; c=m.get('condition_type', {})
            lines.append(f"| {label(name)} | {o['n']} | {o['R@1']:.1f} | {o['R@5']:.1f} | {o['R@10']:.1f} | "
                         + ' | '.join(f"{c[t]['R@1']:.1f} (n={c[t]['n']})" if t in c else '—' for t in ('add','remove','replace')) + ' |')
    (OUT / 'README.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    # Local path correctness is a functional requirement for the offline page.
    assert all((dataset / q['reference_image']).exists() for q in query_data.values())
    for per_query in rankings.values():
        assert all((dataset / candidate['image']).exists() for row in per_query.values() for candidate in row['top5'])
    print(json.dumps({'page': str(OUT / 'index.html'), 'queries': len(ids),
                      'complete_methods': [m['id'] for m in methods if m['complete']],
                      'pending_methods': [m['id'] for m in methods if not m['complete']]}, ensure_ascii=True))


TEMPLATE = r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>组合图像检索 · 方案试跑</title>
<style>
:root{--bg:#f8f5ef;--ink:#152b38;--muted:#60717b;--accent:#c25b32;--line:#dedbd3;--ok:#216d54}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 "Microsoft YaHei",sans-serif}header{background:var(--ink);color:white;padding:40px max(24px,calc((100vw - 1220px)/2))}header p{color:#bac7cc;margin-bottom:0}h1{font-size:34px;line-height:1.25;margin:8px 0}h2{font-size:24px;margin:28px 0 12px}main{max-width:1268px;margin:0 auto;padding:10px 24px 60px}.eyebrow{color:#ddaa8e;font-size:13px;letter-spacing:2px}.note{border-left:4px solid var(--accent);padding:10px 16px;background:#eee9df;color:#485861;margin:20px 0}.stats{display:flex;flex-wrap:wrap;gap:16px;margin:24px 0}.stat{flex:1;min-width:210px;background:white;border:1px solid var(--line);padding:16px 20px;border-radius:10px}.stat strong{display:block;font-size:28px;color:var(--accent)}.muted{color:var(--muted);font-size:14px}.scroll{overflow:auto;background:white;border-radius:10px;border:1px solid var(--line)}table{border-collapse:collapse;width:100%;min-width:770px;font-size:14px}th{background:var(--ink);color:white;text-align:left}td,th{padding:11px 13px;border-bottom:1px solid #eee}tr.group td{background:#eee9df;font-weight:bold}tr.base{background:#faf1e9}td.num{font-variant-numeric:tabular-nums}.pending{color:var(--muted)}select,button{font:inherit;padding:8px 12px;border:1px solid #c7cbc9;border-radius:6px;background:white;color:var(--ink)}button{cursor:pointer}button:hover{border-color:var(--accent)}.controls{display:flex;align-items:center;flex-wrap:wrap;gap:12px;margin:16px 0}.query{display:grid;grid-template-columns:230px 1fr;gap:24px;background:white;padding:20px;border-radius:10px;border:1px solid var(--line)}.ref{width:100%;height:200px;object-fit:contain;background:#f3f3f0}.instruction{font-size:22px;font-weight:bold;line-height:1.5;margin:8px 0 14px}.conditions{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.condition{padding:10px 12px;border-radius:8px;background:#f5f2ec;font-size:14px}.condition strong{color:var(--accent)}.condition ul{padding-left:18px;margin:6px 0}.method-picks{display:flex;gap:14px;flex-wrap:wrap;margin:16px 0;font-size:14px}.results-row{margin-top:22px}.results-row h3{font-size:17px;margin:8px 0}.cards{display:grid;grid-template-columns:repeat(5,minmax(150px,1fr));gap:12px;overflow-x:auto}.card{border:1px solid var(--line);border-radius:8px;background:white;overflow:hidden;min-width:150px}.card.target{border:2px solid var(--ok)}.card img{width:100%;height:165px;object-fit:contain;background:#f0efec;display:block}.card .caption{padding:7px 10px;font-size:12px;line-height:1.5}.tag{display:inline-block;padding:1px 6px;border-radius:4px;background:#e5f1e9;color:var(--ok)}.resource{font-size:13px}details{margin-top:20px}summary{cursor:pointer;font-weight:bold}a{color:var(--accent)}.footer{margin-top:32px;color:var(--muted);font-size:13px}@media(max-width:700px){h1{font-size:28px}.query{grid-template-columns:1fr}.ref{max-width:260px}.conditions{grid-template-columns:1fr}.cards{grid-template-columns:repeat(5,180px)}}
</style></head><body><header><div class="eyebrow">COMPOSED IMAGE RETRIEVAL / DEVELOPMENT TRIAL</div><h1>相似候选，能否排得更准确？</h1><p>2026-11-18 · MA-CIR 方案试跑 · 已有检索、轻量约束与视觉核验</p></header><main>
<div class="note">这是固定开发样本上的探索结果，不是正式测试成绩。各方案在同一批查询上比较；未完成方案不混入完整指标。模型生成的条件和判断不代表真实标注。</div>
<h2>先看结论</h2><div id="conclusions"></div>
<div id="case-overview"></div>
<div id="trial-notes"></div>
<div class="stats" id="stats"></div><h2>同一批查询上的结果</h2><p class="muted">基础与融合可能改变候选集合；轻量重排和视觉核验固定使用 LinCIR 前 10 名，因此 R@10 不应凭重排提高。改善／退化以 LinCIR 的第一名是否命中为准。</p><div class="scroll"><table><thead><tr><th>方法</th><th>查询数</th><th>R@1</th><th>R@5</th><th>R@10</th><th>改善／退化</th><th>状态</th></tr></thead><tbody id="metric-body"></tbody></table></div>
<details><summary>其他权重与单模态对照（同一批25条）</summary><div class="scroll"><table><thead><tr><th>方法</th><th>查询数</th><th>R@1</th><th>R@5</th><th>R@10</th><th>改善／退化</th><th>状态</th></tr></thead><tbody id="extra-metric-body"></tbody></table></div></details>
<details><summary>查看 100 条开发查询上的便宜融合结果</summary><p class="muted">与上面的固定小样本表分开，权重搜索只发生在开发数据。</p><div class="scroll"><table><thead><tr><th>配置</th><th>查询数</th><th>R@1</th><th>R@5</th><th>R@10</th></tr></thead><tbody id="full-body"></tbody></table></div></details>
<div class="note" id="ablation-note"></div>
<p class="muted" id="structured-ablation-note"></p>
<h2>直接核验扩大到 100 条</h2><p class="muted">100 条包含最初 25 条。右侧单列新增 75 条，它们没有参与最初 25 条消融，但仍是开发确认，不是独立测试。三个先验权重固定为 0、0.2、0.5，共用已保存的模型分数。</p><div class="scroll"><table><thead><tr><th>方法</th><th>第一名命中</th><th>R@5</th><th>R@10</th><th>改善／退化</th><th>新增75条第一名命中</th></tr></thead><tbody id="extension-body"></tbody></table></div>
<h2>完整开发集基线与融合 · 292 条</h2><p class="muted">这是更大的开发范围，不与上面 25 条核验结果直接比较。融合权重是在开发集上探索，类型列为该类型的 R@1，括号内是样本数。</p><div class="scroll"><table><thead><tr><th>方法</th><th>n</th><th>R@1</th><th>R@5</th><th>R@10</th><th>添加 R@1</th><th>删除 R@1</th><th>替换 R@1</th></tr></thead><tbody id="development-body"></tbody></table></div>
<h2>查看具体查询</h2><div class="controls"><button id="prev">上一条</button><select id="query-select"></select><button id="next">下一条</button><span class="muted" id="counter"></span></div><div id="query" class="query"></div><div class="method-picks" id="picks"></div><div id="results"></div>
<h2>资源与完成状态</h2><div id="resources" class="resource"></div><p class="muted">VLM 计时来自保存的模型调用记录，尚不包含图片加载、预处理和完整检索流程。软约束配置共享 CLIP 文本编码，条件生成另计；这些值不能直接当作端到端时延。</p>
<div class="footer">原始统计：<a href="summary.json">summary.json</a> · <a href="README.md">本轮说明</a>。图片区分“数据集指定目标”与“其他候选”，其他候选不自动判为语义错误。页面引用本地原图，不依赖网络。</div></main>
<script>const D=__PAYLOAD__;
const $=id=>document.getElementById(id),esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const S=D.summary,ids=S.manifest.query_ids,fmt=v=>typeof v==='number'?v.toFixed(1):'—';const image=name=>S.image_relative_base+'/'+encodeURIComponent(name);
$('conclusions').innerHTML=S.conclusions.map(t=>`<p>${esc(t)}</p>`).join('');
if(S.case_comparison_image){$('case-overview').innerHTML=`<details><summary>查看有代表性的改善与退化案例</summary><p class="muted">案例来自开发集的事后分析，用于理解机制，不代表总体效果。图片与文字观察不能替代完整指标。</p><a href="${esc(S.case_comparison_image)}"><img src="${esc(S.case_comparison_image)}" alt="开发查询的改善与退化案例对照" style="width:100%;height:auto;border:1px solid var(--line);border-radius:8px"></a>${(S.case_review_preview||[]).map(c=>`<p><strong>${esc(c.title)}：</strong>${esc(c.line)}</p>`).join('')}${S.case_review_file?`<p><a href="${esc(S.case_review_file)}">阅读逐案例记录</a></p>`:''}</details>`;}
$('stats').innerHTML=`<div class="stat"><strong>${ids.length} 条</strong>固定开发查询</div><div class="stat"><strong>${S.manifest.top_k} 张</strong>每查询核验候选</div><div class="stat"><strong>${S.conditions_ready} / ${ids.length}</strong>已成功生成查询条件</div>`;
const core=new Set(['image_only','equal_image_text','lincir','searle_xl','rrf_lin_searle_a0p50','target_description','soft_constraints','soft_constraints_mix0.50','direct','structured','structured-v2','direct_semantic_only','direct_prior0p50']);const groups={};for(const m of S.methods){const destination=core.has(m.id)?'metric-body':'extra-metric-body';if(groups[destination]!==m.source){groups[destination]=m.source;$(destination).insertAdjacentHTML('beforeend',`<tr class="group"><td colspan="7">${esc(m.source)}</td></tr>`)}const v=m.metrics,state=m.stopped?'已停止：格式失败':m.complete?`${m.posthoc?'开发评分消融':'已完成'}${typeof m.query_fallbacks==='number'?` · 回退 ${m.query_fallbacks} 条`:''}`:'未完成，不报告总指标';$(destination).insertAdjacentHTML('beforeend',`<tr class="${m.id==='lincir'?'base':''}"><td>${esc(m.label)}</td><td>${m.n_completed}/${ids.length}</td><td class="num">${v?fmt(v['R@1']):'—'}</td><td class="num">${v?fmt(v['R@5']):'—'}</td><td class="num">${v?fmt(v['R@10']):'—'}</td><td>${v?`${v.gained} / ${v.lost}`:'—'}</td><td class="pending">${esc(state)}</td></tr>`)}
for(const [id,note]of Object.entries(S.trial_notes?.modes||{})){if(note.reason){const name=S.methods.find(m=>m.id===id)?.label||id;$('trial-notes').insertAdjacentHTML('beforeend',`<div class="note"><strong>${esc(name)}：</strong>${esc(note.reason)}</div>`)}}
const ab=S.direct_score_ablation;if(ab&&Object.keys(ab).length){$('ablation-note').textContent=`直接核验的三个权重共用同一批模型分数，重放不增加推理调用；但模型推理本身仍有成本。这是事后开发消融，不是新算法或独立验证。20%原排名先验改变了 ${(ab.changed_winners_at_prior0p2||[]).length} 条的第一名：丢掉 ${ab.semantic_target_lost_by_prior0p2} 条纯分数命中，挽回 ${ab.semantic_miss_rescued_by_prior0p2} 条。语义优势与排名先验的尺度可能不匹配，具体差值见原始统计。`;}else{$('ablation-note').hidden=true;}
if(S.structured_score_ablation_file){$('structured-ablation-note').innerHTML=`另存 <a href="${esc(S.structured_score_ablation_file)}">分项核验的25条评分消融</a>：原排名权重0/0.2/0.5的R@1为24%/24%/28%。同样属于事后开发探索，未在新增75条确认，不以最高值替换主表。`;}
const ex=S.direct_extension_100;if(ex?.complete){for(const m of ex.methods){const v=m.all100,a=m.additional75;$('extension-body').insertAdjacentHTML('beforeend',`<tr><td>${esc(m.label)}</td><td>${Math.round(v['R@1'])}/100</td><td>${fmt(v['R@5'])}</td><td>${fmt(v['R@10'])}</td><td>${v.gained} / ${v.lost}</td><td>${Math.round(a['R@1']*.75)}/75 (${fmt(a['R@1'])}%)</td></tr>`);}}else{$('extension-body').innerHTML=`<tr><td colspan="6">尚未完成（已完成 ${ex?.n_completed||0}/100 条）；不显示部分样本总指标。</td></tr>`;}
for(const [id,m]of Object.entries(S.fusion_100_query_metrics)){const v=m.overall;$('full-body').insertAdjacentHTML('beforeend',`<tr><td>${esc(S.methods.find(x=>x.id===id)?.label||id)}</td><td>${v.n}</td><td>${fmt(v['R@1'])}</td><td>${fmt(v['R@5'])}</td><td>${fmt(v['R@10'])}</td></tr>`)}
for(const [id,m]of Object.entries(S.development_292_metrics||{})){const v=m.overall,c=m.condition_type||{};$('development-body').insertAdjacentHTML('beforeend',`<tr><td>${esc(S.methods.find(x=>x.id===id)?.label||id)}</td><td>${v.n}</td><td>${fmt(v['R@1'])}</td><td>${fmt(v['R@5'])}</td><td>${fmt(v['R@10'])}</td>${['add','remove','replace'].map(t=>`<td>${c[t]?`${fmt(c[t]['R@1'])} (${c[t].n})`:'—'}</td>`).join('')}</tr>`)}if(!Object.keys(S.development_292_metrics||{}).length)$('development-body').innerHTML='<tr><td colspan="8">尚未完成</td></tr>';
ids.forEach((id,i)=>{const q=D.queries[id],o=document.createElement('option');o.value=id;o.textContent=`${i+1}. 查询 ${id} · ${q.condition_type} · 原目标排名 ${q.target_rank}`;$('query-select').appendChild(o)});
const defaults=new Set(['lincir','direct_semantic_only','direct','structured-v2','soft_constraints','soft_constraints_mix0.50','target_description_mix0.50']);for(const m of S.methods){if(!D.rankings[m.id]||!Object.keys(D.rankings[m.id]).length)continue;const l=document.createElement('label'),c=document.createElement('input');c.type='checkbox';c.value=m.id;c.checked=defaults.has(m.id)&&!m.stopped;c.onchange=render;l.append(c,document.createTextNode(' '+m.label+(m.stopped?'（已停止）':'')));$('picks').appendChild(l)}
function render(){const id=$('query-select').value,q=D.queries[id],cond=D.conditions[id],p=cond?.parsed;$('counter').textContent=`${ids.indexOf(Number(id))+1} / ${ids.length}`;const blocks=[['required','应满足'],['forbidden','不应出现'],['preserve','应保留']].map(([k,t])=>`<div class="condition"><strong>${t}</strong><ul>${p?.[k]?.length?p[k].map(x=>`<li>${esc(x)}</li>`).join(''):'<li>无明确条件／尚未生成</li>'}</ul></div>`).join('');$('query').innerHTML=`<div><img class="ref" src="${image(q.reference_image)}" alt="参考图"><div class="muted">参考图 · ${esc(q.condition_type)} / ${esc(q.composition_type)}</div></div><div><div class="instruction">${esc(q.relative_caption)}</div><div class="muted">模型生成的目标描述：${esc(p?.target_description||'尚未生成有效描述')}</div><div class="conditions">${blocks}</div></div>`;$('results').innerHTML='';for(const input of $('picks').querySelectorAll('input:checked')){const m=S.methods.find(x=>x.id===input.value),r=D.rankings[m.id]?.[id];if(!r){$('results').insertAdjacentHTML('beforeend',`<div class="results-row"><h3>${esc(m.label)}</h3><p class="pending">本查询尚未完成。</p></div>`);continue}const cards=r.top5.map((c,i)=>`<div class="card ${c.image===q.target_image?'target':''}"><img src="${image(c.image)}" loading="lazy" alt="候选 ${i+1}"><div class="caption">第 ${i+1} 名 ${c.image===q.target_image?'<span class="tag">数据集指定目标</span>':'其他候选'}${c.original_rank?`<br>原排名 ${c.original_rank}`:''}${typeof c.semantic_score==='number'?`<br>模型分项/整体分 ${c.semantic_score.toFixed(3)}`:''}</div></div>`).join('');$('results').insertAdjacentHTML('beforeend',`<div class="results-row"><h3>${esc(m.label)} <span class="muted">指定目标名次 ${r.target_rank??'候选外'}${r.query_fallback?' · 本查询回退原排名，未获得有效核验排序':''}</span></h3><div class="cards">${cards}</div></div>`)}}
$('query-select').onchange=render;function move(d){const s=$('query-select');s.selectedIndex=(s.selectedIndex+d+ids.length)%ids.length;render()}$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);render();
let resourceHtml='<ul>';if(S.condition_generation_resources){const r=S.condition_generation_resources;resourceHtml+=`<li>条件生成：${r.record_count} 次已保存调用，模型计算合计 ${fmt(r.model_call_seconds_total)} 秒，峰值张量显存 ${fmt(r.peak_allocated_MiB)} MiB。</li>`}for(const id of ['direct','structured','structured-v2']){const m=S.methods.find(x=>x.id===id),r=m?.resources;resourceHtml+=`<li>${esc(m?.label||id)}：${r?`${r.record_count} 次已保存调用，失败 ${r.invalid_records} 次；模型计算合计 ${fmt(r.model_call_seconds_total)} 秒，单次中位 ${fmt(r.model_call_seconds_median)} 秒，P95 ${fmt(r.model_call_seconds_p95)} 秒，峰值张量显存 ${fmt(r.peak_allocated_MiB)} MiB。`:'尚无运行记录。'}</li>`}const soft=S.methods.find(x=>x.source==='固定 top10 轻量重排'&&x.resources);if(soft){resourceHtml+=`<li>轻量重排：各配置共用 CPU CLIP 文本编码，编码 ${fmt(soft.resources.shared_clip_text_encoding_seconds)} 秒，本批脚本总计 ${fmt(soft.resources.shared_run_wall_seconds)} 秒，不含条件生成。</li>`}if(ex?.resources){const r=ex.resources;resourceHtml+=`<li>100条直接核验：${r.record_count} 次已保存调用，模型计算合计 ${fmt(r.model_call_seconds_total)} 秒，峰值张量显存 ${fmt(r.peak_allocated_MiB)} MiB；其中包含原25条的缓存，不能与25条合计相加。</li>`;}if(ab&&Object.keys(ab).length){resourceHtml+='<li>直接核验评分消融：复用同一批推理分数，额外模型调用为0；不是整体方法成本为0。</li>';}
$('resources').innerHTML=resourceHtml+'</ul>';
</script></body></html>'''


if __name__ == '__main__':
    main()
