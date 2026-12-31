"""Small CPU-only fusion sweep on the existing 100 MA-CIR development queries.

This is exploratory development-set selection, not held-out evaluation. No
model weights are loaded, no image features recomputed, and no GPU is used.
"""
import argparse
import collections
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/pilot'
OUT = ROOT / 'results/方案试跑_20261118/fusion'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def metric(rows):
    return {'n': len(rows), **{f'R@{k}': 100 * sum(
        r['target_rank'] is not None and r['target_rank'] <= k for r in rows
    ) / len(rows) for k in (1, 5, 10, 50, 100)}}


def evaluate(rows, base):
    result = {'overall': metric(rows)}
    for field in ('condition_type', 'composition_type'):
        result[field] = {value: metric([r for r in rows if r[field] == value])
                         for value in sorted({r[field] for r in rows})}
    gained, lost, changed = [], [], []
    for row, original in zip(rows, base):
        assert row['query_id'] == original['query_id']
        if row['target_rank'] == 1 and original['target_rank'] != 1:
            gained.append(row['query_id'])
        if row['target_rank'] != 1 and original['target_rank'] == 1:
            lost.append(row['query_id'])
        if row['top100'][0]['image'] != original['top100'][0]['image']:
            changed.append(row['query_id'])
    result['vs_lincir'] = {'gained_top1_ids': gained, 'lost_top1_ids': lost,
                           'gained_top1_n': len(gained), 'lost_top1_n': len(lost),
                           'changed_top1_n': len(changed), 'changed_top1_ids': changed}
    return result


def full_rank(scores, names, queries):
    lookup = {name: i for i, name in enumerate(names)}
    rows = []
    assert np.isfinite(scores).all()
    for values, query in zip(scores, queries):
        values = values.copy()
        reference = lookup[query['reference_image']]
        values[reference] = -np.inf
        order = np.argsort(-values, kind='stable')
        order = order[order != reference]
        target_rank = int(np.flatnonzero(order == lookup[query['target_image']])[0]) + 1
        rows.append({**query, 'target_rank': target_rank,
                     'top100': [{'image': names[i], 'score': float(values[i])} for i in order[:100]]})
    return rows


def rrf(a, b, alpha):
    """Fixed k=60, depth=100, alpha weights LinCIR; absence contributes zero."""
    rows = []
    for x, y in zip(a, b):
        assert x['query_id'] == y['query_id']
        scores = collections.defaultdict(float)
        for weight, source in ((alpha, x), (1-alpha, y)):
            for rank, item in enumerate(source['top100'], 1):
                scores[item['image']] += weight / (60 + rank)
        order = sorted(scores, key=lambda name: (-scores[name], name))
        rows.append({**{k: v for k, v in x.items() if k not in ('target_rank', 'top100')},
                     'target_rank': order.index(x['target_image']) + 1 if x['target_image'] in scores else None,
                     'top100': [{'image': name, 'score': scores[name]} for name in order[:100]]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', action='store_true', help='use all 292 frozen development queries; no held-out access')
    args = parser.parse_args()
    global SOURCE, OUT
    if args.development:
        SOURCE = ROOT / 'results/development'
        OUT = ROOT / 'results/方案试跑_20261118/fusion_development'
    torch.set_num_threads(2)
    start = time.perf_counter()
    split = read(ROOT / 'results/frozen_split.json')
    cache = torch.load(SOURCE / 'scores.pt', map_location='cpu', weights_only=True)
    assert cache['query_ids'] == split['development_ids' if args.development else 'pilot_ids']
    assert len(cache['query_ids']) == (292 if args.development else 100)
    assert set(cache['query_ids']) <= set(split['development_ids'])
    assert not set(cache['query_ids']) & set(split['heldout_ids'])
    scores = {key: value.float().numpy() for key, value in cache['scores'].items()}
    assert all(value.device.type == 'cpu' for value in cache['scores'].values())
    names = cache['names']
    base = read(SOURCE / 'lincir_rankings.json')
    queries = [{k: v for k, v in q.items() if k not in ('target_rank', 'top100')} for q in base]
    assert [q['query_id'] for q in queries] == cache['query_ids']
    OUT.mkdir(parents=True, exist_ok=True)
    rankings, definitions, metrics = {}, {}, {}
    for name in ['image_only', 'text_only', 'equal_image_text', 'lincir', 'searle_xl']:
        rows = full_rank(scores[name], names, queries)
        original = read(SOURCE / f'{name}_rankings.json')
        assert [r['target_rank'] for r in rows] == [r['target_rank'] for r in original]
        assert [[p['image'] for p in r['top100']] for r in rows] == [[p['image'] for p in r['top100']] for r in original]
        rankings[name] = rows
        definitions[name] = {'kind': 'existing_baseline_replay', 'search': False}
    for alpha in (0.25, 0.5, 0.75):
        tag = f'{alpha:.2f}'.replace('.', 'p')
        name = f'score_lin_searle_a{tag}'
        rankings[name] = full_rank(alpha*scores['lincir'] + (1-alpha)*scores['searle_xl'], names, queries)
        definitions[name] = {'kind': 'cosine_score_fusion', 'alpha_lincir': alpha, 'search': True,
                             'formula': 'alpha * lincir_cosine + (1-alpha) * searle_cosine', 'scope': 'full_gallery'}
        name = f'rrf_lin_searle_a{tag}'
        rankings[name] = rrf(rankings['lincir'], rankings['searle_xl'], alpha)
        definitions[name] = {'kind': 'rank_fusion', 'alpha_lincir': alpha, 'k': 60, 'depth': 100,
                             'search': alpha != 0.5, 'scope': 'top100_union', 'ties': 'image_filename_ascending'}
    for alpha in (0.25, 0.75):
        name = f'image_text_a{alpha:.2f}'.replace('.', 'p')
        rankings[name] = full_rank(alpha*scores['image_only'] + (1-alpha)*scores['text_only'], names, queries)
        definitions[name] = {'kind': 'cosine_score_fusion', 'alpha_image': alpha, 'search': True,
                             'formula': 'alpha * image_cosine + (1-alpha) * text_cosine', 'scope': 'full_gallery'}
    for name, rows in rankings.items():
        metrics[name] = evaluate(rows, rankings['lincir'])
        write(OUT / f'{name}_rankings.json', rows)
    if not args.development:
        original_rrf = read(SOURCE / 'extension_diagnostics.json')['fixed_rrf']['metrics']
        assert metrics['rrf_lin_searle_a0p50']['overall']['R@1'] == original_rrf['R@1']
    write(OUT / 'metrics.json', metrics)
    write(OUT / 'run.json', {
        'scope': f'{len(queries)} frozen MA-CIR development queries; exploratory sweep; no heldout claims',
        'query_ids': cache['query_ids'], 'n_queries': len(queries), 'gallery_size': len(names),
        'device': 'cpu', 'new_model_inference': False, 'new_training': False,
        'source_scores_sha256': hashlib.sha256((SOURCE / 'scores.pt').read_bytes()).hexdigest(),
        'split_sha256': hashlib.sha256((ROOT / 'results/frozen_split.json').read_bytes()).hexdigest(),
        'configurations': definitions, 'wall_seconds': time.perf_counter() - start,
        'caveats': ['Development-selected best result is not generalization evidence.',
                    'RRF operates on the union of two top100 lists, not a fixed LinCIR topK reranking pool.',
                    'No statistical significance claim from this sweep.']})
    lines = ['# CPU fusion development sweep', '',
             f'Scope: existing {len(queries)} MA-CIR development queries, full gallery. No held-out evaluation, training, GPU inference or new downloads.', '',
             '| Method | R@1 | R@5 | R@10 | Gain / loss vs LinCIR |', '|---|---:|---:|---:|---:|']
    for name, m in metrics.items():
        o, delta = m['overall'], m['vs_lincir']
        lines.append(f"| {name} | {o['R@1']:.1f} | {o['R@5']:.1f} | {o['R@10']:.1f} | {delta['gained_top1_n']} / {delta['lost_top1_n']} |")
    lines += ['', 'Weights are exploratory on this same development subset; the best row is not a test result. RRF uses a top100 union, whereas score mixtures use the full gallery. The original five baselines were replay-checked against saved results.' + (' Fixed equal RRF was also checked against the historical 100-query result.' if not args.development else ' No historical RRF result exists for the full development split.'), '',
              'Per-condition and per-composition metrics, gains and losses by query ID are in metrics.json. Configurations and source hashes are in run.json.']
    (OUT / 'README.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
