"""SoFT-inspired CPU CLIP re-ranking, using cached VLM conditions.

Only the fixed LinCIR top-K order changes; no labels are used to construct
conditions, encode text, or score candidates. This is not an exact SoFT
reproduction. The original paper's model and scoring details are not claimed.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPTokenizer

from try_fusion_dev import evaluate

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def rank_scale(scores):
    """Average rank for exact ties, normalized to [0,1]; no score calibration."""
    scores = np.asarray(scores, dtype=np.float64)
    n = len(scores)
    if n <= 1:
        return np.ones(n)
    order = np.argsort(-scores, kind='stable')
    result = np.zeros(n)
    first = 0
    while first < n:
        last = first + 1
        while last < n and scores[order[last]] == scores[order[first]]:
            last += 1
        average_zero_rank = (first + last - 1) / 2
        result[order[first:last]] = 1 - average_zero_rank / (n - 1)
        first = last
    return result


def rerank_row(base, scores, candidate_k):
    """Evaluation fields are attached only after producing the new order."""
    ids = [p['image'] for p in base['top100'][:candidate_k]]
    order = np.argsort(-np.asarray(scores), kind='stable')
    new_ids = [ids[i] for i in order]
    assert set(new_ids) == set(ids)
    target_rank = base['target_rank']
    if target_rank <= candidate_k:
        target_rank = new_ids.index(base['target_image']) + 1
    assert target_rank > candidate_k or base['target_rank'] <= candidate_k
    return {
        **{k: v for k, v in base.items() if k not in ('top100', 'target_rank')},
        'target_rank': target_rank,
        'top100': [{'image': ids[i], 'score': float(scores[i])} for i in order]
                  + base['top100'][candidate_k:],
        'score_caveat': 'topK rank scores and unchanged tail retrieval scores are different scales; order is authoritative',
    }


def string_list(value):
    if not isinstance(value, list):
        return []
    return [x.strip() for x in value if isinstance(x, str) and x.strip()]


def load_conditions(path):
    """Adapter filled to match the shared probe cache; also accepts flat rows."""
    obj = read(path)
    if isinstance(obj, dict) and 'conditions' in obj:
        obj = obj['conditions']
    if isinstance(obj, dict) and 'records' in obj:
        obj = obj['records']
    if isinstance(obj, list):
        return {int(x['query_id']): x for x in obj}
    if isinstance(obj, dict):
        return {int(k): v for k, v in obj.items() if str(k).isdigit()}
    raise ValueError('Unsupported conditions JSON shape')


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--conditions', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT / 'results/方案试跑_20261118/soft_constraints')
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    start = time.perf_counter()
    manifest = read(args.manifest)
    query_ids = manifest.get('query_ids')
    if query_ids is None:
        query_ids = [q['query_id'] for q in manifest['queries']]
    query_ids = [int(q) for q in query_ids]
    assert len(query_ids) == len(set(query_ids))
    split = read(ROOT / 'results/frozen_split.json')
    assert set(query_ids) <= set(split['development_ids'])
    assert not set(query_ids) & set(split['heldout_ids'])
    original = {q['query_id']: q for q in read(ROOT / 'results/pilot/lincir_rankings.json')}
    assert set(query_ids) <= original.keys(), 'Only the saved development pilot is supported'
    base = [original[q] for q in query_ids]
    assert 1 <= args.top_k <= 100
    assert manifest.get('top_k', args.top_k) == args.top_k, 'Use the same candidate depth as the VLM probe'
    if 'candidates' in manifest:
        for row in base:
            assert manifest['candidates'][str(row['query_id'])] == [p['image'] for p in row['top100'][:args.top_k]], 'Candidate pool mismatch'
    conditions = load_conditions(args.conditions)
    missing = set(query_ids) - conditions.keys()
    assert not missing, f'Conditions missing for {sorted(missing)}; do not evaluate a selected partial subset'

    parsed, all_texts = {}, set()
    for qid in query_ids:
        rec = conditions[qid]
        payload = rec.get('parsed', rec.get('result', rec))
        valid = rec.get('valid', True) and rec.get('status', 'ok') in ('ok', 'success', 'completed')
        if not isinstance(payload, dict):
            payload, valid = {}, False
        target = payload.get('target_description', '')
        target = target.strip() if isinstance(target, str) else ''
        required = string_list(payload.get('required', []))
        forbidden = string_list(payload.get('forbidden', []))
        # A successful but empty generation is not a meaningful constraint.
        if not valid:
            target, required, forbidden = '', [], []
        parsed[qid] = {'target_description': target, 'required': required, 'forbidden': forbidden,
                       'valid_description': bool(target), 'valid_constraints': bool(required or forbidden)}
        all_texts.update([target] if target else [])
        all_texts.update(required)
        all_texts.update(forbidden)
    run = read(ROOT / 'results/pilot/run.json')
    cached = torch.load(ROOT / 'cache' / run['cache_key'] / 'features.pt', map_location='cpu', weights_only=True)
    names = cached['names']
    lookup = {name: i for i, name in enumerate(names)}
    gallery = F.normalize(cached['features'].float(), dim=-1)
    model_dir = ROOT / 'weights/clip-vit-large-patch14'
    text_features = {}
    texts = sorted(all_texts)
    truncated = []
    encoding_start = time.perf_counter()
    if texts:
        model = CLIPModel.from_pretrained(model_dir, torch_dtype=torch.float32, local_files_only=True).eval()
        tokenizer = CLIPTokenizer.from_pretrained(model_dir, local_files_only=True)
        assert next(model.parameters()).device.type == 'cpu'
        for first in range(0, len(texts), 16):
            batch = texts[first:first+16]
            for t in batch:
                if len(tokenizer(t)['input_ids']) > 77:
                    truncated.append(t)
            tokens = tokenizer(batch, padding='max_length', max_length=77, truncation=True,
                               return_tensors='pt')['input_ids']
            encoded = F.normalize(model.get_text_features(input_ids=tokens).float(), dim=-1)
            text_features.update({t: f for t, f in zip(batch, encoded)})
            print('ENCODE_CONDITIONS', min(first+16, len(texts)), '/', len(texts), flush=True)
        del model
    text_seconds = time.perf_counter() - encoding_start

    variants = {'lincir': base, 'target_description': [], 'soft_constraints': []}
    for signal in ('target_description', 'soft_constraints'):
        for alpha in (.25, .5, .75):
            variants[f'{signal}_mix{alpha:.2f}'] = []
    diagnostics = []
    for row in base:
        qid = row['query_id']
        info = parsed[qid]
        ids = [p['image'] for p in row['top100'][:args.top_k]]
        feats = gallery[[lookup[name] for name in ids]]
        prior = rank_scale(np.arange(args.top_k, 0, -1, dtype=float))

        def similarity(text):
            return (feats @ text_features[text]).numpy()

        raw = {}
        if info['valid_description']:
            raw['target_description'] = similarity(info['target_description'])
        if info['valid_constraints']:
            positive = np.mean([similarity(t) for t in info['required']], axis=0) if info['required'] else np.zeros(args.top_k)
            negative = np.mean([similarity(t) for t in info['forbidden']], axis=0) if info['forbidden'] else np.zeros(args.top_k)
            raw['soft_constraints'] = positive - 0.5 * negative
        diagnostics.append({'query_id': qid, **info, 'candidate_ids': ids,
                            'raw_scores': {k: v.tolist() for k, v in raw.items()}})
        for signal in ('target_description', 'soft_constraints'):
            scaled = rank_scale(raw[signal]) if signal in raw else prior
            variants[signal].append(rerank_row(row, scaled, args.top_k))
            for alpha in (.25, .5, .75):
                variants[f'{signal}_mix{alpha:.2f}'].append(rerank_row(row, alpha*scaled+(1-alpha)*prior, args.top_k))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for name, rows in variants.items():
        metrics[name] = evaluate(rows, base)
        dump(args.output_dir / f'{name}_rankings.json', rows)
        print(name, metrics[name]['overall'], metrics[name]['vs_lincir']['gained_top1_n'],
              metrics[name]['vs_lincir']['lost_top1_n'], flush=True)
    dump(args.output_dir / 'metrics.json', metrics)
    dump(args.output_dir / 'condition_scores.json', diagnostics)
    dump(args.output_dir / 'run.json', {
        'scope': 'SoFT-inspired development probe, not exact paper reproduction or held-out evidence',
        'query_ids': query_ids, 'n_queries': len(query_ids), 'top_k': args.top_k,
        'candidate_source': 'saved LinCIR topK, fixed across all methods; tail unchanged',
        'source_conditions': str(args.conditions.resolve()),
        'conditions_sha256': hashlib.sha256(args.conditions.read_bytes()).hexdigest(),
        'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        'clip_model': 'openai/clip-vit-large-patch14', 'device': 'cpu',
        'gallery_cache_key': run['cache_key'], 'scoring': 'mean(required cosine) - 0.5 * mean(forbidden cosine)',
        'fusion': 'alpha * candidate-internal normalized average-rank signal + (1-alpha) * LinCIR normalized rank',
        'alphas': [.25, .5, .75], 'ties': 'original LinCIR order', 'invalid': 'fallback to original LinCIR order',
        'n_unique_texts': len(texts), 'truncated_texts': truncated,
        'invalid_description_queries': [qid for qid, item in parsed.items() if not item['valid_description']],
        'invalid_constraint_queries': [qid for qid, item in parsed.items() if not item['valid_constraints']],
        'text_encoding_seconds': text_seconds, 'wall_seconds': time.perf_counter()-start,
        'vlm_condition_generation_time_not_included': True,
        'warning': 'Weights are explored on these development queries; no generalization claim.'})


if __name__ == '__main__':
    main()
