"""CPU-only replay of the frozen synthetic weights on fixed, value-sensitive six-way choices."""
import hashlib
import itertools
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="-1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
import torch

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = ROOT / 'cir_pilot'
OLD = P / 'results/抗捷径检索_20261209'
VIS = P / 'results/单双图机制诊断_20261209'
WU = P / 'data/whatsup_paired_transfer_20261126'
BENCH = P / 'data/anti_shortcut_20261209'
CACHE = HERE.parent / 'cache'
SYN = HERE.parent / 'synthetic'
EPS = 1e-8


def read(p):
    return json.loads(p.read_bytes())


def save(name, value):
    out = HERE / name
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False), encoding='utf8')
    tmp.replace(out)


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inputs():
    files = [HERE / '设计.md', HERE / 'run.py', BENCH / 'queries.json', VIS / 'single0.npz',
             VIS / 'single1.npz', CACHE / 'whatsup_public.pt', CACHE / 'phrases.pt',
             SYN / 'lock.json', OLD / 'qcache.json', P / 'scripts/anti_qwen.py']
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def parse(text):
    """Reconstruct the historical question string and a CLIP phrase directly from the two clauses."""
    keep, change = sorted(text.removesuffix('.').split('. '), key=lambda s: not s.startswith('Keep '))
    if keep == 'Keep the same type of small object' and change.startswith('Place it '):
        raw = change.removeprefix('Place it ')
        phrase = raw.replace('on top of ', 'on ')
        field = 'subject'
    elif (re.fullmatch('Keep the same relative position with respect to the .+', keep)
          and change.startswith('Change the small object to ')):
        raw = change.removeprefix('Change the small object to ')
        phrase = re.sub('^an? ', '', raw)
        if phrase == 'remote':
            phrase = 'remote control'
        field = 'relation'
    else:
        raise ValueError(text)
    return dict(keep=field, phrase=phrase, question=f'Is the small object {raw}? Answer Yes or No only.')


def bank(rows):
    names = sorted({n for r in rows for n in [r['reference'], *r['candidates']]})
    assert len(names) == 208
    h = {}
    for i, field in enumerate(['subject', 'relation']):
        with np.load(VIS / f'single{i}.npz') as f:
            assert f['names'].tolist() == names
            v = f['h'][:, 20].astype(float)
            assert v.shape == (208, 2048) and np.allclose(np.linalg.norm(v, axis=1), 1.)
            h[field] = dict(zip(names, v))
    a = torch.load(CACHE / 'whatsup_public.pt', weights_only=True, map_location='cpu')
    v = {n: a['raw'][i].numpy().astype(float) for i, n in enumerate(a['ids']) if n in h['subject']}
    assert len(set(a['ids'])) == 400 and sorted(v) == names
    c = torch.load(CACHE / 'phrases.pt', weights_only=True, map_location='cpu')
    need = {parse(r['instruction'])['phrase'] for r in rows}
    phrases = {k: c['x'][i].numpy().astype(float) for i, k in enumerate(c['lex']) if k in need}
    assert set(phrases) == need and len(need) == 42
    assert all(abs(np.linalg.norm(x) - 1) < 1e-5 for x in [*v.values(), *phrases.values()])
    q = read(OLD / 'qcache.json')
    assert q['signature'] == sha(BENCH / 'queries.json') + sha(P / 'scripts/anti_qwen.py')
    return h, v, phrases, q['lookup']


def infer(text, ref, candidates, features, lock):
    assert len(candidates) == 6 and len({ref, *candidates}) == 7
    slots = parse(text)
    h, v, phrases, lookup = features
    f = slots['keep']
    other = 'relation' if f == 'subject' else 'subject'
    raw = np.array([[h[f][b] @ h[f][ref], h[other][b] @ h[other][ref],
                     v[b] @ phrases[slots['phrase']], lookup[b + '||' + slots['question']]]
                    for b in candidates])
    sh, sc, sq = lock['scale'][:3]
    H, D, C, Q = ((raw - raw.mean(0)) / [sh, sh, sc, sq]).T
    variants = dict(role_only=[H, -D], target_only=[C/2, Q/2],
                    keep_value=[H, C/2, Q/2], full=[H, -D/3, C/3, Q/3])
    preds = {}
    for name, parts in variants.items():
        preds[name + '_fixed'] = np.sum(parts, axis=0).tolist()
        preds[name + '_fit'] = (np.array(lock['models'][name]['weights']) @ parts).tolist()
    return dict(slots=slots, raw=raw.tolist(), scores=preds)


def predict():
    # No manifest, answer, historical ranking or query-type metadata needed for prediction.
    rows = read(BENCH / 'queries.json')
    assert len(rows) == 384 and all(set(r) == {'qid', 'instruction', 'reference', 'candidates'} for r in rows)
    lock = read(SYN / 'lock.json')
    assert len(lock['train_qids']) == 288
    assert all(sha(SYN / k) == val for k, val in lock['sha'].items())
    features = bank(rows)
    out = []
    for r in rows:
        args = (r['instruction'], r['reference'])
        pred = infer(*args, r['candidates'], features, lock)
        flipped = infer(*args, r['candidates'][::-1], features, lock)
        assert all(np.allclose(v, flipped['scores'][m][::-1]) for m, v in pred['scores'].items())
        out.append(dict(qid=r['qid'], **pred))
    save('predictions.json', dict(sha=inputs(), columns=['H_keep', 'H_change', 'C', 'Q'], rows=out))
    print('saved 384 sets of label-free scores')


def audit(rows, keys, predictions):
    # Only this evaluation path accesses the key, image annotations and historical result tables.
    lock = read(BENCH / 'lock.json')
    for f in ['queries', 'answers']:
        assert sha(BENCH / (f + '.json')) == lock[f]
    meta = read(WU / 'manifest.json')['images']
    used = {n for r in rows for n in [r['reference'], *r['candidates']]}
    assert used == set(lock['files']) and len(used) == 208 and len(meta) == 400
    assert all(sha(WU / 'images' / n) == meta[n]['sha256'] == lock['files'][n] for n in used)
    blocks = defaultdict(dict)
    for i, (r, pred) in enumerate(zip(rows, predictions, strict=True)):
        assert pred['qid'] == r['qid'] and pred['slots'] == parse(r['instruction'])
        a = keys[r['qid']]
        ref = meta[r['reference']]
        assert ref['anchor'] == a['src'] != a['dst']
        assert r['instruction'].startswith('Keep ') == (a['order'] == 0)
        keep = pred['slots']['keep']
        if keep == 'subject':
            assert a['kind'] == 'move'
            change = 'relation'
            phrase = pred['slots']['phrase'].removesuffix(' the ' + a['dst'])
            value = {'to the left of': 'left_of', 'to the right of': 'right_of', 'on': 'on', 'under': 'under'}[phrase]
        else:
            assert a['kind'] == 'replace'
            change = 'subject'
            value = re.sub('^an? ', '', r['instruction'].split('Change the small object to ')[1].split('.')[0]).replace(' ', '-')
        assert value != ref[change]
        errors = []
        for name in r['candidates']:
            b = meta[name]
            assert b['anchor'] == a['dst']
            if b[change] == value:
                errors.append('correct' if b[keep] == ref[keep] else 'extra')
            elif b[change] == ref[change]:
                errors.append('no_change' if b[keep] == ref[keep] else 'wrong_axis')
            else:
                errors.append('wrong_value' if b[keep] == ref[keep] else 'both_wrong')
        assert errors == a['errors'] and len(set(errors)) == 6 and a['gold'] == errors.index('correct')
        blocks[a['group']][a['refbit'], a['editbit'], a['order']] = i
    assert len(blocks) == 48
    for z in blocks.values():
        assert len(z) == 8 and len({tuple(rows[i]['candidates']) for i in z.values()}) == 1
        for b, w in itertools.product(range(2), repeat=2):
            i, j = z[b, 0, w], z[b, 1, w]
            assert rows[i]['reference'] == rows[j]['reference']
            assert keys[rows[i]['qid']]['gold'] != keys[rows[j]['qid']]['gold']
            for nm in ['role_only_fixed', 'role_only_fit']:
                assert predictions[i]['scores'][nm] == predictions[j]['scores'][nm]
            assert rows[z[0,b,w]]['instruction'] == rows[z[1,b,w]]['instruction']
            assert predictions[z[b,w,0]]['scores'] == predictions[z[b,w,1]]['scores']
    return blocks


def summarize(scores, answers, blocks):
    sc = np.asarray(scores)
    assert sc.shape == (384, 6) and np.isfinite(sc).all()
    votes = sc.argmax(1)
    near = sc.max(1, keepdims=True) - sc <= EPS
    votes[near.sum(1) > 1] = -1
    hit = votes == [r['gold'] for r in answers]
    errors = ['correct', 'wrong_value', 'extra', 'no_change', 'wrong_axis', 'both_wrong', 'tie']
    totals = Counter({k: 0 for k in errors})
    per_group = {}
    for group, z in sorted(blocks.items()):
        c = Counter()
        for i in z.values():
            a = answers[i]
            pos = a['gold']
            wrong = a['errors'].index('wrong_value')
            c[a['errors'][votes[i]] if votes[i] >= 0 else 'tie'] += 1
            c[a['kind']] += int(hit[i])
            c['vs_wrong_value'] += int(sc[i, pos] - sc[i, wrong] > EPS)
            c['remove_wrong_value'] += int(sc[i, pos] - np.delete(sc[i], [pos, wrong]).max() > EPS)
        c['pass8'] = int(c['correct'] == 8)
        c['historical_check_hits' if (int(group[1:])//8)%2 else 'historical_cal_hits'] = c['correct']
        for u, w in itertools.product(range(2), repeat=2):
            c['same_ref'] += int(hit[z[u,0,w]] and hit[z[u,1,w]])
            c['same_text'] += int(hit[z[0,u,w]] and hit[z[1,u,w]])
            c['two_orders'] += int(hit[z[u,w,0]] and hit[z[u,w,1]])
        for u in range(2):
            c['same_ref_both_orders'] += int(all(hit[z[u,j,w]] for j in range(2) for w in range(2)))
        totals.update(c)
        per_group[group] = dict(c)
    assert sum(totals[k] for k in errors) == 384
    return dict(totals=dict(totals), by_group=per_group, votes=votes.tolist()), hit


def score():
    p = read(HERE / 'predictions.json')
    assert p['sha'] == inputs()
    rows = read(BENCH / 'queries.json')
    keys = read(BENCH / 'answers.json')
    blocks = audit(rows, keys, p['rows'])
    qwen = read(OLD / 'qwen.json')
    assert qwen['queries'] == sha(BENCH / 'queries.json')
    assert np.array_equal(np.array([r['raw'] for r in p['rows']])[:, :, 3], qwen['scores']['target'])
    scores = {k: [v['scores'][k] for v in p['rows']] for k in p['rows'][0]['scores']}
    scores.update({n: qwen['scores'][n] for n in ['direct', 'explicit']})
    answers = [keys[r['qid']] for r in rows]
    results, hits = {}, {}
    for name, sc in scores.items():
        results[name], hits[name] = summarize(sc, answers, blocks)
        print(name, results[name]['totals'])
    assert results['explicit']['totals']['correct'] == 320
    assert results['direct']['totals']['correct'] == 209
    for n in ['role_only_fixed', 'role_only_fit']:
        assert results[n]['totals']['correct'] <= 192 and results[n]['totals']['same_ref'] == 0
    primary = hits['keep_value_fit']
    contrasts = {}
    for n, old in hits.items():
        by_group = [int(primary[list(z.values())].sum()) - int(old[list(z.values())].sum()) for z in blocks.values()]
        contrasts[n] = dict(gained=int((primary & ~old).sum()), lost=int((~primary & old).sum()),
            better=sum(v > 0 for v in by_group), same=by_group.count(0), worse=sum(v < 0 for v in by_group))
    save('results.json', dict(predictions_sha=sha(HERE / 'predictions.json'),
         evaluation_inputs={f.relative_to(ROOT).as_posix(): sha(f) for f in [
             BENCH / 'answers.json', BENCH / 'lock.json', WU / 'manifest.json', OLD / 'qwen.json']},
         groups=blocks_as_lists(blocks), methods=results, keep_value_fit_vs=contrasts))


def blocks_as_lists(blocks):
    return {g: [z[t] for t in itertools.product(range(2), repeat=3)] for g, z in sorted(blocks.items())}


if __name__ == '__main__':
    for arg in sys.argv[1:] or ['predict', 'score']:
        {'predict': predict, 'score': score}[arg]()
