"""Evaluate paired instructions with historical candidates and independent text-only parsing."""
import sys
from collections import defaultdict
from itertools import product

import numpy as np
from extract import DATA, HERE, PREV, digest, inputs, parse, read, write

RIDGE = .01
SEED = 20261229


def load_features():
    rows, jobs, names, info = inputs()
    with np.load(HERE / 'clip.npz') as c, np.load(HERE / 'qwen.npz') as q:
        import json
        assert json.loads(str(q['config'])) == info == json.loads(str(c['config']))
        assert c['names'].tolist() == names
        assert list(map(tuple, q['jobs'].tolist())) == jobs
        gallery = dict(zip(names, c['visual'].astype(float), strict=True))
        phrases = dict(zip(c['phrases'].tolist(), c['text'].astype(float), strict=True))
        vectors = dict(zip(jobs, q['h'].astype(float), strict=True))
        values = dict(zip(jobs, q['yes_minus_no'].astype(float), strict=True))
        assert q['h'].shape == (480, 2048) and np.allclose(np.linalg.norm(q['h'], axis=1), 1.)
        timings = {k: {t: float(f[t]) for t in ['seconds', 'peak_mib']}
                   for k, f in [('qwen', q), ('clip', c)]}
    return rows, (gallery, phrases, vectors, values), timings


def features(row, bank):
    # A function of exactly one instruction, reference and two candidate images.
    gallery, phrases, vectors, values = bank
    ref = row['reference']
    slots = parse(row['instruction'])
    options = row['candidates']
    assert len(set([ref] + options)) == 3 and len(options) == 2
    signal = np.array([[[vectors[ref, f] @ vectors[b, f], gallery[b] @ phrases[f],
                         values[b, f], gallery[ref] @ gallery[b]]
                        for f, _ in slots] for b in options])
    return signal, np.array([k for _, k in slots])


def make_batch(rows, bank):
    raw, keep = [np.stack(v) for v in zip(*(features(r, bank) for r in rows))]
    assert raw.shape == (len(rows), 2, 2, 4) and np.isfinite(raw).all()
    return raw, keep


def variants(raw, keep, scale):
    # Last dimension contains the columns fed into the linear head.
    z = (raw - raw.mean(axis=1, keepdims=True)) / scale
    h, c, q, image = np.moveaxis(z, -1, 0)
    k = keep[:, None, :]
    t = (~k).astype(float)

    def columns(*terms):
        return np.stack([s.sum(axis=2) for s in terms], axis=-1)

    return {
        'blind': columns(h / 3, c / 3, q / 3),
        'target_only': columns(t*c / 2, t*q / 2),
        'role_only': columns(k*h, -t*h),
        'image': columns(k*image, -t*image / 3, t*c / 3, t*q / 3),
        'keep_value': columns(k*h, t*c / 2, t*q / 2),
        'full': columns(k*h, -t*h / 3, t*c / 3, t*q / 3),
    }


def fit_binary(x, labels):
    """Deterministic Newton solve for a strictly convex, regularized logistic loss."""
    d = x[np.arange(len(labels)), labels] - x[np.arange(len(labels)), 1-labels]
    w = np.zeros(d.shape[1])
    for _ in range(100):
        p = np.exp(-np.logaddexp(0., d @ w))
        grad = RIDGE*w - d.T @ p / len(d)
        hess = RIDGE*np.eye(len(w)) + (d.T * (p * (1-p))) @ d / len(d)
        if np.linalg.norm(grad) < 1e-10:
            break
        w -= np.linalg.solve(hess, grad)
    assert np.linalg.norm(grad) < 1e-10
    return dict(weights=w.tolist(), gradient_norm=float(np.linalg.norm(grad)), iterations=_)


def hashes():
    return {f: digest(HERE / f) for f in ['extract.py', 'run.py', '设计.md', 'qwen.npz', 'clip.npz']}


def train():
    rows, bank, timings = load_features()
    r = [a for a in rows if a['split'] == 'train']
    keys = {a['qid'] for a in r}
    assert len(keys) == 288
    labels = {i: v['target'] for i, v in read(DATA / 'answers.json').items() if i in keys}
    raw, keep = make_batch(r, bank)
    scale = np.sqrt(np.mean((raw[:, 0] - raw[:, 1])**2, axis=(0, 1)))
    assert (scale > 0).all()
    y = np.array([a['candidates'].index(labels[a['qid']]) for a in r])
    fits = {name: fit_binary(x, y) for name, x in variants(raw, keep, scale).items()}
    lock = dict(sha=hashes(), train_qids=[a['qid'] for a in r], train_labels=y.tolist(),
                ridge=RIDGE, scale=scale.tolist(), models=fits, timings=timings)
    write('lock.json', lock)
    print('training complete', len(y), digest(HERE / 'lock.json'))


def predict():
    lock = read(HERE / 'lock.json')
    assert lock['sha'] == hashes()
    rows, bank, _ = load_features()
    test = [r for r in rows if r['split'] == 'test']
    assert len(test) == 192
    raw, keep = make_batch(test, bank)
    x = variants(raw, keep, np.array(lock['scale']))
    pred = {}
    for name, columns in x.items():
        pred[name + '_fixed'] = columns.sum(axis=-1)
        pred[name + '_fit'] = columns @ np.array(lock['models'][name]['weights'])
    # Counterfactual: same trained full head, same feature columns, reversed role flags.
    pred['inverted'] = variants(raw, ~keep, np.array(lock['scale']))['full'] @ np.array(
        lock['models']['full']['weights'])
    # Candidate order and clause order cannot encode the target.
    for name, invariant in [(n, variants(raw[:, ::-1], keep, np.array(lock['scale']))[n])
                            for n in x]:
        assert np.allclose(invariant, x[name][:, ::-1])
        assert np.allclose(variants(raw[:, :, ::-1], keep[:, ::-1], np.array(lock['scale']))[name], x[name])
    details = [dict(**r, slots=parse(r['instruction']), raw=raw[i].tolist(),
                    scores={nm: sc[i].tolist() for nm, sc in pred.items()}) for i, r in enumerate(test)]
    write('predictions.json', dict(lock=digest(HERE / 'lock.json'), rows=details))
    print('inference complete', len(test))


def audit(rows, answers):
    manifest = read(DATA / 'manifest.json')
    splits = {}
    for split, n in [('train', 12), ('test', 8)]:
        parts = [r for r in rows if r['split'] == split]
        pictures = {i for r in parts for i in [r['reference'], *r['candidates']]}
        scenes = {manifest[i]['scene'] for i in pictures}
        boards = {manifest[i]['board'] for i in pictures}
        assert len(pictures) == 4*n and len(scenes) == n and len(boards) == n // 4
        splits[split] = dict(images=sorted(pictures), scenes=sorted(scenes), boards=sorted(boards))
        for r in parts:
            ans = answers[r['qid']]
            assert ans['target'] in r['candidates']
            assert {manifest[i]['scene'] for i in [r['reference'], *r['candidates']]} == {ans['scene']}
            changed = manifest[r['reference']]['state'] ^ manifest[ans['target']]['state']
            assert (changed == 3) == (not parse(r['instruction'])[1][1])
    for k in splits['train']:
        assert set(splits['train'][k]).isdisjoint(splits['test'][k])
    return splits


def evaluate():
    p = read(HERE / 'predictions.json')
    assert p['lock'] == digest(HERE / 'lock.json') and read(HERE / 'lock.json')['sha'] == hashes()
    rows, _, _, _ = inputs()
    answers = read(DATA / 'answers.json')
    splits = audit(rows, answers)
    test = [r for r in rows if r['split'] == 'test']
    hist = read(PREV / 'predictions.json')
    label = np.zeros(len(test), dtype=int)
    pairs, refpairs = defaultdict(list), defaultdict(list)
    for i, (r, pr, old) in enumerate(zip(test, p['rows'], hist, strict=True)):
        a = answers[r['qid']]
        assert all(old[k] == pr[k] == v for k, v in r.items())
        assert all(old[k] == v for k, v in a.items())
        label[i] = r['candidates'].index(a['target'])
        pairs[a['pair']].append(i)
        if a['group'] != 'which' and not a['second']:
            refpairs[r['instruction'], tuple(sorted(r['candidates']))].append(i)
    assert len(pairs) == 96 and len(refpairs) == 32
    for cases in [pairs, refpairs]:
        for i, j in cases.values():
            assert (test[i]['reference'] == test[j]['reference']) == (cases is pairs)
            assert set(test[i]['candidates']) == set(test[j]['candidates'])
            assert hist[i]['target'] != hist[j]['target']
            assert hist[i]['scene'] == hist[j]['scene']
            if cases is pairs:
                assert test[i]['candidates'] == test[j]['candidates']
    scores = {k: np.array([r['scores'][k] for r in group])
              for group in [hist, p['rows']] for k in group[0]['scores']}
    results = {}
    for name, sc in scores.items():
        assert np.isfinite(sc).all()
        margin = sc[np.arange(len(sc)), label] - sc[np.arange(len(sc)), 1-label]
        correct = margin > 0
        by_scene = {s: dict(hits=0, ties=0, pairs=0, scope=0, which=0, extra=0,
                            missing=0, wrong_attribute=0, ref_pairs=0) for s in splits['test']['scenes']}
        for i, old in enumerate(hist):
            st = by_scene[old['scene']]
            st['hits'] += int(correct[i])
            st['ties'] += int(margin[i] == 0)
            if not correct[i]:
                key = 'wrong_attribute' if old['group'] == 'which' else 'missing' if old['second'] else 'extra'
                st[key] += 1
        for i, j in pairs.values():
            st = by_scene[hist[i]['scene']]
            ok = int(correct[i] and correct[j])
            st['pairs'] += ok
            st['which' if hist[i]['group'] == 'which' else 'scope'] += ok
        for i, j in refpairs.values():
            by_scene[hist[i]['scene']]['ref_pairs'] += int(correct[i] and correct[j])
        totals = {key: sum(s[key] for s in by_scene.values()) for key in st}
        assert sum(totals[k] for k in ['hits', 'extra', 'missing', 'wrong_attribute']) == 192
        assert totals['pairs'] == totals['scope'] + totals['which']
        results[name] = dict(totals=totals, by_scene=by_scene, margins=margin.tolist())
        print(name, totals)
    assert [results[k]['totals']['pairs'] for k in ['lincir', 'clauses_fixed', 'clauses_41']] == [56, 72, 76]
    rng = np.random.default_rng(SEED)
    bs = rng.integers(0, 8, size=(10000, 8))
    contrasts = {}
    for method, baseline in product(('full_fit', 'full_fixed'),
                                    ('clauses_41', 'clauses_fixed', 'full_fixed', 'blind_fit',
                                     'image_fit', 'target_only_fit', 'role_only_fit', 'keep_value_fit')):
        if method == baseline:
            continue
        def pair_hits(m):
            return np.array([v['pairs'] for v in results[m]['by_scene'].values()])
        diff = (pair_hits(method) - pair_hits(baseline)) * 100 / 12
        contrasts[method + '-' + baseline] = dict(delta_pp=float(diff.mean()),
            low_high_pp=np.percentile(diff[bs].mean(axis=1), [2.5, 97.5]).tolist())
    write('results.json', dict(splits=splits, methods=results, contrasts=contrasts, seed=SEED,
          answers_sha=digest(DATA / 'answers.json'), history_sha=digest(PREV / 'predictions.json'),
          predictions_sha=digest(HERE / 'predictions.json')))


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        {'train': train, 'predict': predict, 'score': evaluate}[arg]()
