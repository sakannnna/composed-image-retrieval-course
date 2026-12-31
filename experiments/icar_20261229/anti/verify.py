"""Independent scalar check from saved raw signals, before and after joining the answer key."""
from pathlib import Path
import hashlib
import json
from collections import Counter

HERE = Path(__file__).resolve().parent
P = HERE.parents[1] / 'cir_pilot'


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def scalar(raw, name, lock):
    # Centering subtracts the same number from every candidate; recompute uncentered.
    x, y, z = lock['scale'][:3]
    h, d, c, q = raw
    k, suffix = name.rsplit('_', 1)
    terms = dict(role_only=[h/x, -d/x], target_only=[c/(2*y), q/(2*z)],
                 keep_value=[h/x, c/(2*y), q/(2*z)],
                 full=[h/x, -d/(3*x), c/(3*y), q/(3*z)])[k]
    if suffix == 'fixed':
        return sum(terms)
    return sum(a*b for a, b in zip(terms, lock['models'][k]['weights'], strict=True))


def main():
    r, p = read(HERE / 'results.json'), read(HERE / 'predictions.json')
    assert digest(HERE / 'predictions.json') == r['predictions_sha']
    for filename, expected in (p['sha'] | r['evaluation_inputs']).items():
        assert digest(HERE.parents[1] / filename) == expected
    lock = read(HERE.parent / 'synthetic/lock.json')
    sc = {k: [] for k in p['rows'][0]['scores']}
    for item in p['rows']:
        for name in sc:
            vals = [scalar(raw, name, lock) for raw in item['raw']]
            assert all(abs(x - sum(vals)/6 - y) < 1e-10 for x, y in zip(vals, item['scores'][name]))
            sc[name].append(vals)
    hist = read(P / 'results/抗捷径检索_20261209/results.json')
    by_id = {item['qid']: item for group in hist['groups'] for item in group}
    answer = [by_id[item['qid']] for item in p['rows']]
    brief = {}
    for name, data in r['methods'].items():
        if name in sc:
            votes = [s.index(max(s)) for s in sc[name]]
            assert all(sorted(s)[5] - sorted(s)[4] > 1e-8 for s in sc[name])
        else:
            votes = [a['pred'][name] for a in answer]
        assert votes == data['votes']
        counters = Counter(a['errors'][i] if i >= 0 else 'tie' for i, a in zip(votes, answer))
        good = [a['gold'] == i for a, i in zip(answer, votes)]
        counters['pass8'] = sum(all(good[i] for i in block) for block in r['groups'].values())
        counters['same_ref_both_orders'] = sum(all(good[i] for i in block[start:start+4])
                                             for block in r['groups'].values() for start in (0, 4))
        for k in ['correct', 'wrong_value', 'extra', 'no_change', 'wrong_axis', 'both_wrong', 'tie',
                  'pass8', 'same_ref_both_orders']:
            assert data['totals'][k] == counters[k]
        brief[name] = dict(counters)
    out = dict(results_sha=digest(HERE / 'results.json'), verifier_sha=digest(HERE / 'verify.py'), counts=brief)
    (HERE / 'verified.json').write_text(json.dumps(out, indent=1), encoding='utf8')
    print('verified', len(answer), 'questions and', len(brief), 'methods')


if __name__ == '__main__':
    main()
