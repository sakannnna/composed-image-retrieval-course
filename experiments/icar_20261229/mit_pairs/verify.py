"""Recalculate transfer scores from saved columns with synthetic/run.py's own function."""
import ast
from collections import defaultdict
import json
import numpy as np
from build import HERE, ROOT, read, sha, validate


def check():
    validate()
    results = read(HERE / 'results.json')
    for name, h in results['sha'].items():
        assert sha(HERE / name) == h
    for name, h in read(HERE / 'lock.json').items():
        assert sha(ROOT.parent / name) == h
    f = ROOT / 'synthetic/run.py'
    tree = ast.parse(f.read_bytes())
    tree.body = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'variants']
    scope = dict(np=np)
    exec(compile(tree, str(f), 'exec'), scope)
    weights = read(ROOT / 'synthetic/lock.json')
    rows = read(HERE / 'predictions.json')['rows']
    ann = read(HERE / 'answers.json')
    # Rebuild the exact two-field layout. All unobserved channels are zero.
    x = np.zeros((len(rows), 2, 2, 4))
    cols = {k: np.array([r['scores'][k] for r in rows]) for k in rows[0]['scores']}
    x[:, :, 0, 0] = cols['h_keep']
    x[:, :, 1, 1] = cols['value_clip']
    x[:, :, 1, 2] = cols['value_qa']
    keep = np.tile([True, False], (len(rows), 1))
    native = scope['variants'](x, keep, np.array(weights['scale']))
    errors = {}
    for variant, fit, fixed in [('keep_value', 'keep_value', 'keep_fixed'),
                                ('target_only', 'target_fit', 'target_fixed')]:
        w = np.array(weights['models'][variant]['weights'])
        for key, sc in [(fit, native[variant] @ w), (fixed, native[variant].sum(axis=-1))]:
            errors[key] = float(np.max(np.abs(sc - cols[key])))
            assert errors[key] < 1e-10
    pairs = defaultdict(dict)
    for i, r in enumerate(rows):
        label = ann[r['id']]
        assert label['target'] in r['candidates']
        pairs[r['a']][label['first']] = i
    for name, filt in [('primary', lambda x: x['original']), ('extended', lambda x: True),
                       ('restricted', lambda x: x['original'] and x['noun'] != 'keyboard')]:
        table = results[name]
        ix = [(v[True], v[False]) for v in pairs.values() if filt(ann[rows[v[True]]['id']])]
        assert len(ix) == table['n_pairs']
        for key, score in cols.items():
            cnt = dict(hits=0, first=0, second=0, pairs=0, same=0, reverse=0, tie_pairs=0)
            for i, j in ix:
                winners = [rows[t]['candidates'][int(np.argmax(score[t]))]
                           if score[t, 0] != score[t, 1] else None for t in (i, j)]
                match = [ann[rows[t]['id']]['target'] == w for t, w in zip((i, j), winners)]
                cnt['hits'] += sum(match)
                cnt['first'] += match[0]
                cnt['second'] += match[1]
                event = ('tie_pairs' if None in winners else 'pairs' if all(match)
                         else 'same' if winners[0] == winners[1] else 'reverse')
                cnt[event] += 1
            assert all(table['methods'][key][k] == v for k, v in cnt.items())
    out = dict(results=sha(HERE / 'results.json'), verifier=sha(HERE / 'verify.py'),
               method_count=len(cols), scopes=3, queries=len(rows), max_abs=errors)
    print(out)
    (HERE / 'verified.json').write_text(json.dumps(out, indent=1), encoding='utf8')


if __name__ == '__main__':
    check()
