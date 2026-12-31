"""Locked transfer head. Run predict before score, without any MIT answers."""
from collections import defaultdict
import sys

import numpy as np
from PIL import Image
from build import HERE, S, ROOT, PRE, read, write, sha, plan, validate
from features import jobs, load
from language import parse

SEED = 20261229
TRAIN = ROOT / 'synthetic/lock.json'


def load_bank():
    g, l, q = [load(p) for p in [PRE / 'mitval_public.pt', HERE / 'clip.pt', HERE / 'qwen.pt']]
    assert q['lock'] == l['lock'] == sha(HERE / 'lock.json')
    assert set(g['ids']) == set(q['ids'])
    def mapping(names, matrix):
        x = matrix.numpy().astype(float)
        assert np.allclose(np.linalg.norm(x, axis=1), 1.)
        return dict(zip(names, x, strict=True))
    return (mapping(g['ids'], g['raw']), mapping(l['lex'], l['vectors']),
            mapping(l['sentences'], l['plain']), mapping(q['ids'], q['h']), q['qa'])


def head():
    w = read(TRAIN)
    return (np.array(w['scale'][:3]), np.array(w['models']['keep_value']['weights']),
            np.array(w['models']['target_only']['weights']))


def predict_one(ref, text, candidates, bank, model):
    v, words, plain, states, qa = bank
    scale, learned, target = model
    p = parse(text)
    g = p['positive']
    assert 'subject' in p['keep'] and g
    x = np.array([[v[ref] @ v[c], v[c] @ plain[text], v[c] @ words[text],
                   states[ref] @ states[c], v[c] @ words[g], qa[c, g]] for c in candidates])
    assert np.isfinite(x).all() and x.shape == (2, 6)
    z = (x[:, 3:] - x[:, 3:].mean(axis=0)) / scale
    z[:, 1:] /= 2.
    scores = dict(zip(['image', 'sentence', 'sentence_prefix', 'h_keep', 'value_clip', 'value_qa'],
                      x.T.tolist(), strict=True))
    scores.update(target_fixed=z[:, 1:].sum(axis=1).tolist(), target_fit=(z[:, 1:] @ target).tolist(),
                  no_keep=(z[:, 1:] @ learned[1:]).tolist(), keep_fixed=z.sum(axis=1).tolist(),
                  keep_value=(z @ learned).tolist())
    return scores


def predict():
    rows, _ = jobs()
    model, bank = head(), load_bank()
    records = []
    for r in rows:
        a, t, cs = r['a'], r['text'], r['candidates']
        scores = predict_one(a, t, cs, bank, model)
        inverse = predict_one(a, t, cs[::-1], bank, model)
        assert all(np.allclose(scores[k], inverse[k][::-1], rtol=0, atol=1e-12) for k in scores)
        records.append(dict(**r, scores=scores))
    write('predictions.json', dict(lock=sha(HERE / 'lock.json'), rows=records))
    print('Predictions locked', len(records), sha(HERE / 'predictions.json'))


def audit():
    # Full pairing and source audit belongs to scoring only.
    for name, h in read(HERE / 'lock.json').items():
        assert sha(S.parent / name) == h
    for name, h in read(TRAIN)['sha'].items():
        assert sha(TRAIN.parent / name) == h
    req, ans = plan()
    assert req == read(HERE / 'requests.json') and ans == read(HERE / 'answers.json')
    pred = read(HERE / 'predictions.json')
    assert pred['lock'] == sha(HERE / 'lock.json')
    for r, x in zip(req, pred['rows'], strict=True):
        assert all(x[k] == v for k, v in r.items())
        assert parse(r['text'])['positive'] == ans[r['id']]['new']
    # Exact and perceptual checks against the only fitted head's training boards.
    synthetic = S.parent / 'cir_pilot/data/paired_preservation_20261126'
    fit = set(read(TRAIN)['train_qids'])
    photos = {n for q in read(synthetic / 'questions.json') if q['qid'] in fit
              for n in [q['reference'], *q['candidates']]}
    ids = {r['a'] for r in req}
    assert len(photos) == 48 and len(ids) == 495 and not ids & photos
    def thumbnail(path):
        with Image.open(path) as im:
            im = im.convert('RGB')
            m = np.asarray(im.convert('L').resize((9, 8), Image.Resampling.LANCZOS))
            return (im.size, im.tobytes()), m[:, 1:] > m[:, :-1], np.asarray(im.resize((32, 32)), float)
    train = [thumbnail(synthetic / 'images' / f) for f in photos]
    for n in sorted(ids):
        rgb, bits, tiny = thumbnail(S / 'mit/images' / (n + '.jpg'))
        for old, mask, prev in train:
            assert old != rgb
            assert np.count_nonzero(bits != mask) > 10 or np.sqrt(np.mean((tiny-prev)**2)) > 12
    return pred['rows'], ans


def evaluate(rows, ans):
    by_a = defaultdict(list)
    for i, r in enumerate(rows):
        by_a[r['a']].append(i)
    names = sorted({ans[r['id']]['noun'] for r in rows})
    n = len(by_a)
    pairs = []
    group = []
    for ref, ix in sorted(by_a.items()):
        i, j = sorted(ix, key=lambda k: not ans[rows[k]['id']]['first'])
        b, c = (ans[rows[a]['id']] for a in [i, j])
        assert b['target'] != c['target'] and b['noun'] == c['noun']
        assert rows[i]['candidates'] == rows[j]['candidates']
        pairs.append([i, j])
        group.append(names.index(b['noun']))
    label = np.array([r['candidates'].index(ans[r['id']]['target']) for r in rows])
    idx = np.array(pairs)
    tab, hit, ok = {}, {}, {}
    for method in rows[0]['scores']:
        sc = np.array([r['scores'][method] for r in rows])
        margin = sc[np.arange(n*2), label] - sc[np.arange(n*2), 1-label]
        m = margin[idx]
        valid = (m > 0).all(axis=1)
        same = (m[:, 0]*m[:, 1] < 0)
        reverse = (m < 0).all(axis=1)
        ties = (m == 0).any(axis=1)
        assert (valid | same | reverse | ties).all()
        hit[method] = (m > 0).sum(axis=1)
        ok[method] = valid.astype(int)
        tab[method] = dict(hits=int(hit[method].sum()), first=int((m[:,0] > 0).sum()),
                           second=int((m[:,1] > 0).sum()), pairs=int(valid.sum()),
                           same=int(same.sum()), reverse=int(reverse.sum()), tie_pairs=int(ties.sum()),
                           by_noun={s: dict(pairs=int(valid[np.array(group)==i].sum()),
                                            n=group.count(i)) for i, s in enumerate(names)})
    assert tab['image']['pairs'] == tab['h_keep']['pairs'] == 0
    # Same noun resample in both arms, micro-average by number of pairs.
    rng = np.random.default_rng(SEED)
    bs = rng.integers(0, len(names), (10000, len(names)))
    sizes = np.bincount(group)[bs].sum(axis=1)
    def delta(d, denom):
        reps = np.bincount(group, weights=d)[bs].sum(axis=1) / sizes
        return dict(pp=float(100*d.mean()/denom),
                    ci=np.percentile(100*reps/denom, [2.5, 97.5]).tolist(),
                    gains=int((d > 0).sum()), losses=int((d < 0).sum()))
    comparisons = [('keep_value', method) for method in tab if method != 'keep_value']
    comparisons.extend([('value_clip', 'sentence_prefix'), ('value_clip', 'sentence'),
                        ('value_qa', 'value_clip'), ('target_fit', 'value_qa')])
    contrast = {f'{x}-{y}': dict(pairs=delta(ok[x]-ok[y], 1), hits=delta(hit[x]-hit[y], 2))
                for x, y in comparisons}
    return dict(n_pairs=n, n_nouns=len(names), methods=tab, contrasts=contrast)


def score():
    rows, ans = audit()
    source = [r for r in rows if ans[r['id']]['original']]
    core = [r for r in source if ans[r['id']]['noun'] != 'keyboard']
    report = dict(primary=evaluate(source, ans), restricted=evaluate(core, ans), extended=evaluate(rows, ans))
    for name, result in report.items():
        print(name, result['n_pairs'], result['n_nouns'])
        for k, a in result['methods'].items():
            print(k, {t: z for t, z in a.items() if t != 'by_noun'})
    for k, rec in report['primary']['contrasts'].items():
        print(k, rec['pairs'])
    write('results.json', dict(seed=SEED, reps=10000, sha={f: sha(HERE / f) for f in
                              ['study.py', 'lock.json', 'clip.pt', 'qwen.pt', 'predictions.json']}, **report))


if __name__ == '__main__':
    for op in sys.argv[1:]:
        {'predict': predict, 'score': score}[op]()
