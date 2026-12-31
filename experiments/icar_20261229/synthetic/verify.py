"""Independently check stored margins and pair outcomes without refitting or invoking a model."""
from collections import defaultdict
import math
import re

from extract import HERE, DATA, PREV, read, write, digest


def main():
    frozen = read(HERE / 'lock.json')
    pred = read(HERE / 'predictions.json')
    stats = read(HERE / 'results.json')
    answers = read(DATA / 'answers.json')
    for f, sha in frozen['sha'].items():
        assert digest(HERE / f) == sha
    assert pred['lock'] == digest(HERE / 'lock.json')
    assert stats['predictions_sha'] == digest(HERE / 'predictions.json')
    assert stats['history_sha'] == digest(PREV / 'predictions.json')
    assert stats['answers_sha'] == digest(DATA / 'answers.json')
    assert len(set(frozen['train_qids'])) == 288
    assert set(frozen['train_qids']).isdisjoint({p['qid'] for p in pred['rows']})
    h, c, q, _ = frozen['scale']
    wk, wd, wc, wq = frozen['models']['full']['weights']
    a, b, d, e = wk/h, wd/(3*h), wc/(3*c), wq/(3*q)
    pairs = defaultdict(list)
    failures = []
    for i, p in enumerate(pred['rows']):
        assert p['split'] == 'test'
        ans = answers[p['qid']]
        pairs[ans['pair']].append(i)
        pos = p['candidates'].index(ans['target'])
        first, second = p['raw'][pos], p['raw'][1-pos]
        contributions = dict(keep=0., change=0., clip=0., qwen=0.)
        for j, (x, y) in enumerate(zip(first, second)):
            if j and p['instruction'].endswith(' kept the same.'):
                contributions['keep'] += (x[0]-y[0])*a
            else:
                contributions['change'] -= (x[0]-y[0])*b
                contributions['clip'] += (x[1]-y[1])*d
                contributions['qwen'] += (x[2]-y[2])*e
        margin = sum(contributions.values())
        assert math.isclose(margin, p['scores']['full_fit'][pos] - p['scores']['full_fit'][1-pos], abs_tol=1e-12)
        assert math.isclose(margin, stats['methods']['full_fit']['margins'][i], abs_tol=1e-12)
        if margin <= 0:
            failures.append(dict(qid=p['qid'], instruction=p['instruction'], contributions=contributions,
                                 margin=margin))
    assert len(pairs) == 96 and all(len(v) == 2 for v in pairs.values())
    successful = {}
    for k, m in stats['methods'].items():
        ok = {key for key, ii in pairs.items() if min(m['margins'][j] for j in ii) > 0}
        assert len(ok) == m['totals']['pairs']
        successful[k] = ok
    active = successful['full_fit']
    comparisons = {k: dict(gained=sorted(active - old), lost=sorted(old - active))
                   for k, old in successful.items()}
    links = re.findall(r'\]\(([^)]+)\)', (HERE / 'README.md').read_text(encoding='utf-8'))
    write('verified.json', dict(test_n=len(pred['rows']), pairs=len(pairs), successful=len(active),
          comparisons=comparisons, failures=failures, results_sha=digest(HERE / 'results.json')))
    assert all((HERE / link).exists() for link in links)
    print(len(pred['rows']), 'margins checked,', len(active), 'pairs correct,', len(links), 'links valid')


if __name__ == '__main__':
    main()
