"""CPU-only verification of the published live example. Reads no answer files."""
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import live
from adapt import adapted
from core import build_x, features
from infer import public
from signals import lookup
from base import C, S, O, read, load, sha, torch


def check():
    sample = read(HERE / 'sample.json')
    replay = read(HERE / 'replay.json')
    mixed = read(HERE / 'hybrid.json')
    from read_request import interpret
    assert replay['results'] == sample['results']
    assert replay['qa'] == sample['qa'] and replay['new_phrases'] == sample['new_phrases']
    assert mixed['hybrid']['source_sha'] == sha(HERE.parent / 'read_request.py')
    row, = mixed['results']
    text = row['text']
    assert live.parse(text) == mixed['hybrid']['rules'][0] and live.parse(text)['mode'] != 'scene'
    answer = mixed['hybrid']['fallback'][text]
    assert answer['llm'] == interpret(text, answer['reply']) == row['parse']
    assert row['parse']['subject'] == 'loaf of bread' and row['parse']['relation'] == 'right_of'
    for data, stem in [(mixed, 'hybrid'), (replay, 'replay')]:
        assert data['source_sha'] == sha(HERE.parent / 'live.py')
        page = (HERE / (stem + '.html')).read_text(encoding='utf8')
        assert page == live.render(data)
        for url in re.findall('(?:href|src)="([^"]+)"', page):
            assert (HERE / url).is_file()
    original = read(HERE / 'requests.json')
    page = (HERE / 'sample.html').read_text(encoding='utf8')
    assert sample['source_sha'] == '7aad666e78a4ef81326bafbd480d94260af81cf55246a113da1790d6fd239fd1'
    assert sample['lock_sha'] == sha(O / 'lock.json') and sample['local_lock_sha'] == sha(O / 'post_lock.json')
    assert page == live.render(sample)
    for url in re.findall('(?:href|src)="([^"]+)"', page):
        assert (HERE / url).is_file()
    records = sample['results']
    assert len(records) == len(original) == 3 and all(r['ref'] == 305 for r in records)
    historical = read(S / 'scenes/whatsup/queries.json')
    assert not set(r['text'] for r in historical).intersection(r['text'] for r in records)
    assert original[1]['reference'] == historical[0]['a'] == sample['ids'][305]
    for r, inp in zip(records, original):
        assert r['text'] == inp['text'] and live.parse(r['text']) == r['parse']
        candidates = r['orders']['direct']
        assert len(set(candidates)) == 20 and r['ref'] not in candidates
        for method, order in r['orders'].items():
            scores = r['scores_in_direct_order'][method]
            assert [candidates[i] for i in sorted(range(20), key=lambda i: -scores[i])] == order
    assert records[0]['parse']['change'] == ['subject']
    assert records[1]['parse']['change'] == ['subject', 'position']
    scene = [r['parse'] for r in records[:2]]
    assert live.hybrid_parse([r['text'] for r in records[:2]], scene) == (scene, {})
    assert records[2]['parse']['mode'] == 'free'
    ranks = records[2]['orders']
    assert ranks['generic'] == ranks['learned'] == ranks['local']
    # Independently reconstruct the prior 14 features from the first cached query,
    # then test new scoring against its label-free archival reference outputs.
    cache = load(live.CACHE / 'natural.pt')
    prior = load(live.CACHE / 'features.pt')['vectors']
    ids = sample['ids']
    h = torch.stack([prior[n, 0] for n in ids])[None]
    j, s, cols = build_x(ids, historical[:1], cache['lin'][:1], cache['mag'][:1],
                         cache['raw'], cache['text'][:1], h)
    d, qa = public('whatsup')
    assert ids == d['ids'] == cache['ids']
    x = features(cols, list(cols))
    assert torch.equal(d['j'][:1], j) and torch.allclose(s, d['s'][:1])
    assert torch.allclose(x, d['x'][:1], atol=1e-5)
    d.update(j=j, s=s, x=x, ref=d['ref'][:1], texts=d['texts'][:1])
    ranked = live.scores(d, [live.parse(d['texts'][0])], lookup(), qa, read(O / 'lock.json'), 41)
    frozen = load(O / 'scores/whatsup.pt')['scores']
    frozen.update(load(O / 'scores/whatsup_post.pt'))
    diff = {m: float((v[0] - frozen[m][0, 0]).abs().max()) for m, v in ranked.items()}
    assert max(diff.values()) < 1e-4
    print('3 original demos unchanged, hybrid fallback and local links verified. Max cached score differences', diff)


if __name__ == '__main__':
    check()
