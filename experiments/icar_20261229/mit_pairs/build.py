"""Construct paired requests before computing any scores. No model imports."""
import json
import hashlib
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
S = ROOT.parent / 'scale_20261229'
DATA = S / 'mit/mitval'
HIST = S / 'cache/mitval'
PRE = ROOT / 'cache'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(name, value):
    path = HERE / name
    payload = json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False).encode()
    if path.exists():
        assert path.read_bytes() == payload, f'Changed locked file: {path}'
    else:
        path.write_bytes(payload)


def key(text):
    return hashlib.sha256(('state-pair-v1|' + text).encode()).hexdigest()


def plan():
    by_noun = defaultdict(dict)
    for n, file in read(DATA / 'files.json').items():
        state, noun = Path(file).parent.name.split('_')
        assert state not in by_noun[noun]
        by_noun[noun][state] = n
    assert len(by_noun) == 61 and min(map(len, by_noun.values())) == 3
    source = {}
    for q, y in zip(read(DATA / 'queries.json'), read(DATA / 'labels.json'), strict=True):
        assert q['i'] == y['i'] and q['a'] not in source
        assert by_noun[y['noun']][y['old']] == q['a']
        assert by_noun[y['noun']][y['new']] == y['target']
        assert q['text'] == f"make it {y['new']} instead of {y['old']}"
        source[q['a']] = y['new']
    req, ans = [], {}
    for noun, images in sorted(by_noun.items()):
        states = sorted(images)
        for old, ref in sorted(images.items()):
            i = states.index(source.get(ref, old))
            ring = [s for s in states[i+1:] + states[:i] if s != old]
            goals = [source[ref], ring[0]] if ref in source else ring[:2]
            assert len(set(goals + [old])) == 3
            candidates = sorted([images[s] for s in goals], key=lambda b: key(ref + '|' + b))
            for new in goals:
                text = f'make it {new} instead of {old}'
                token = key(ref + '|' + text)
                req.append(dict(id=token, a=ref, text=text, candidates=candidates))
                ans[token] = dict(noun=noun, original=ref in source, first=new == goals[0],
                                  target=images[new], new=new, old=old)
    req.sort(key=lambda x: x['id'])
    assert len(req) == len(ans) == 990 and len(source) == 468
    assert sum(a['original'] for a in ans.values()) == 936
    assert sum(a['original'] and a['noun'] != 'keyboard' for a in ans.values()) == 932
    return req, ans


def lock():
    req, ans = plan()
    write('requests.json', req)
    write('answers.json', ans)
    inputs = [HERE / x for x in ['设计.md', 'build.py', 'features.py', 'requests.json', 'answers.json']]
    inputs += [ROOT / x for x in ['language.py', 'verify_values.py', 'prepare.py',
                                  'synthetic/lock.json', 'synthetic/run.py']]
    inputs += [PRE / 'mitval_public.pt', PRE / 'phrases.pt', HIST / 'features.pt', HIST / 'attribute.json',
               S / 'attributes.py', S.parent / 'cir_pilot/scripts/train_candidate_ranker.py']
    inputs += [DATA / (x + '.json') for x in ['files', 'queries', 'labels', 'ids', 'paths', 'hashes']]
    write('lock.json', {p.relative_to(S.parent).as_posix(): sha(p) for p in inputs})
    print('Locked', len(ans), 'queries', sha(HERE / 'lock.json'))


def validate():
    for name, digest in read(HERE / 'lock.json').items():
        # Inference does not open label files, even for hash verification.
        p = S.parent / name
        if p.parent != DATA and p.name != 'answers.json':
            assert sha(p) == digest, name


if __name__ == '__main__':
    lock()
