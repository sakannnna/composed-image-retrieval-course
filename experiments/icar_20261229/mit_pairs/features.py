"""Freeze label-free CLIP and single-image VQA evidence before scoring."""
import os
import sys
import time
from build import HERE, ROOT, PRE, HIST, S, sha, read, validate

sys.path.insert(0, str(ROOT))
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
from base import load, save, torch, P
from language import parse


def jobs():
    validate()
    rows = read(HERE / 'requests.json')
    assert all(set(r) == {'id', 'a', 'text', 'candidates'} for r in rows)
    assert all(len(set(r['candidates'] + [r['a']])) == 3 for r in rows)
    parsed = {r['text']: parse(r['text']) for r in rows}
    assert all(p['positive'] and p['keep'] == ['subject'] for p in parsed.values())
    return rows, {s: p['positive'] for s, p in parsed.items()}


@torch.inference_mode()
def clip():
    _, phrases = jobs()
    p = HERE / 'clip.pt'
    if p.exists():
        assert load(p)['lock'] == sha(HERE / 'lock.json')
        return
    from prepare import encode
    sys.path.insert(0, str(P / 'scripts'))
    from train_candidate_ranker import encode_captions
    t = time.monotonic()
    prior = load(PRE / 'phrases.pt')
    bank = dict(zip(prior['lex'], prior['x'], strict=True))
    need = sorted(set(phrases.values()) | set(phrases))
    missing = [s for s in need if s not in bank]
    if missing:
        bank.update(zip(missing, encode(missing), strict=True))
    bare = encode_captions(sorted(phrases))
    out = torch.stack([bank[s] for s in need])
    assert all(torch.allclose(v.norm(dim=1), torch.ones(len(v)), atol=1e-5) for v in (bare, out))
    save(p, dict(lex=need, vectors=out, sentences=sorted(phrases), plain=bare,
                 reused=len(need)-len(missing), seconds=time.monotonic()-t, lock=sha(HERE / 'lock.json')))
    print('CLIP vectors', len(need), 'bare', len(phrases), 'reused', len(need)-len(missing))


@torch.inference_mode()
def qwen():
    rows, phrases = jobs()
    from verify_values import Judge, Reader, PROMPT
    from gc import collect
    public = read(HIST / 'input.json')
    paths = {n: S / 'mit/images' / (n + '.jpg') for n in public['ids']}
    assert [sha(p) for p in paths.values()] == public['sha256']
    ids = sorted(paths)
    assert set(ids) == {n for r in rows for n in r['candidates']}
    sig = sha(HERE / 'lock.json')
    p = HERE / 'qwen.pt'
    if p.exists():
        assert load(p)['lock'] == sig
        return
    t = time.monotonic()
    prior = load(HIST / 'features.pt')
    att = read(HIST / 'attribute.json')
    assert att['job_sha'] == prior['signature']
    h = {n: v for (n, field), v in prior['vectors'].items() if field == 0}
    missing = [n for n in ids if n not in h]
    if missing:
        probe = Reader([att['fields'][0]])
        block = probe.block(missing, paths, [(n, 0) for n in missing])
        h.update({n: v for (n, _), v in block.items()})
        del probe
        collect()
        torch.cuda.empty_cache()
    assert len(missing) == 4 and set(h) == set(ids)
    lex = sorted(set(phrases.values()))
    ix = {w: i for i, w in enumerate(lex)}
    tasks = sorted({(n, ix[phrases[r['text']]]) for r in rows for n in r['candidates']})
    print('Qwen jobs', len(tasks), 'missing subject', len(missing), flush=True)
    judge = None
    scores = {}
    for i in range(0, len(ids), 96):
        part = HERE / f'qa_{i}.pt'
        if not part.exists():
            if judge is None:
                judge = Judge(lex)
            block = judge.chunk(ids[i:i+96], paths, tasks, 12)
            save(part, dict(lock=sig, scores=block))
        raw = load(part)
        assert raw['lock'] == sig
        scores.update(raw['scores'])
        print(i, len(scores), time.monotonic()-t, flush=True)
    assert set(scores) == set(tasks)
    save(p, dict(ids=ids, h=torch.stack([h[n] for n in ids]), missing=missing,
                 qa={(n, lex[i]): v for (n, i), v in scores.items()}, prompt=PROMPT,
                 seconds=time.monotonic()-t, lock=sig))


if __name__ == '__main__':
    {'clip': clip, 'qwen': qwen}[sys.argv[1]]()
