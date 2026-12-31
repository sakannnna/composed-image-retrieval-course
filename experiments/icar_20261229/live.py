"""Run new instructions on the 400-photo gallery, with no answer inputs."""
import argparse
import gc
import html
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
ROOT = Path(__file__).resolve().parent
DEMO = ROOT / 'demo'
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from base import S, P, D, C, O, load, read, save, sha
from language import parse

CACHE = S / 'cache/whatsup'


def requests(args, ids):
    if args.batch:
        if args.ref is not None or args.text is not None:
            raise ValueError('Use --batch or --ref and --text.')
        items = read(args.batch)
    else:
        items = [dict(reference=args.ref, text=args.text)]
    if not isinstance(items, list) or not items:
        raise ValueError('Expected a non-empty JSON array.')
    refs, texts = [], []
    for item in items:
        if not isinstance(item, dict) or set(item) != {'reference', 'text'}:
            raise ValueError('Each request must contain only reference and text.')
        ref = str(item['reference'])
        if ref.isdecimal() and 0 <= int(ref) < len(ids):
            index = int(ref)
        elif ref in ids:
            index = ids.index(ref)
        else:
            raise ValueError('Use a gallery ID or a zero-based index from 0 to 399.')
        t = item['text']
        if not isinstance(t, str) or not t.strip():
            raise ValueError('Please supply a nonempty English instruction.')
        refs.append(index)
        texts.append(t.strip())
    return refs, texts


def interpret_worker():
    from read_request import generate, interpret
    texts = json.load(sys.stdin)
    replies = generate(texts)
    print(json.dumps([dict(reply=r, llm=interpret(t, r)) for t, r in zip(texts, replies, strict=True)]))


def hybrid_parse(texts, rules):
    pending = list(dict.fromkeys(t for t, p in zip(texts, rules) if p['mode'] != 'scene'))
    extra = {}
    if pending:
        args = [str(P / '.vlm-venv/Scripts/python.exe'), '-B', '-X', 'utf8',
                str(Path(__file__).resolve()), '--interpret']
        process = subprocess.run(args, text=True, encoding='utf8', input=json.dumps(pending),
                                 stdout=subprocess.PIPE, check=True,
                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        extra = dict(zip(pending, json.loads(process.stdout.strip().splitlines()[-1]), strict=True))
    return [extra.get(t, {}).get('llm') or p for t, p in zip(texts, rules)], extra


@torch.inference_mode()
def judge_worker():
    # This component needs the project's other Transformers environment.
    from verify_values import Judge
    jobs = json.load(sys.stdin)
    ids = set(read(S / 'scenes/whatsup/ids.json'))
    assert all(n in ids and isinstance(t, str) and t for n, t in jobs)
    names = sorted({n for n, _ in jobs})
    values = sorted({v for _, v in jobs})
    paths = {n: D / 'images' / n for n in names}
    assert all(sha(p) == n.split('.')[0] for n, p in paths.items())
    ix = {v: i for i, v in enumerate(values)}
    tasks = [(n, ix[v]) for n, v in jobs]
    reader = Judge(values)
    scores = {}
    for start in range(0, len(names), 96):
        scores.update(reader.chunk(names[start:start+96], paths, tasks, 12))
    print(json.dumps([scores[k] for k in tasks], allow_nan=False))


def update_qa(d, parsed):
    from verify_values import goals
    tasks = sorted({(d['ids'][idx], term) for p, shortlist in zip(parsed, d['j'].tolist())
                    if p['mode'] == 'scene' for idx in shortlist for term in goals(p) if term})
    if not tasks:
        return {}, dict(requested=0, reused=0, queried=0)
    cache = C / 'whatsup_qa.pt'
    assert sha(cache) == read(O / 'predictions.json')['records']['whatsup']['qa']
    qa = load(cache)
    missing = [k for k in tasks if k not in qa]
    if missing:
        python = P / '.vlm-venv/Scripts/python.exe'
        process = subprocess.run([str(python), '-B', '-X', 'utf8', str(Path(__file__).resolve()), '--judge'],
                                 text=True, encoding='utf8', input=json.dumps(missing),
                                 stdout=subprocess.PIPE, check=True,
                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        qa.update(zip(missing, json.loads(process.stdout.strip().splitlines()[-1]), strict=True))
    return qa, dict(requested=len(tasks), reused=len(tasks)-len(missing), queried=len(missing))


@torch.inference_mode()
def retrieve(ids, refs, texts, emb, parsed):
    from core import build_x, features
    from train_lincir_adapter import Retriever
    from magiclens_fashion_run import CONVERTED, load_model, query_features
    from verify_values import goals
    assert CONVERTED.is_file(), 'Converted MagicLens weights must already exist.'
    offsets = range(0, len(ids), 384)
    raw = torch.cat([load(CACHE / f'clip_{i}.pt') for i in offsets])
    image, index = [torch.cat(chunks) for chunks in zip(*(load(CACHE / f'magic_{i}.pt') for i in offsets))]
    assert raw.shape == index.shape == image.shape == (400, 768)
    model = Retriever()
    # The frozen CLIP layers inside the LinCIR wrapper have zero adapter updates.
    # Share their one load for full text embeddings and previously unseen phrases.
    def clip_encode(batch):
        out = []
        for start in range(0, len(batch), 16):
            toks = model.tokenizer(batch[start:start+16], padding='max_length', truncation=True,
                                   max_length=77, return_tensors='pt').input_ids.cuda()
            out.append(F.normalize(model.text(input_ids=toks).text_embeds.float(), dim=-1).cpu())
        return torch.cat(out)
    words = sorted({w for p in parsed for w in [p['positive'], p['negative'], *goals(p)] if w and w not in emb})
    if words:
        emb.update(zip(words, clip_encode(['a photo of ' + w for w in words]), strict=True))
    caption = clip_encode(texts)
    q = []
    for start in range(0, len(texts), 24):
        batch = [t.replace('$', ' dollars ') for t in texts[start:start+24]]
        q.append(model.predict(*model.prefix(raw[refs[start:start+24]], batch)).cpu())
    lin = torch.cat(q) @ F.normalize(raw, dim=-1).T
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model = load_model('cuda')
    vectors, _ = query_features(model, image, refs, texts)
    mag = vectors @ index.T
    del model
    gc.collect()
    torch.cuda.empty_cache()
    prior = load(CACHE / 'features.pt')
    assert prior['signature'] == read(CACHE / 'attribute.json')['job_sha']
    h = torch.stack([prior['vectors'][n, 0] for n in ids]).unsqueeze(0)
    queries = [dict(a=ids[r], guard=0) for r in refs]
    j, s, columns = build_x(ids, queries, lin, mag, raw, caption, h)
    assert list(columns) == ['lin', 'magic', 'lin_local', 'magic_local', 'lin_rank', 'magic_rank',
                             'gap', 'rank_gap', 'both', 'image', 'edit', 'change', 'guard', 'available']
    x = features(columns, list(columns))
    assert x.shape == (len(texts), 20, 14) and torch.isfinite(x).all()
    assert (j.sort(dim=1).values.diff(dim=1) > 0).all() and (j != torch.tensor(refs)[:, None]).all()
    fields = load(C / 'wu.pt')
    assert fields['ids'] == ids
    d = dict(profile='tabletop', ids=ids, raw=F.normalize(raw.float(), dim=-1), x=x, s=s, j=j,
             ref=torch.tensor(refs), texts=texts, fields=fields['h'])
    return d, words


def scores(d, parsed, emb, qa, cfg, seed):
    from adapt import adapted
    from infer import build, rankers
    scores = {k: torch.empty_like(d['s']) for k in ['direct', 'base', 'generic', 'learned', 'local']}
    for scene in (True, False):
        take = [i for i, p in enumerate(parsed) if (p['mode'] == 'scene') == scene]
        if not take:
            continue
        subset = dict(d, texts=[d['texts'][i] for i in take])
        for k in ('j', 'x', 's', 'ref'):
            subset[k] = d[k][take]
        f, signals = build(subset, emb, qa if scene else None, cfg)
        result = rankers(subset, f, signals, cfg, seed)
        result['local'] = result['generic'] + adapted(subset, emb, qa, cfg)['local'] if scene else result['generic']
        for k in scores:
            scores[k][take] = result[k]
    assert all(torch.isfinite(v).all() for v in scores.values())
    return scores


def render(output):
    def photo(idx, label):
        name = output['ids'][idx]
        path = '../../cir_pilot/data/whatsup_paired_transfer_20261126/images/' + name
        return (f'<figure><a href="{path}"><img src="{path}" alt="图库第 {idx} 号照片"></a>'
                f'<figcaption>{label} · {idx}</figcaption></figure>')
    parts = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>实拍检索试用</title>
    <style>body{font:16px/1.5 "Segoe UI",sans-serif;color:#183333;background:#faf9f5;margin:4vw auto;
    max-width:1100px;padding:0 20px}section{padding:12px 0 25px;border-top:1px solid #a2bcb6}
    h1{font-size:26px}h2{font-size:19px}p{color:#46615e}div{display:grid;gap:14px;
    grid-template-columns:repeat(auto-fit,minmax(min(210px,100%),1fr))}figure{margin:0}img{width:100%;
    display:block;aspect-ratio:4/3;object-fit:contain;background:#edece7}figcaption{margin:6px 0 12px}
    summary{cursor:pointer;color:#056453;padding:8px 0}</style>
    <h1>实拍检索 · 同一张参考图，换一句要求</h1>
    <p>400 张照片，每问排除参考图后取 20 张。点击照片可查看原图。下方只展示预测，未做正确性标注。</p>''']
    for n, row in enumerate(output['results'], 1):
        ranks = row['orders']
        route = ('按物体、位置、家具核验' if row['parse']['mode'] == 'scene'
                 else '通用重排，后两列沿用通用分数')
        parts.append(f'<section><h2>{n}. {html.escape(row["text"])}</h2><p>{route}</p><div>')
        parts.append(photo(row['ref'], '参考图'))
        for method, label in [('base', '旧跨域首位'), ('learned', '训练尺度首位'), ('local', '题内尺度首位')]:
            parts.append(photo(ranks[method][0], label))
        parts.append('</div><details><summary>展开三种排序的前五名</summary>')
        for method, label in [('base', '旧跨域'), ('learned', '训练尺度'), ('local', '题内尺度')]:
            parts.append(f'<h3>{label}</h3><div>')
            parts.extend(photo(i, f'第 {r} 名') for r, i in enumerate(ranks[method][:5], 1))
            parts.append('</div>')
        parts.append('</details></section>')
    return ''.join(parts) + '</html>'


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref', help='Gallery ID or zero-based index')
    parser.add_argument('--text', help='English edit request')
    parser.add_argument('--batch', type=Path, help='Array of objects containing reference and text')
    parser.add_argument('--seed', type=int, choices=range(41, 46), default=41)
    parser.add_argument('--hybrid', action='store_true', help='Try text-only Qwen when scene parsing fails')
    parser.add_argument('--name', default='trial_' + time.strftime('%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.name):
        parser.error('Choose a filename using letters, numbers, - or _ only.')
    path = DEMO / (args.name + '.json')
    page = path.with_suffix('.html')
    if path.exists() or page.exists():
        parser.error('Choose another --name to keep the previous result.')
    ids = read(S / 'scenes/whatsup/ids.json')
    assert len(ids) == len(set(ids)) == 400
    refs, texts = requests(args, ids)
    from adapt import adapted
    from signals import lookup
    cfg = read(O / 'lock.json')
    for name, expected in {**cfg['code'], **read(O / 'post_lock.json')}.items():
        assert sha(ROOT / name) == expected, name
    assert sha(C / 'phrases.pt') == cfg['phrases'] and sha(S / 'results/general/lock.json') == cfg['old']
    assert read(CACHE / 'input.json')['ids'] == ids
    start = time.perf_counter()
    rules = [parse(t) for t in texts]
    parsed, extra = hybrid_parse(texts, rules) if args.hybrid else (rules, {})
    parsed_at = time.perf_counter()
    emb = lookup()
    d, new = retrieve(ids, refs, texts, emb, parsed)
    mid = time.perf_counter()
    print('shortlists ready', len(texts), 'new phrases', len(new), flush=True)
    qa, counts = update_qa(d, parsed)
    if args.hybrid:
        from unittest.mock import patch
        import signals
        # Bind each row's resolution for both the generic and field scorers.
        with patch.object(signals, 'parse', lambda i: parsed[i]):
            result = scores(dict(d, texts=list(range(len(texts)))), parsed, emb, qa, cfg, args.seed)
    else:
        result = scores(d, parsed, emb, qa, cfg, args.seed)
    records = []
    for i, t in enumerate(texts):
        orders = {k: d['j'][i, v[i].argsort(descending=True, stable=True)].tolist()
                  for k, v in result.items()}
        assert orders['direct'] == d['j'][i].tolist()
        assert all(set(order) == set(orders['direct']) for order in orders.values())
        records.append(dict(ref=refs[i], text=t, parse=parsed[i], orders=orders,
                            scores_in_direct_order={k: v[i].tolist() for k, v in result.items()}))
        print(i, 'ref', refs[i], parsed[i]['mode'], {k: v[:3] for k, v in orders.items()})
    payload = dict(seed=args.seed, ids=ids, results=records, new_phrases=new, qa=counts,
                   seconds=dict(retrieve=mid-start, rerank=time.perf_counter()-mid),
                   lock_sha=sha(O / 'lock.json'), local_lock_sha=sha(O / 'post_lock.json'),
                   source_sha=sha(Path(__file__)))
    if args.hybrid:
        payload['seconds'].update(parse=parsed_at-start, retrieve=mid-parsed_at)
        payload['hybrid'] = dict(source_sha=sha(ROOT / 'read_request.py'), rules=rules, fallback=extra)
    save(path, payload)
    page.write_text(render(payload), encoding='utf8')
    print(path, page, counts, sep='\n')


if __name__ == '__main__':
    if sys.argv[1:] == ['--judge']:
        judge_worker()
    elif sys.argv[1:] == ['--interpret']:
        interpret_worker()
    else:
        main()
