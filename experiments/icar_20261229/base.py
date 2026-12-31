"""Frozen historical inputs. All outputs stay under this experiment."""
import csv, json, hashlib, sys, os, itertools, re
from collections import defaultdict, Counter
from pathlib import Path
import torch, numpy as np
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
S=ROOT.parent/'scale_20261229'
P=ROOT.parent/'cir_pilot'
D=P/'data/whatsup_paired_transfer_20261126'
O=ROOT/'results'
C=ROOT/'cache'
SEEDS=list(range(41,46))
TEST=['whatsup','cirrval','macir','mitval','zapval','pants','skirts','shirt']
for folder in (C,O):folder.mkdir(exist_ok=True)
torch.set_num_threads(3)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,x):
    assert p.resolve().is_relative_to(ROOT)
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    if p.suffix=='.csv':
        with tmp.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in x for k in r)))
            w.writeheader();w.writerows(x)
    elif p.suffix=='.pt':torch.save(x,tmp)
    else:tmp.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
    tmp.replace(p)
def data(name):return load(S/f'cache/{name}.pt')
def base(x,s,seed,tag='human_balanced'):
    p=S/f'models/{tag}_{seed}.pt'
    hashes=read(S/'results/general/lock.json')['models']
    if p.stem in hashes:assert sha(p)==hashes[p.stem]
    ck=load(p);w=ck['weights']
    z=((x-ck['mu'])/ck['sd']).clamp(-5,5)
    return 3*s+F.linear(F.linear(z,w['net.0.weight'],w['net.0.bias']).tanh(),w['net.2.weight']).squeeze(-1)
def rank(score,y):
    order=score.argsort(dim=-1,descending=True,stable=True)
    return torch.where(y<0,21,(order==y[...,None]).long().argmax(-1)+1)
def z(x):return (x-x.mean(-1,keepdim=True))/x.std(-1,unbiased=False,keepdim=True).clamp_min(1e-6)
def indices(d):
    ix={n:i for i,n in enumerate(d['ids'])}
    return torch.tensor([ix[r['a']] for r in d['rows']])
def historical(name):
    return rows(S/f'results/general/ranks/{name}.csv')
def check_history(hist,d,score,tag):
    assert [int(r[tag]) for r in hist]==rank(score,d['y']).tolist()
def wu_pairs(d):
    ix={n:i for i,n in enumerate(d['ids'])}
    by=defaultdict(dict)
    for i,r in enumerate(d['rows']):by[r['a']][r['kind']]=i
    assert len(by)==400 and all(len(v)==3 for v in by.values())
    lists=d['j'].tolist()
    for k,l in [('object','both'),('position','both'),('object','position')]:
        for ref,g in by.items():
            i,j=g[k],g[l]
            a,b=[ix[d['rows'][q]['target']] for q in (i,j)]
            assert a!=b
            yield dict(pair=k+'_'+l,group=d['rows'][i]['group'],i=i,j=j,
                slots=[lists[q].index(t) if t in lists[q] else -1 for q,t in [(i,a),(i,b),(j,b),(j,a)]])
def detail(pairs,score,y):
    y1=rank(score,y).tolist()
    s=score.tolist()
    for p in pairs:
        i,j=p['i'],p['j'];a,b,c,d=p['slots']
        full=min(a,b,c,d)>=0
        out=dict(**p,own=int(min(a,c)>=0),eligible=int(full),r_i=y1[i],r_j=y1[j],
                 both1=int(max(y1[i],y1[j])==1),both5=int(max(y1[i],y1[j])<=5))
        if full:
            m=s[i][a]-s[i][b];n=s[j][c]-s[j][d]
            out.update(margin_i=m,margin_j=n,ok=int(m>0 and n>0),tie=int(not(m and n)),
                 prefer_i=int(m>0 and n<0),prefer_j=int(m<0 and n>0),reverse=int(m<0 and n<0),
                 wrong_i=int(m<0),wrong_j=int(n<0))
        yield out
def summary(items):
    return {k:sum(p.get(k,0) for p in items) for k in 'own eligible both1 both5 ok tie prefer_i prefer_j reverse wrong_i wrong_j'.split()}
