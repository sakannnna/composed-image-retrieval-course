"""Labels used for training or scoring, never needed by the ranker."""
from base import *
def other_pairs(name,d):
    a=defaultdict(list);norm=defaultdict(set)
    fp=S/f'cache/{name}/input.json'
    hashes={}
    if fp.exists():
        raw=read(fp);hashes=dict(zip(raw['ids'],raw['sha256']))
    def key(r):return (r['a'],tuple(re.findall('[a-z0-9]+',r['text'].lower())))
    for r in d['rows']:norm[key(r)].add(r['target'])
    for i,r in enumerate(d['rows']):
        if len(norm[key(r)])==1:a[r['a']].append(i)
    ix={n:i for i,n in enumerate(d['ids'])}
    js=d['j'].tolist()
    for group in a.values():
        for i,j in itertools.combinations(group,2):
            r,s=d['rows'][i],d['rows'][j];u,v=r['target'],s['target']
            if hashes.get(u,u)==hashes.get(v,v):continue
            assert r['group']==s['group']
            yield dict(pair='different',group=r['group'],i=i,j=j,
                slots=[js[q].index(ix[n]) if ix[n] in js[q] else -1 for q,n in [(i,u),(i,v),(j,v),(j,u)]])
def allpairs(name,d):
    return list(wu_pairs(d) if name=='whatsup' else other_pairs(name,d))
