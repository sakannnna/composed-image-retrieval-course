"""Independently verify output membership, ranks, overlap and matched-budget controls."""
from recall_index import *
import numpy as np
from collections import Counter
torch.set_num_threads(4)
ids,rs=inputs();s=read(D/'summary.json');rows=read(D/'rows.json')
caps=read(DATA/'cap.toptee.val.json');ix={n:i for i,n in enumerate(ids)}
lists=torch.load(D/'lists.pt',map_location='cpu',weights_only=True)
prev=read(O/'ranks.json')
assert len(rows)==len(rs)==len(prev)==1851
assert len(set(ids))==5241
for n in ids:assert (DATA/'images'/(n+'.jpg')).is_file()
freq=Counter();orig=Counter();wins=Counter();counts=Counter();sizes=[];cases={}
for i,(r,p,b) in enumerate(zip(rows,rs,prev,strict=True)):
    t=r['target'];assert r['i']==p['i']==b['i'] and t==caps[r['i']]['target'] and t!=r['a']
    assert p['caps']==caps[r['i']]['captions'] and r['a']==caps[r['i']]['candidate']
    for k,mat in lists.items():
        names=[ids[u] for u in mat[i].tolist()]
        assert len(names)==len(set(names)) and r['a'] not in names and names[:20]==r['top'][k]
        assert r['ranks'][k]==(names.index(t)+1 if t in names else None)
        for j in [1,5,10,20,50,100]:
            if j<=len(names):counts[k,j]+=int(t in names[:j])
    for k in ['lin','paired','keep','joint']:
        key='lin' if k=='lin' else 'lin_'+k
        if b['ranks'][k]<=20:assert b['ranks'][k]==r['ranks'][key]
    for k in ['lin','rrf']:
        if r['guard']==None:assert r['top'][k]==r['top'][k+'_attr']
    a=set(r['top']['lin']);m=set(r['top']['magic']);u=a|m
    sizes.append(len(a&m))
    freq['both' if t in a&m else 'lin_only' if t in a else 'magic_only' if t in m else 'neither']+=1
    for k in ['lin','magic','rrf']:
        pool=[ids[u] for u in lists[k][i].tolist()]
        orig[k+'_at_union_size']+=int(t in pool[:len(u)])
        orig[k+'_40']+=int(t in pool[:40])
    orig['union']+=int(t in u)
    for x,y in [('lin','rrf'),('rrf','rrf_attr'),('lin','magic')]:
        side='win' if t in r['top'][y] and t not in r['top'][x] else 'loss' if t not in r['top'][y] and t in r['top'][x] else ''
        if side:
            key=x+'->'+y
            wins[key,side]+=1
            cases.setdefault(key+'_'+side,[]).append(r['i'])
    for x,y in [('lin','rrf'),('rrf','rrf_attr')]:
        j=x+'_joint';k=y+'_joint'
        for name,u1,u2 in [('new',x,y),('lost',y,x)]:
            if t not in r['top'][u1] and t in r['top'][u2]:
                for cutoff in [1,5,10]:
                    orig[x+'->'+y+'_'+name+'_'+str(cutoff)]+=int(t in r['top'][u2+'_joint'][:cutoff])
assert dict(freq)==s['overlap']
for k,vals in s['counts'].items():assert vals==[counts[k,j] for j in [1,5,10,20,50,100][:len(vals)]]
for (key,side),n in wins.items():assert s['changes'][key+'@20']['won' if side=='win' else 'lost']==n
v=dict(mean_intersection=float(np.mean(sizes)),median_intersection=float(np.median(sizes)),control=dict(orig),cases=cases,sha256={f:sha(D/f) for f in ['rows.json','lists.pt','summary.json','magic.pt','queries.pt','qwen.pt']})
save(D/'check.json',v)
print('validated',len(rows),len(lists),v['mean_intersection'],orig)
