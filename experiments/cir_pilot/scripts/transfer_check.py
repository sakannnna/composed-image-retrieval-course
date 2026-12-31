"""Rebuild direct fusion in float64, check title pairs, file integrity and group counts."""
from transfer_rank import *
from transfer_pairs import kind
from collections import Counter
rs=read(OUT/'rows.json');stats=read(OUT/'summary.json');ext=load_tensor(OUT/'external.pt')
prod=read(EXT/'products.json');ids=ext['ids'];ix={n:i for i,n in enumerate(ids)}
assert ids==[d['id'] for d in prod] and len(set(ids))==len(set(d['title'] for d in prod))==len(set(d['digest'] for d in prod))==3072
for d in prod:assert d['digest']==sha(EXT/'images'/(d['id']+'.jpg'))
assert not set(d['digest'] for d in prod)&{sha(DATA/'images'/(n+'.jpg')) for n in read(PRE/'manifest.json')['ids']}
y=[];changes=Counter();drifts=0;swap=Counter()
for i,r in enumerate(rs):
    a=ix[r['a']];b=ix[r['target']];left=prod[a]['title'].split();right=prod[b]['title'].split()
    diff=[(x,z)for x,z in zip(left,right,strict=True) if x!=z]
    assert len(diff)==1
    old,new=diff[0];assert r['text']==f'replace {old} with {new}' and kind[old]==kind[new]==r['kind']
    pool=np.delete(np.arange(len(ids)),a)
    def score(k):
        x=ext[k][i].double().numpy()[pool];return (x-x.mean())/x.std()
    zsum=score('lin')+score('mag')
    idx=pool[np.argsort(-zsum,kind='stable')[:20]]
    order=[ids[n] for n in idx];direct=r['top']['direct']
    if order!=direct:
        drifts+=1
        assert set(order)==set(direct) and (b not in idx or order.index(ids[b])==direct.index(ids[b]))
    assert [ids[n] for n in ext['j'][i].tolist()]==direct
    for k,lst in r['top'].items():
        assert set(lst)==set(direct) and len(lst)==20
        for cutoff in [1,5,10,20]:changes[k,cutoff]+=int(r['target'] in lst[:cutoff])
    y.append([r['ranks'][k] for k in ['direct','full']])
for k,c in stats['counts'].items():assert c==[changes[k,n] for n in [1,5,10,20]]
y=np.array(y);p=(y<=5).reshape(-1,2,2).sum(1)
cohorts={}
for name,mask in [('color',[r['kind']=='color' for r in rs]),('other',[r['kind']!='color' for r in rs])]:
    v=y[mask];d=(v[:,1]<=5).astype(int)-(v[:,0]<=5).astype(int)
    cohorts[name]=dict(n=len(v),hits=(v<=5).sum(0).tolist(),won=int(sum(d>0)),lost=int(sum(d<0)))
info=dict(float64_order_differences=drifts,bidirectional5={k:np.bincount(p[:,i],minlength=3).tolist() for i,k in enumerate(['direct','full'])},cohorts=cohorts,models_checked=list(stats['counts']),queries_checked=len(rs))
print(info);save(OUT/'check.json',info)
