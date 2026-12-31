from transfer_rank import *
from collections import Counter
def evaluate():
    manifest=read(EXT/'manifest.json')
    assert manifest['queries']==sha(EXT/'queries.json') and manifest['labels']==sha(EXT/'labels.json')
    rs=read(OUT/'predictions.json');ys=read(EXT/'labels.json');ids=set(read(EXT/'ids.json'));qs=read(EXT/'queries.json')
    rows=[];products={r['id']:r for r in read(EXT/'products.json')}
    for r,y,q in zip(rs,ys,qs,strict=True):
        assert all(r[k]==v for k,v in q.items()) and y['i']==r['i']
        a,t=r['a'],y['target'];assert a!=t and a in ids and t in ids
        assert qs[y['i']^1]['a']==t and ys[y['i']^1]['target']==a
        assert products[a]['title'].split()!=products[t]['title'].split()
        ranks={}
        for m,o in r['top'].items():
            assert len(o)==len(set(o))==20 and a not in o and set(o)==set(r['top']['direct']) and set(o)<=ids
            ranks[m]=o.index(t)+1 if t in o else 21
        rows.append(dict(**r,target=t,kind=y['kind'],pair=y['pair'],ranks=ranks))
    n=len(rows);assert len(set(r['a'] for r in rows))==n
    groups=[r['pair'] for r in rows];assert len(set(groups))*2==n
    values={m:np.array([r['ranks'][m] for r in rows]) for m in rows[0]['ranks']}
    assert all(np.array_equal(x<=20,values['direct']<=20) for x in values.values())
    changes={};strata={}
    for k in (1,5,10):
        for name in ['direct','no_gap','no_attr','scores']:
            d=(values['full']<=k).astype(int)-(values[name]<=k).astype(int)
            changes[f'{name}_to_full@{k}']=dict(won=int(sum(d>0)),lost=int(sum(d<0)),pp=round(float(100*d.mean()),3),ci=interval(d,groups))
    for f in sorted(set(r['kind'] for r in rows)):
        mask=np.array([r['kind']==f for r in rows])
        strata[f]=dict(n=int(sum(mask)),counts={m:counts(v[mask]) for m,v in values.items()})
    result=dict(n=n,pairs=len(set(groups)),gallery=len(ids),counts={m:counts(v) for m,v in values.items()},changes=changes,strata=strata,
        sha={f:sha(OUT/f) for f in ['predictions.json','full.pt','train.json','split.json']})
    print(result['counts'],result['changes']['direct_to_full@5'],strata)
    save(OUT/'summary.json',result);save(OUT/'rows.json',rows)
if __name__=='__main__':evaluate()
