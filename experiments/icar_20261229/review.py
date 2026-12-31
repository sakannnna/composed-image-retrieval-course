"""Rebuild the shortlist in float64, recover all top-20 scores and verify historical ranks."""
from base import *
def review():
    d=data('whatsup');g=load(S/'cache/whatsup/natural.pt')
    ids=d['ids'];assert g['ids']==ids
    manifest=read(D/'manifest.json')['images']
    ix={n:i for i,n in enumerate(ids)}
    refs=indices(d).numpy()
    for r in d['rows']:
        a,b=map(manifest.get,(r['a'],r['target']))
        assert a['anchor']==b['anchor']
        assert (a['subject']!=b['subject'],a['relation']!=b['relation'])==dict(object=(1,0),position=(0,1),both=(1,1))[r['kind']]
    def norm(x):
        x=x.numpy().astype('float64');x[np.arange(len(x)),refs]=np.nan
        return (x-np.nanmean(x,1,keepdims=True))/np.nanstd(x,1,keepdims=True)
    scores=(norm(g['lin'])+norm(g['mag']))/2
    j=np.argsort(-scores,axis=1,kind='stable')[:,:20]
    assert np.array_equal(j,d['j'].numpy()) and np.array_equal(j,g['j'].numpy())
    assert np.allclose(np.take_along_axis(scores,j,1),d['s'].numpy(),atol=2e-5)
    assert all((v.index(ix[r['target']]) if ix[r['target']] in v else -1)==a for v,r,a in zip(j.tolist(),d['rows'],d['y'].tolist()))
    hist=historical('whatsup')
    assert [(r['a'],r['target']) for r in hist]==[(r['a'],r['target']) for r in d['rows']]
    pairs=list(wu_pairs(d));allrows=[];summ=[]
    for tag in ['direct','old678','all_sources','human_balanced']:
        for seed in ([0] if tag=='direct' else SEEDS):
            score=d['s'] if not seed else base(d['x'],d['s'],seed,tag)
            check_history(hist,d,score,f'{tag}_{seed}' if seed else 'initial')
            for k,grp in itertools.groupby(detail(pairs,score,d['y']),lambda r:r['pair']):
                vals=list(grp);meta=dict(method=tag,seed=seed,pair=k)
                allrows.extend(dict(**r,seed=seed,method=tag) for r in vals)
                result=dict(**meta,groups=len({p['group'] for p in vals if p['eligible']}),**summary(vals))
                summ.append(result)
                if k=='object_both':print(result)
    save(O/'review.csv',summ);save(O/'review_pairs.csv',allrows)
if __name__=='__main__':review()
