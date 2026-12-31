"""Candidate-only scoring. The official target and audit labels enter after sorting."""
from top20 import *
import torch,numpy as np
from collections import Counter
from summarize_validation_statistics import components
METHODS=['lin','paired','goal','keep','joint','image']
def points(x):
    x=np.asarray(x)
    diff=x[:,None]-x[None,:]
    return ((diff>0).sum(1)+.5*((diff==0).sum(1)-1))/max(len(x)-1,1)
def order(row,sv=None,image=None):
    p=points(row['paired'])
    g=np.mean([points(x) for x in row['goal']],axis=0) if row['goal'] else p
    s=points(sv) if sv is not None else p
    im=points(image) if image is not None and sv is not None else p
    def sort(score):return np.argsort(-np.round(score,12),kind='stable').tolist()
    # Missing terms revert to the paired scorer. No fit on this split.
    return dict(lin=list(range(len(p))),paired=sort(p),goal=sort(.85*p+.15*g),keep=sort(.85*p+.15*s),
                joint=sort(.70*p+.15*g+.15*s),image=sort(.70*p+.15*g+.15*im))
def interval(delta,groups):
    _,g=np.unique(groups,return_inverse=True);n=len(set(g))
    sums=np.bincount(g,weights=delta);counts=np.bincount(g)
    rng=np.random.default_rng(20261209)
    vals=[]
    for j in range(20):
        ids=rng.integers(n,size=(500,n))
        vals.extend((100*sums[ids].sum(1)/counts[ids].sum(1)).tolist())
    return np.quantile(vals,[.025,.975]).round(3).tolist()
def rank():
    torch.set_num_threads(4)
    rs=read(O/'shortlist.json');initial=read(O/'initial.json')
    assert initial['sig']==sha(O/'shortlist.json')
    vec=torch.load(O/'features.pt',weights_only=True,map_location='cpu')
    assert vec['signature']==initial['tasks']==sha(O/'tasks.json')
    bank=vec['vectors']
    data=torch.load(PRE/'gallery.pt',weights_only=True,map_location='cpu')
    raw=torch.nn.functional.normalize(data['raw'],dim=-1);lookup={n:i for i,n in enumerate(data['ids'])}
    times=[]
    for r in rs:
        t=time.perf_counter()
        f=r['guard'];ns=[r['a'],*r['ids']]
        if f is not None:
            h=torch.stack([bank[n,f] for n in ns]);sv=(h[1:]@h[0]).numpy()
            assert np.isfinite(sv).all() and len(sv)==20
        else:sv=None
        v=raw[[lookup[n] for n in ns]]
        r['order']=order(r,sv,(v[1:]@v[0]).numpy())
        times.append(1000*(time.perf_counter()-t));r['preserve']=None if sv is None else sv.tolist()
        assert all(sorted(x)==list(range(20)) for x in r['order'].values())
    save(O/'predictions.json',rs)
    save(O/'runtime.json',dict(vision=vec['vision'],language=vec['language'],readout_s=sum(times)/1000,warm_p50_ms=float(np.median(times)),warm_p95_ms=float(np.percentile(times,95))))
def evaluate():
    rs=read(O/'predictions.json')
    prev=read(PRE/'rankings.json');caps=read(DATA/'cap.toptee.val.json')
    assert len(rs)==1851
    for r,b in zip(rs,prev,strict=True):
        assert r['ids'][:10]==b['top10'] and r['i']==b['qid']
        k=r['i'];t=caps[k]['target'];assert r['a']==caps[k]['candidate'] and r['caps']==caps[k]['captions']
        assert len(set(r['ids']))==20 and r['a'] not in r['ids']
        assert (b['initial_rank']<=20)==(t in r['ids'])
        r['target']=t
        r['ranks']={m:(a.index(r['ids'].index(t))+1 if t in r['ids'] else b['initial_rank']) for m,a in r['order'].items()}
        assert r['ranks']['lin']==b['initial_rank']
    groups=components([dict(reference_img_id=r['a'],gt_img_ids=[r['target']]) for r in rs],'toptee')
    rr={m:np.array([r['ranks'][m] for r in rs]) for m in METHODS}
    def hit(sub):
        return {m:[int(np.sum(v[sub]<=k)) for k in (1,5,10,20)] for m,v in rr.items()}
    res=dict(n=len(rs),clusters=len(set(groups)),counts=hit(slice(None)),changes={},strata={})
    for m in METHODS[:-1]+['image']:
        if m=='joint':continue
        by={}
        for k in (1,5,10):
            d=(rr['joint']<=k).astype(int)-(rr[m]<=k).astype(int)
            by[k]=dict(won=int(sum(d>0)),lost=int(sum(d<0)),pp=round(float(d.mean()*100),3),ci=interval(d,groups))
        res['changes'][m]=by
    for field in [0,1,2,None,'explicit','inferred']:
        ids=[i for i,r in enumerate(rs) if r['guard']==field or r['mode']==field]
        res['strata'][str(field)]=dict(n=len(ids),counts=hit(ids))
    print(json.dumps(res['counts']),res['changes']['goal'])
    save(O/'summary.json',res)
    core=[{k:r[k] for k in ('i','a','caps','ids','guard','mode','edits','target','ranks','order')} for r in rs]
    save(O/'ranks.json',core)
    template=Path(__file__).with_name('top20_template.html')
    if template.exists():
        payload=json.dumps(dict(rows=core,counts=res['counts']),ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
        (O/'index.html').write_text(template.read_text(encoding='utf-8-sig').replace('__DATA__',payload),encoding='utf8')
if __name__=='__main__':
    if '--report-only' not in sys.argv:rank()
    evaluate()
