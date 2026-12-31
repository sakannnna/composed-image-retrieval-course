"""Validate published CSVs by recounting every rank. Verify old hashes, splits and candidate invariants."""
from core import *
from encode import folder
import statistics
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def check_cache(name):
    a=load(CACHE/(name+'.pt'));ids=a['ids'];rs=a['rows'];j=a['j'];y=a['y']
    assert torch.isfinite(a['x']).all() and torch.isfinite(a['s']).all()
    assert a['x'].shape==(len(rs),20,14)
    assert (a['s'].diff(dim=1)<=0).all()
    assert len(ids)==len(set(ids)) and len(rs)==len({r['i'] for r in rs})
    assert all(r['a']!=r['target'] for r in rs)
    for i,(qn,line) in enumerate(zip(rs,j.tolist())):
        choices=[ids[k] for k in line]
        assert len(set(choices))==20 and qn['a'] not in choices
        expected=choices.index(qn['target']) if qn['target'] in choices else -1
        assert int(y[i])==expected and qn['initial']==(21 if expected<0 else expected+1)
    if name not in ('old','pants'):
        f=folder(name);d=CACHE/name
        assert ids==read(f/'ids.json')
        q=read(f/'queries.json');labs=read(f/'labels.json');obs=read(d/'input.json')
        assert q==obs['queries'] and obs['ids']==ids
        assert all(set(r).isdisjoint({'target','pair','set_id','kind'}) for r in q)
        assert len(labs)==len(q)==len(rs) and all(all(r[k]==v for k,v in (c|l).items()) for r,c,l in zip(rs,q,labs))
        assert read(d/'tasks.json')['natural_sha']==sha(d/'natural.pt')
        raw=load(d/'natural.pt')
        assert raw['ids']==ids and torch.equal(raw['j'],j)
        # Independent tie-aware top-k verification, without the legacy sort helper.
        ix={n:i for i,n in enumerate(ids)}
        index=torch.tensor([ix[r['a']] for r in q])
        for start in range(0,len(rs),256):
            sl=slice(start,start+256);ref=index[sl]
            t=torch.arange(len(ref))
            def norm(v):
                u=v[sl].clone()
                u[t,ref]=0
                u-=u.sum(1,keepdim=True)/(u.size(1)-1)
                u[t,ref]=0
                return u/(u.square().sum(1,keepdim=True)/(u.size(1)-1)).sqrt().clamp_min(1e-8)
            s=(norm(raw['lin'])+norm(raw['mag']))*.5
            s[t,ref]=-torch.inf
            assert torch.equal(s.topk(20,dim=1).values,a['s'][sl])
            assert torch.equal(s.gather(1,j[sl]),a['s'][sl])
        if name not in ('auto','dress','top1','top2'):assert read(d/'tasks.json')['external']
    return dict(queries=len(rs),gallery=len(ids),in20=int((y>=0).sum()))
def check_tables(place):
    allrows=rows(place/'seeds.csv')
    avg=rows(place/'means.csv')
    lookup=defaultdict(list);checked=0;total=0
    for r in allrows:lookup[r['arm'],r['test']].append(r)
    assert len(lookup)==len(avg)
    for name in sorted({r['test'] for r in allrows}):
        rs=rows(place/'ranks'/(name+'.csv'))
        src=load(CACHE/(('old' if name=='dev' else name)+'.pt'))['rows']
        if name=='dev':src=[r for r in src if r['split']=='dev']
        assert len(src)==len(rs) and all((str(s['i']),s['a'],s['target'])==(r['i'],r['a'],r['target']) for s,r in zip(src,rs))
        base=np.array([r['initial'] for r in src])
        for a in avg:
            if a['test']!=name:continue
            arm=a['arm'];runs=lookup[arm,name]
            assert len(runs)==int(a['seeds']) and len(rs)==int(a['total'])
            assert len(runs)==(1 if arm=='direct' else (5 if place.name=='general' else 10))
            for r in runs:
                v=base if arm=='direct' else np.array([int(q[arm+'_'+r['seed']]) for q in rs])
                assert np.array_equal(v<=20,base<=20) and 1<=min(v) and max(v)<=21
                for k in [1,5,10,20]:
                    num=int(sum(v<=k))
                    assert num==int(r['hits'+str(k)]) and abs(num/len(rs)*100-float(r['R'+str(k)]))<1e-9
                assert sum((v<=5)&(base>5))==int(r['gain5']) and sum((v>5)&(base<=5))==int(r['loss5'])
                checked+=1;total+=len(v)
            for k in ('R1','R5','R10','R20'):
                v=np.array([float(r[k]) for r in runs])
                assert abs(v.mean()-float(a[k+'_mean']))<1e-10
                if len(v)>1:assert abs(v.std(ddof=1)-float(a[k+'_sd']))<1e-10
    return dict(rows=checked,aggregates=len(avg),query_ranks=total)
def main():
    history=read(OUT/'history_sha.json')
    for path,sig in history.items():assert sha(OLD/path)==sig
    ref=OLD.parents[1]/'提交材料/项目收官/技术答辩版/ranks.json'
    if ref.exists():
        from fit import bank,evaluate,MODELS
        base=bank('pants',train=False)
        for seed,original in enumerate(read(ref)['full'],41):
            assert evaluate(load(MODELS/f'old678_{seed}.pt'),base).tolist()==original
    summary=dict(old_hashes=len(history),galleries={},original_10_seeds_matched=ref.exists())
    full='--fashion' not in sys.argv
    for src in ['old','pants','top1','top2','top3','dress','shirt','auto','skirts']+(
        ['cirr1','cirr2','cirr3','cirrdev','cirrval','mit1','mit2','mit3','mit4','mit5','mitval','macir','whatsup','zapval'] if full else []):
        summary['galleries'][src]=check_cache(src)
        print(src,summary['galleries'][src],flush=True)
    for p in [OUT]+([OUT/'general'] if full else []):
        summary[p.name]=check_tables(p)
        print(p.name,summary[p.name],flush=True)
    put(OUT/('checks.json' if full else 'fashion_checks.json'),summary)
if __name__=='__main__':main()
