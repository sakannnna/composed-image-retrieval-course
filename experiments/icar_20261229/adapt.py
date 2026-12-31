"""Post-hoc experiment on per-query, per-field scales. Inputs identical to infer.py."""
from infer import *
sys.path.insert(0,str(ROOT))
from score import fetch,error_flags,wu_state,common_test,meanby
def adjusted(x):
    return x/x.std(1,unbiased=False,keepdim=True).clamp_min(1e-6)
def adapted(d,emb,qa,cfg):
    h,c,y,k,t=field_features(d,emb,qa)
    sc=cfg['synth']['scale'];w=torch.tensor(cfg['synth']['weights'])
    hn,cn,yn=map(adjusted,(h,c,y))
    ones=[1.]*4
    v=columns(hn,cn,yn,k,t,ones)
    perm=torch.randperm(len(k),generator=torch.Generator().manual_seed(20261229))
    blind=columns(hn,cn,yn,torch.ones_like(k),torch.ones_like(t),ones)
    return dict(local=v@w,local_equal=v.sum(-1),local_h=columns(hn,c,y,k,t,[1,*sc[1:]],)@w,
        local_y=columns(h,c,yn,k,t,[sc[0],sc[1],1,1])@w,
        local_blind=blind@w,local_shuffle=columns(hn,cn,yn,k[perm],t[perm],ones)@w,
        local_role=v[:,:,:2]@w[:2],local_value=v[:,:,2:]@w[2:],
        local_no_keep=v[:,:,1:]@w[1:],local_no_change=v@w-v[:,:,1]*w[1],
        local_no_clip=v@w-v[:,:,2]*w[2],local_no_qa=v@w-v[:,:,3]*w[3])
def predict():
    cfg=read(O/'lock.json');emb=lookup()
    save(O/'post_lock.json',{k:sha(ROOT/k) for k in ('adapt.py','补测.md','results/lock.json','results/predictions.json')})
    for name in ['whatsup','zapval']:
        b,qa=public(name)
        delta=adapted(b,emb,qa,cfg)
        old=load(O/f'scores/{name}.pt')['scores']
        save(O/f'scores/{name}_post.pt',{k:old['generic']+v[None] for k,v in delta.items()})
        h,c,y,k,t=field_features(b,emb,qa)
        save(O/f'{name}_scale.json',{label:arr.std(1).mean(0).tolist() for label,arr in [('h',h),('clip',c),('qa',y)]})
def evaluate():
    details=[];errs=[];strata=[];pairsrows=[]
    for name in ['whatsup','zapval']:
        d,s=fetch(name);s.update(load(O/f'scores/{name}_post.pt'))
        if name=='whatsup':
            pp=list(wu_pairs(d));state=wu_state(d)
            common_test(d,dict(base=s['base'],learned=s['local']),pp,'common_post')
        y=d['y'];prior=rank(s['base'],y);lab=np.array([r['kind'] for r in d['rows']])
        for method,v in s.items():
            if not method.startswith('local'):continue
            assert torch.isfinite(v).all()
            for idx,score in enumerate(v):
                rr=rank(score,y);assert torch.equal(rr<=20,y>=0)
                meta=dict(gallery=name,method=method,seed=SEEDS[idx])
                row=dict(**meta,n=len(rr))
                for k in [1,5,20]:
                    a,b=prior[idx]<=k,rr<=k
                    row.update({f'hits{k}':int(b.sum()),f'R{k}':100*int(b.sum())/len(rr),f'gain{k}':int((b&~a).sum()),f'lost{k}':int((~b&a).sum())})
                details.append(row)
                for label in sorted(set(lab)):
                    sel=lab==label
                    strata.append(dict(**meta,kind=label,n=int(sel.sum()),hits1=int((rr[sel]<=1).sum()),hits5=int((rr[sel]<=5).sum()),hits20=int((rr[sel]<=20).sum())))
                if name=='whatsup':
                    for key,grp in itertools.groupby(detail(pp,score,y),lambda p:p['pair']):
                        g=list(grp);total=summary(g)
                        pairsrows.append(dict(**meta,pair=key,n=len(g),**total,pct=100*total['ok']/total['eligible']))
                    top=d['j'].gather(1,score.argmax(-1,keepdim=True)).squeeze(-1).numpy()
                    flags=error_flags(state,top)
                    for label in sorted(set(lab)):
                        sel=lab==label
                        errs.append(dict(**meta,kind=label,n=int(sel.sum()),**{k:int(v[sel].sum()) for k,v in flags.items()}))
    for key,rs,extra in [('retrieval',details,[]),('pairs',pairsrows,['pair']),('strata',strata,['kind']),('errors',errs,['kind'])]:
        save(O/f'post_{key}_seeds.csv',rs);save(O/f'post_{key}.csv',meanby(rs,['gallery','method']+extra))
if __name__=='__main__':predict();evaluate()

