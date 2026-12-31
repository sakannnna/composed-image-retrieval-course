"""Learn query-conditioned residuals strictly inside the original human training/dev partitions."""
from base import *
from prepare import TRAIN,DEV,path
from pairs import allpairs
from signals import generic,lookup,COLUMNS

def pool(emb):
    old=read(S/'results/general/lock.json')
    assert not read(S/'audit/scenes_summary.json')['cross_flags']
    inputs={};manifest=[];groups=[];train_pairs=[];offset=0
    train=[];dev=[]
    for name in TRAIN+['cirrdev']:
        assert old['inputs'][name]==sha(S/f'cache/{name}.pt')
        d=data(name);b=load(path(name));inputs[name]=sha(path(name))
        f=generic(b,emb)
        assert torch.isfinite(f).all()
        for split,names,dest in [('train',TRAIN,train),('dev',DEV,dev)]:
            if name not in names:continue
            pick=[i for i,r in enumerate(d['rows']) if r['split']==split and d['y'][i]>=0]
            order={p:i for i,p in enumerate(pick)}
            pa=[r for r in allpairs(name,d) if min(r['slots'])>=0 and r['i'] in order and r['j'] in order]
            if split=='train':
                for p in pa:
                    a,b1,c,d1=p['slots']
                    train_pairs.extend([[offset+order[p['i']],a,b1],[offset+order[p['j']],c,d1]])
                offset+=len(pick)
            groups.append(dict(split=split,gallery=name,eligible=len(pick),pairs=len(pa)))
            manifest.extend(dict(split=split,gallery=name,row=i,query=d['rows'][i]['i']) for i in pick)
            dest.append([b['x'][pick],b['s'][pick],f[pick],d['y'][pick],
                         torch.full((len(pick),),int(name.startswith('cirr')))])
    save(O/'train_counts.csv',groups);save(O/'split.csv',manifest);save(O/'train_pairs.json',train_pairs)
    print(groups,flush=True)
    def merge(x,n):
        u,s,f,y,g=map(torch.cat,zip(*x));assert len(y)==n
        w=(.5/g.bincount().double())[g]
        return u,s,f.double(),y,w
    return merge(train,21944),merge(dev,2136),torch.tensor(train_pairs).T,inputs

def fit(train,dev,pair,seed):
    u,s,f,y,w=train;du,ds,df,dy,dw=dev
    b=base(u,s,seed).double();db=base(du,ds,seed).double()
    i,a,c=pair
    gap=f[i,a]-f[i,c];initial=b[i,a]-b[i,c]
    def ce(q,t,weight):return F.cross_entropy(q,t,reduction='none')@weight
    results={}
    for mode,alpha in [('list',0.),('paired',.5)]:
        records=[]
        for ridge in (.001,.01,.1,1.):
            v=torch.zeros(f.size(-1),dtype=torch.float64,requires_grad=True)
            opt=torch.optim.LBFGS([v],max_iter=55,tolerance_grad=1e-8,tolerance_change=1e-11,line_search_fn='strong_wolfe')
            def closure():
                opt.zero_grad()
                loss=ce(b+f@v,y,w)+alpha*F.softplus(-initial-gap@v).mean()+.5*ridge*v.square().sum()
                loss.backward()
                return loss
            opt.step(closure)
            with torch.no_grad():
                val=float(ce(db+df@v,dy,dw))
                records.append(dict(ridge=ridge,dev=val,weights=v.tolist(),grad=float(v.grad.norm())))
        best=min(records,key=lambda r:r['dev'])
        results[mode]=dict(selected=best,candidates=records,pair_weight=alpha,original_dev=float(ce(db,dy,dw)))
        print(seed,mode,best['ridge'],round(best['dev'],6),flush=True)
    return results
def codehash():
    return {n:sha(ROOT/n) for n in ['base.py','language.py','signals.py','train.py','verify_values.py','prepare.py',
        'infer.py','pairs.py','protocol.md','synthetic/lock.json']}
def main():
    train,dev,pair,inputs=pool(lookup())
    learn={str(seed):fit(train,dev,pair,seed) for seed in SEEDS}
    syn=read(ROOT/'synthetic/lock.json')
    cfg=dict(primary='learned',seeds=SEEDS,columns=COLUMNS,fits=learn,inputs=inputs,code=codehash(),
             synth=dict(weights=syn['models']['full']['weights'],scale=syn['scale']),
             old=sha(S/'results/general/lock.json'),phrases=sha(C/'phrases.pt'),split=sha(O/'split.csv'),
             negatives=sha(O/'train_pairs.json'))
    save(O/'lock.json',cfg)
if __name__=='__main__':main()
