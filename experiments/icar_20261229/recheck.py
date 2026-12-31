"""Run CPU replay from the training split without overwriting any snapshot."""
from base import *
import train
from infer import public,build,rankers
from adapt import adapted
from signals import lookup
from unittest.mock import patch
def main():
    cfg=read(O/'lock.json');emb=lookup()
    with patch.object(train,'save') as skip:
        a,b,pp,hashes=train.pool(emb)
        assert hashes==cfg['inputs']
        rebuilt={p.name:x for (p,x),_ in skip.call_args_list}
        assert rebuilt['train_pairs.json']==read(O/'train_pairs.json')
        assert [{k:str(v) for k,v in r.items()} for r in rebuilt['split.csv']]==rows(O/'split.csv')
    diff=0.;maxerr=0.;count=0
    for seed in SEEDS:
        refit=train.fit(a,b,pp,seed)
        for mode,observed in refit.items():
            expected=cfg['fits'][str(seed)][mode]
            assert observed['selected']['ridge']==expected['selected']['ridge']
            for x,y in zip(observed['candidates'],expected['candidates'],strict=True):
                diff=max(diff,abs(x['dev']-y['dev']),max(abs(r-s) for r,s in zip(x['weights'],y['weights'],strict=True)))
    assert diff<1e-5
    del a,b,pp
    for name in TEST:
        d,qa=public(name);f,extra=build(d,emb,qa,cfg)
        historical_scores=load(O/f'scores/{name}.pt')['scores']
        post={}
        if qa:
            post=adapted(d,emb,qa,cfg);historical_scores.update(load(O/f'scores/{name}_post.pt'))
        for i,seed in enumerate(SEEDS):
            scores=rankers(d,f,extra,cfg,seed)
            for k,t in post.items():scores[k]=scores['generic']+t
            assert scores.keys()==historical_scores.keys()
            for k,z in scores.items():
                prev=historical_scores[k][i];count+=prev.numel()
                maxerr=max(maxerr,float((z-prev).abs().max()))
                assert torch.equal(z.argsort(stable=True),prev.argsort(stable=True)),(name,seed,k)
        print(name,'passed',flush=True)
    assert maxerr<1e-5
    save(O/'replay.json',dict(max_fit_error=diff,max_score_error=maxerr,individual_scores=count,identical_orders=True))
    print(read(O/'replay.json'))
if __name__=='__main__':main()
