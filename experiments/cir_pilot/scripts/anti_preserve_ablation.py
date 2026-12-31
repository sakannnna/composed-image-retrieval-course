"""Post-hoc preservation ablation. Reconstruct the single-image feature from the saved affine logit."""
from anti_eval import *
from open_attribute import SAME
import numpy as np
q=read(OUT/'qwen.json')['scores']
cfg=read(ROOT/'results/开放属性检索_20261209/model.json')
lookup=read(OUT/'qcache.json')['lookup']
rows=inputs()[0]
keys=read(BENCH/'answers.json')
stats=defaultdict(Counter)
blocks=defaultdict(Counter)
pred=defaultdict(dict)
mu,sd,w=map(np.array,[cfg['mean'],cfg['sd'],cfg['weights']])
for j,r in enumerate(rows):
    a=r['reference']
    f='type of the small object' if 'Place it ' in r['instruction'] else 'position of the small object relative to the furniture'
    s=np.array([sum(lookup['|'.join([u,v,SAME.format(f)])] for u,v in [(a,b),(b,a)])/2 for b in r['candidates']])
    lk=np.array(q['keep'][j])
    dist=mu[0]+sd[0]*(lk-w[2]-w[1]*(s-mu[1])/sd[1])/w[0]
    assert dist.min()>-1e-5 and dist.max()<1.00001
    t=-np.logaddexp(0,-np.array(q['target'][j]))
    k=keys[r['qid']]
    pair=1/(1+np.exp(-s))
    for name,x in [('single',1-dist),('pair',pair),('equal',(1-dist+pair)/2),('learned',1/(1+np.exp(-lk)))]:
        p=win(np.log(np.clip(x,1e-9,1))+t,range(6))
        pred[name][r['qid']]=p
        stats[name][k['errors'][p] if p>=0 else 'tie']+=1
        blocks[name][k['group']]+=p==k['gold']
        if name=='learned':assert p==win(q['explicit'][j],range(6))
assert pred['pair']==read(OUT/'raw_control.json')['pred']
for n in stats:
    assert sum(stats[n].values())==384
    stats[n]['pass8']=sum(v==8 for v in blocks[n].values())
    print(n,stats[n])
save(OUT/'preserve_ablation.json',dict(summary=dict(stats),pred=dict(pred),posthoc=True))
