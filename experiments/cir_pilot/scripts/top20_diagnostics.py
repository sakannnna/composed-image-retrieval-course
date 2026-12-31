"""Post-hoc selectivity checks, only after scoring."""
from top20 import *
import numpy as np,torch
from collections import Counter
from top20_rank import points
torch.set_num_threads(3)
g=torch.load(PRE/'gallery.pt',weights_only=True,map_location='cpu');gallery=torch.nn.functional.normalize(g['raw'],dim=-1)
ix={n:i for i,n in enumerate(g['ids'])}
pred=read(O/'predictions.json');out=read(O/'ranks.json')
meta=read(PRE/'manifest.json');criteria=read(PRE/'visual_criteria.json')
cols=[]
for r,q in zip(pred,out,strict=True):
    assert r['i']==q['i']
    f=r['guard'];rank=q['ranks']['lin']
    if f is None or rank>20:continue
    v=gallery[[ix[n] for n in r['ids']]]@gallery[ix[r['a']]]
    cols.append(dict(i=r['i'],field=f,rank=rank,paired=points(r['paired'])[rank-1],qwen=points(r['preserve'])[rank-1],
                     image=points(v.numpy())[rank-1],goal=np.mean([points(x)[rank-1] for x in r['goal']]) if r['goal'] else None))
results={}
for k in (0,1,2,'all','outside_first'):
    sub=[v for v in cols if v['field']==k or k=='all' or (k=='outside_first' and v['rank']>1)]
    results[k]=dict(n=len(sub),**{m:round(100*np.mean([v[m] for v in sub if v[m]!=None]),3) for m in ['qwen','image','paired','goal']})
agree=Counter()
for r in pred:
    if r['i'] not in meta['random_audit']:continue
    attr=criteria[str(r['i'])]['guard']
    if not attr:continue
    cat=0 if 'sleeve' in attr else 1 if 'main color' in attr else 2 if 'print' in attr or 'plain front' in attr else -1
    agree['outside' if cat<0 else 'omitted' if r['guard'] is None else 'same_field' if cat==r['guard'] else 'different_field']+=1
print(results,agree)
save(O/'diagnostics.json',dict(means=results,proxy=agree,rows=cols))
