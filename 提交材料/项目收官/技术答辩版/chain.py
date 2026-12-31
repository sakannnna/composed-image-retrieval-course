from pathlib import Path
import torch, json
from collections import Counter
here=Path(__file__).resolve().parent
d=Path('experiments/cir_pilot/results/双路学习重排_20261209')
rows=json.loads((d/'rows.json').read_text(encoding='utf8'))
ext=torch.load(d/'external.pt',map_location='cpu',weights_only=True)
ix={v:i for i,v in enumerate(ext['ids'])}
q=torch.arange(394)
ref=[ix[r['a']] for r in rows]; target=[ix[r['target']] for r in rows]
ranks={}
for k in ['lin','mag']:
    v=ext[k].clone();v[q,ref]=-torch.inf
    ranks[k]=v.argsort(dim=1,descending=True,stable=True).argsort(dim=1)[q,target]+1
for k in ['direct','full','no_gap','no_attr','scores']:ranks[k]=torch.tensor([r['ranks'][k] for r in rows])
ranks['image']=torch.tensor([21 if r['ranks']['direct']==21 else sorted(range(20), key=lambda j:-v[j]).index(r['ranks']['direct']-1)+1 for r,v in zip(rows,json.loads((here/'trace.json').read_text())['features']['image'])])
for k,v in ranks.items():
    print(k,[(v<=n).sum().item() for n in [1,5,10,20]],v[332].item(),v[125].item(),v[216].item())
for k in ['lin','mag','direct','image','no_attr']:
    for n in [5,20]:
        a,b=ranks[k]<=n,ranks['full']<=n
        print(k,n,int((~a&b).sum()),int((a&~b).sum()))
print(Counter((r['kind'],r['ranks']['direct']<=5,r['ranks']['full']<=5) for r in rows))
(here/'chain.json').write_text(json.dumps({k:v.tolist() for k,v in ranks.items()}),encoding='utf8')
