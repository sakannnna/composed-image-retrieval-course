"""Followup after inspecting pants. Change only who supplies the 20 slots."""
import sys,inspect
from pathlib import Path
sys.path.insert(0,str(Path('experiments/cir_pilot/scripts').resolve()))
from transfer_rank import *
torch.set_num_threads(3)
here=Path(__file__).resolve().parent
folder=ROOT/'results'/'技术答辩_换初检对照'
folder.mkdir(exist_ok=True)
e=load_tensor(OUT/'external.pt');ids=e['ids'];rs=read(EXT/'queries.json')
ix={n:i for i,n in enumerate(ids)}
ref=torch.tensor([ix[r['a']] for r in rs])
pools={k:rank(e[k],ref)[0][:,:20].clone() for k in ['mag','lin']}
pools['equal']=e['j']
if sys.argv[1]=='extract':
    import top20_qwen as w
    jobs=sorted({(ids[i],r['guard']) for j in pools.values() for r,c in zip(rs,j.tolist()) for i in c}-set(map(tuple,read(OUT/'tasks.json'))))
    print('missing',len(jobs),flush=True)
    save(folder/'tasks.json',jobs);save(folder/'initial.json',dict(tasks=sha(folder/'tasks.json')))
    w.O=folder;w.DATA=EXT
    w.FIELDS=['leg length of the pants','main color of the garment','presence of a large printed pattern on the pants']
    w.main();quit()
h=torch.full((3,len(ids),2048),float('nan'))
for path in [folder,OUT]:
    for (n,f),v in load_tensor(path/'features.pt')['vectors'].items():h[f,ix[n]]=v
# Same feature construction, only change the index tensor.
src=inspect.getsource(build_x)
assert src.count('j=rank(s,refs)[0][:,:20].clone()')==1
import transfer_rank as module
ns=dict(vars(module))
exec(src.replace('j=rank(s,refs)[0][:,:20].clone()','j=selected'),ns)
results={}
for k,pool in pools.items():
    ns['selected']=pool
    j,s,x=ns['build_x'](ids,rs,e['lin'],e['mag'],e['raw'],e['text'],h)
    pred=predict(s,x)
    results[k]={name:j.gather(1,value) for name,value in dict(raw=pred['direct'],base=s.argsort(dim=1,descending=True,stable=True),full=pred['full']).items()}
torch.save(results,folder/'predictions.pt')
ys=read(EXT/'labels.json');t=torch.tensor([ix[r['target']] for r in ys])
out={}
for k,vs in results.items():
    out[k]={}
    for name,v in vs.items():
        r=ranks(t,v)
        # targets outside 20 have no match
        r[~(v==t[:,None]).any(1).numpy()]=21
        print(k,name,counts(r),r[332],r[125])
        out[k][name]=r.tolist()
assert out['equal']['full']==[r['ranks']['full'] for r in read(OUT/'rows.json')]
save(here/'pool.json',out)
