"""Build full Qwen index by completing existing top20 features, or run MagicLens."""
from top20 import *
import torch
D=ROOT/'results/全库多路召回_20261209'
D.mkdir(exist_ok=True)
def inputs():
    m=read(PRE/'manifest.json');rs=read(O/'shortlist.json')
    assert sha(O/'shortlist.json')==read(O/'initial.json')['sig']
    assert [r['i'] for r in rs]==m['queries']
    return m['ids'],rs
def complete():
    import top20_qwen as worker
    ids,rs=inputs()
    old=torch.load(O/'features.pt',map_location='cpu',weights_only=True)
    assert old['signature']==sha(O/'tasks.json')
    bank=old['vectors']
    allkeys={(n,f) for n in ids for f in range(3)}
    jobs=sorted(allkeys-bank.keys())
    worker.O=D
    if (D/'tasks.json').exists():assert list(map(tuple,read(D/'tasks.json')))==jobs
    save(D/'tasks.json',jobs);save(D/'initial.json',dict(tasks=sha(D/'tasks.json')))
    worker.main()
    new=torch.load(D/'features.pt',map_location='cpu',weights_only=True)
    assert new['signature']==sha(D/'tasks.json') and not bank.keys()&new['vectors'].keys()
    bank.update(new['vectors']);assert bank.keys()==allkeys
    h=torch.stack([torch.stack([bank[n,f] for n in ids]) for f in range(3)])
    assert (h.norm(dim=-1)-1).abs().max()<1e-4
    torch.save(dict(ids=ids,h=h),D/'qwen.pt')
    print('complete',h.shape,flush=True)
@torch.no_grad()
def magic():
    import os
    os.environ['USE_FLAX']='0'
    from magiclens_fashion_run import load_model,gallery_features,query_features
    ids,rs=inputs();ix={n:i for i,n in enumerate(ids)}
    model=load_model('cuda');t=time.perf_counter()
    raw,index=gallery_features(model,[DATA/'images'/(n+'.jpg') for n in ids],12)
    q,_=query_features(model,raw,[ix[r['a']] for r in rs],[' '.join(r['caps']) for r in rs])
    sim=q@index.T
    assert torch.isfinite(sim).all()
    torch.save(dict(ids=ids,sim=sim,seconds=time.perf_counter()-t),D/'magic.pt')
    print('magic done',sim.shape,flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    {'magic':magic,'qwen':complete}[sys.argv[1]]()

