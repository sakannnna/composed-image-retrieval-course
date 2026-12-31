"""No labels. Reuse the exact single-image probes from compare_trace."""
from base import *
import time
FIELDS=['type of the small object','position of the small object relative to the furniture','type of the large piece of furniture']
@torch.inference_mode()
def extract():
    sys.path.insert(0,str(S))
    from attributes import Reader,ASK
    ids=read(S/'scenes/whatsup/ids.json')
    paths={n:D/'images'/n for n in ids}
    assert all(sha(p)==n.split('.')[0] for n,p in paths.items())
    bank={};src={}
    for f in (0,1):
        p=P/f'results/单双图机制诊断_20261209/single{f}.npz'
        a=np.load(p);names=a['names'].tolist()
        assert len(names)==208 and set(names)<=set(ids)
        src[p.name]=sha(p)
        bank.update({(n,f):v.clone() for n,v in zip(names,torch.tensor(a['h'][:,20,:]))})
    tasks=[(n,f) for n in ids for f in range(3) if (n,f) not in bank]
    cfg=dict(fields=FIELDS,ask=ASK,ids=ids,historical=src,reader_sha=sha(S/'attributes.py'))
    reader=None;stats=[]
    for i in range(0,len(ids),144):
        ns=ids[i:i+144];p=C/f'wu_{i}.pt'
        if not p.exists():
            if reader is None:reader=Reader(FIELDS)
            t=time.monotonic();out=reader.block(ns,paths,tasks,bs=10)
            save(p,dict(cfg=cfg,vectors=out,seconds=time.monotonic()-t))
        a=load(p);assert a['cfg']==cfg
        bank.update(a['vectors']);stats.append([i,len(a['vectors']),a['seconds']]);print(stats[-1],flush=True)
    h=torch.stack([torch.stack([bank[n,f] for n in ids]) for f in range(3)])
    assert torch.allclose(h.norm(dim=-1),torch.ones(3,400),atol=1e-5)
    save(C/'wu.pt',dict(ids=ids,h=h,fields=FIELDS))
    save(O/'extract.json',dict(**cfg,blocks=stats,computed=len(tasks)))
if __name__=='__main__':extract()
