"""Score one shortlist at a time using batched query-local features; no evaluation metadata."""
from base import *
from signals import generic,lookup,field_features,columns
from prepare import path
from language import parse

def public(name):
    d=load(path(name))
    assert set(d)<={'profile','x','s','j','ids','ref','texts','raw','fields'}
    qa=None
    if d['profile'] in ('tabletop','footwear'):
        qa=load(C/f'{name}_qa.pt')
        if d['profile']=='footwear':
            h=load(S/f'cache/{name}/features.pt')['vectors']
            d['subject']=torch.stack([h.get((n,0),torch.zeros(2048)) for n in d['ids']])
            used=torch.cat([d['j'].flatten(),d['ref']]).unique()
            assert d['subject'][used].norm(dim=1).min()>.99
    return d,qa
def build(d,emb,qa,cfg):
    f=generic(d,emb);signals={}
    if qa is not None:
        h,c,y,k,t=field_features(d,emb,qa)
        scale=cfg['synth']['scale'];w=torch.tensor(cfg['synth']['weights'])
        v=columns(h,c,y,k,t,scale)
        perm=torch.randperm(len(k),generator=torch.Generator().manual_seed(20261229))
        blind=columns(h,c,y,torch.ones_like(k),torch.ones_like(t),scale)
        signals=dict(unconditional=blind@w,shuffle=columns(h,c,y,k[perm],t[perm],scale)@w,
            equal_fields=v.sum(-1),role_only=v[:,:,:2]@w[:2],value_only=v[:,:,2:]@w[2:],
            no_keep=v[:,:,1:]@w[1:],no_change=(v@w)-v[:,:,1]*w[1],
            no_clip=(v@w)-v[:,:,2]*w[2],no_qa=v[:,:,:3]@w[:3],learned=v@w)
    return f,signals

def rankers(d,f,signals,cfg,seed):
    x=d['x'];s=d['s'];b=base(x,s,seed)
    ab=x.clone();ab[:,:,12]=0.
    def residual(mode):return f@torch.tensor(cfg['fits'][str(seed)][mode]['selected']['weights'])
    simple=.5*(f[:,:,0]+f[:,:,1])
    g=b+residual('paired')
    out=dict(direct=s,image=x[:,:,9],base=b,flat_guard=base(ab,s,seed),
             fixed_text=b+simple,list_only=b+residual('list'),generic=g)
    if signals:
        out.update({k:g+v for k,v in signals.items()})
        out.update(fixed=b+signals['equal_fields'],fields_only=b+signals['learned'],
                   list_fields=b+residual('list')+signals['learned'])
    else:out['learned']=g
    assert all(v.shape==s.shape and torch.isfinite(v).all() for v in out.values())
    return out
def main():
    cfg=read(O/'lock.json')
    for n,h in cfg['code'].items():assert sha(ROOT/n)==h,n
    assert cfg['phrases']==sha(C/'phrases.pt') and cfg['old']==sha(S/'results/general/lock.json')
    emb=lookup();records={}
    for name in TEST:
        d,qa=public(name);f,s=build(d,emb,qa,cfg)
        out=defaultdict(list)
        for seed in SEEDS:
            for k,v in rankers(d,f,s,cfg,seed).items():out[k].append(v)
        scores={k:torch.stack(v) for k,v in out.items()}
        p=O/f'scores/{name}.pt'
        save(p,dict(scores=scores,ids=d['ids'],j=d['j'],ref=d['ref'],seeds=SEEDS))
        records[name]=dict(input=sha(path(name)),output=sha(p),queries=len(f),methods=list(scores))
        if qa is not None:
            records[name]['qa']=sha(C/f'{name}_qa.pt')
            save(O/f'scores/{name}_fields.pt',s)
        print(name,len(f),len(out),flush=True)
    save(O/'predictions.json',dict(lock=sha(O/'lock.json'),records=records))
if __name__=='__main__':main()
