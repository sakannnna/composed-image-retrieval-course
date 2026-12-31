"""Compute natural candidate lists without reading target labels. Evaluate separately."""
from recall_index import *
from top20_rank import order,components,interval
from train_candidate_ranker import make_features,load_tensor,Ranker
from train_paired_preservation import OUT as paired
import numpy as np
torch.set_num_threads(4)
def fetch(name,ids):
    x=load_tensor(D/(name+'.pt'));assert x['ids']==ids
    return x
def rank(x,ref):
    x=x.clone();x[torch.arange(len(ref)),ref]=-torch.inf
    assert torch.isfinite(x).sum()==x.numel()-len(ref)
    s=x.argsort(dim=1,descending=True,stable=True)
    assert (s[:,-1]==ref).all()
    return s,torch.empty_like(s,dtype=torch.float32).scatter_(1,s,torch.arange(1,s.size(1)+1,dtype=torch.float32).expand_as(s))
def z(x,ref):
    x=x.clone();row=torch.arange(len(ref));x[row,ref]=0
    x-=x.sum(1,keepdim=True)/(x.size(1)-1);x[row,ref]=0
    return x/(x.square().sum(1,keepdim=True)/(x.size(1)-1)).sqrt().clamp_min(1e-8)
def build(partial):
    ids,rs=inputs();ix={n:i for i,n in enumerate(ids)}
    ref=torch.tensor([ix[r['a']] for r in rs])
    lin=fetch('queries',ids)['sim'];magic=fetch('magic',ids)['sim']
    a,ra=rank(lin,ref);b,rb=rank(magic,ref)
    rrf=1/(60+ra)+1/(60+rb)
    lists={'lin':a[:,:100].clone(),'magic':b[:,:100].clone()}
    alt=[list(dict.fromkeys(row))[:100] for row in torch.stack([a[:,:100],b[:,:100]],-1).flatten(1).tolist()]
    lists['alternate']=torch.tensor(alt)
    def add(name,x):lists[name]=rank(x,ref)[0][:,:100].clone()
    add('rrf',rrf);zl=z(lin,ref);zr=z(rrf,ref)
    add('equal',zl+z(magic,ref))
    del ra,rb,a,b,magic
    if not partial:
        h=fetch('qwen',ids)['h'];assert h.shape[:2]==(3,len(ids))
        im=torch.nn.functional.normalize(load_tensor(PRE/'gallery.pt')['raw'],dim=-1)
        fields=torch.tensor([r['guard'] if r['guard']!=None else -1 for r in rs])
        def attribute(offset):
            x=torch.zeros_like(lin)
            for f in range(3):
                rows=fields==f;g=h[(f+offset)%3]
                x[rows]=g[ref[rows]]@g.T
            return x
        def mix(name,base,extra,fallback):
            add(name,.85*base+.15*z(extra,ref))
            lists[name][fields<0]=lists[fallback][fields<0]
        attr=attribute(0);image=im[ref]@im.T
        add('attr',attr);lists['attr'][fields<0]=lists['lin'][fields<0]
        for key,base in [('rrf',zr),('lin',zl)]:
            mix(key+'_attr',base,attr,key);mix(key+'_image',base,image,key)
        mix('rrf_shift',zr,attribute(1),'rrf')
    for x in lists.values():
        assert x.shape==(1851,100) and not (x==ref[:,None]).any()
        assert (x.sort(1).values.diff(dim=1)>0).all()
    for row,r in zip(lists['lin'].tolist(),rs):assert [ids[k] for k in row[:20]]==r['ids']
    return lists
@torch.no_grad()
def rerank(lists):
    ids,rs=inputs();ix={n:i for i,n in enumerate(ids)}
    data=fetch('queries',ids);q=data['q'];emb=data['emb']
    h=fetch('qwen',ids)['h'];raw=load_tensor(PRE/'gallery.pt')['raw']
    gs=torch.nn.functional.normalize(raw,dim=-1)
    model=Ranker('mlp');ck=paired/'paired_41.pt';assert sha(ck)==read(PRE/'manifest.json')['weights'][ck.name]
    model.load_state_dict(load_tensor(ck));model.eval()
    for key in ['lin','magic','rrf','rrf_attr','equal']:
        out={k:[] for k in ['paired','keep','joint']}
        for i,r in enumerate(rs):
            a=ix[r['a']];f=r['guard'];short=lists[key][i,:20]
            ft=make_features(dict(lincir=q[i:i+1],text_only=emb[' '.join(r['caps'])][None]),raw[short][None],raw[a:a+1])
            p=model(ft).flatten().tolist()
            g=[(gs[short]@emb['a photo of '+s]).tolist() for s in r['edits']]
            sv=(h[f,short]@h[f,a]).numpy() if f!=None else None
            d=order(dict(paired=p,goal=g),sv)
            for k in out:out[k].append(short[d[k]])
        for k in out:lists[key+'_'+k]=torch.stack(out[k])
        print('reranked',key,flush=True)
def score(lists,partial):
    ids,rs=inputs();ix={n:i for i,n in enumerate(ids)}
    caps=read(DATA/'cap.toptee.val.json');assert sha(DATA/'cap.toptee.val.json')==read(PRE/'manifest.json')['caption_sha256']
    targets=[caps[r['i']]['target'] for r in rs]
    groups=components([dict(reference_img_id=r['a'],gt_img_ids=[t]) for r,t in zip(rs,targets)],'toptee')
    ti=torch.tensor([ix[n] for n in targets]);n=len(rs)
    ranks={};counts={};strata={};changes={}
    for k,x in lists.items():
        found=x==ti[:,None]
        ranks[k]=np.where(found.any(1).numpy(),found.int().argmax(1).numpy()+1,101)
        counts[k]=[int((ranks[k]<=v).sum()) for v in [1,5,10,20,50,100] if v<=x.size(1)]
        if x.size(1)==20:
            src=k.rsplit('_',1)[0]
            assert torch.equal(x.sort(1).values,lists[src][:,:20].sort(1).values)
        print(k,counts[k],flush=True)
    old=read(O/'summary.json')['counts']
    for k in ['lin','paired','joint','keep']:
        if not partial or k=='lin':assert counts['lin' if k=='lin' else 'lin_'+k][:4]==old[k],k
    a,b=ranks['lin']<=20,ranks['magic']<=20
    overlap={k:int(v.sum()) for k,v in dict(both=a&b,lin_only=a&~b,magic_only=~a&b,neither=~a&~b).items()}
    print(overlap)
    for f in [0,1,2,None]:
        mask=np.array([r['guard']==f for r in rs])
        strata[str(f)]=dict(n=int(mask.sum()),hits={k:int((v[mask]<=20).sum()) for k,v in ranks.items() if len(counts[k])==6})
    def compare(x,y,k):
        d=(ranks[y]<=k).astype(int)-(ranks[x]<=k).astype(int)
        changes[f'{x}->{y}@{k}']=dict(won=int(sum(d>0)),lost=int(sum(d<0)),pp=round(float(d.mean()*100),3),ci=interval(d,groups))
    for k in counts:
        if k!='lin' and len(counts[k])==6:compare('lin',k,20)
    if not partial:
        for x,y in [('magic','rrf'),('magic','equal'),('equal','rrf'),('rrf','rrf_attr'),('rrf_image','rrf_attr'),('rrf_shift','rrf_attr'),('lin_image','lin_attr')]:compare(x,y,20)
        for x,y in [('lin','rrf'),('lin_joint','rrf_joint'),('lin_joint','rrf_attr_joint'),('rrf_joint','rrf_attr_joint'),('rrf','rrf_joint'),('rrf_attr','rrf_attr_joint'),('rrf','rrf_attr'),('lin','rrf_attr_joint'),('lin','equal'),('magic','equal'),('equal','equal_joint'),('equal','rrf')]:
            for k in [1,5,10]:compare(x,y,k)
    audit={}
    for k in ['rrf','equal','alternate','rrf_attr']:
        if k not in ranks:continue
        hit=ranks[k]<=20
        audit[k]=dict(both=int((hit&a&b).sum()),lin_only=int((hit&a&~b).sum()),magic_only=int((hit&~a&b).sum()),neither=int((hit&~a&~b).sum()))
    save(D/('partial.json' if partial else 'summary.json'),dict(n=n,groups=len(set(groups)),overlap=overlap,counts=counts,changes=changes,strata=strata,origin=audit))
    if not partial:
        rows=[dict(i=r['i'],a=r['a'],caps=r['caps'],guard=r['guard'],target=targets[i],ranks={k:int(v[i]) if v[i]<=lists[k].size(1) else None for k,v in ranks.items()},top={k:[ids[j] for j in x[i,:20].tolist()] for k,x in lists.items()}) for i,r in enumerate(rs)]
        save(D/'rows.json',rows)
if __name__=='__main__':
    partial='--partial' in sys.argv
    with torch.no_grad():
        lists=build(partial)
        if not partial:
            rerank(lists)
            torch.save(lists,D/'lists.pt')
        score(lists,partial)

