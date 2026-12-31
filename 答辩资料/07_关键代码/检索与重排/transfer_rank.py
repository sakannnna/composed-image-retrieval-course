"""Train on natural Toptee candidates only. External labels enter after ranking."""
from recall_run import *
from torch import nn
import torch.nn.functional as F
OUT=ROOT/'results/双路学习重排_20261209';OUT.mkdir(exist_ok=True)
EXT=ROOT/'data/fashion200k_pants'
def groups_for(rs):
    return components([dict(reference_img_id=r['a'],gt_img_ids=[r['target']]) for r in rs],'products')
def build_x(ids,rs,lin,mag,raw,text,h):
    ix={n:i for i,n in enumerate(ids)}
    refs=torch.tensor([ix[r['a']] for r in rs])
    l=z(lin,refs);m=z(mag,refs)
    s=(l+m)/2
    j=rank(s,refs)[0][:,:20].clone()
    def get(x):return x.gather(1,j)
    def centered(x):return (x-x.mean(1,keepdim=True))/x.std(1,unbiased=False,keepdim=True).clamp_min(1e-6)
    rl=get(rank(l,refs)[1]);rm=get(rank(m,refs)[1])
    l,m=get(l),get(m)
    v=F.normalize(raw,dim=-1)
    cos=[];match=[];change=[];attr=[]
    for i,r in enumerate(rs):
        c=v[j[i]];a=v[refs[i]];t=text[i];f=r['guard']
        cos.append(c@a);match.append(c@t);change.append(F.normalize(c-a,dim=-1)@t)
        attr.append(torch.zeros(20) if f is None else (h[f,j[i]]@h[f,refs[i]]))
    av=torch.stack(attr)
    x=dict(lin=l,magic=m,lin_local=centered(l),magic_local=centered(m),lin_rank=rl.log(),magic_rank=rm.log(),
           gap=(l-m).abs(),rank_gap=(rl.log()-rm.log()).abs(),both=((rl<=20)&(rm<=20)).float(),
           image=centered(torch.stack(cos)),edit=centered(torch.stack(match)),change=centered(torch.stack(change)),
           guard=centered(av),available=(av!=0).float())
    assert all(torch.isfinite(t).all() for t in x.values())
    return j,get(s),x
class Residual(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,16),nn.Tanh(),nn.Linear(16,1,bias=False))
        nn.init.zeros_(self.net[-1].weight)
    def forward(self,x,s):return 3*s+self.net(x).squeeze(-1)
def features(x,cols):return torch.stack([x[k] for k in cols],-1)
def pos(ids,rs,j):
    ix={n:i for i,n in enumerate(ids)}
    t=torch.tensor([ix[r['target']] for r in rs])
    return (j==t[:,None]).long().argmax(1).masked_fill(~(j==t[:,None]).any(1),-1)
def counts(r):return [int(sum(r<=k)) for k in [1,5,10,20]]
def ranks(y,order):
    return torch.where(y<0,21,(order==y[:,None]).long().argmax(1)+1).numpy()
def train():
    ids,rs=inputs();caps=read(DATA/'cap.toptee.val.json')
    g=fetch('queries',ids)
    j,s,x=build_x(ids,rs,g['sim'],fetch('magic',ids)['sim'],load_tensor(PRE/'gallery.pt')['raw'],
                  torch.stack([g['emb'][' '.join(r['caps'])] for r in rs]),fetch('qwen',ids)['h'])
    assert torch.equal(j,load_tensor(D/'lists.pt')['equal'][:,:20])
    for r in rs:r['target']=caps[r['i']]['target']
    y=pos(ids,rs,j);groups=groups_for(rs)
    dev=torch.tensor([int(hashlib.sha256(str(n).encode()).hexdigest(),16)%5==0 for n in groups])
    tr=(~dev)&(y>=0);va=dev&(y>=0)
    assert not {g for g,d in zip(groups,dev) if d}&{g for g,d in zip(groups,dev) if not d}
    base=torch.arange(20).expand(len(rs),-1)
    meta=dict(n=len(rs),train=int((~dev).sum()),dev=int(dev.sum()),train_hit=int(tr.sum()),dev_hit=int(va.sum()),
              baseline=counts(ranks(y,base)[dev.numpy()]),models={})
    save(OUT/'split.json',dict(train=[r['i'] for r,d in zip(rs,dev) if not d],dev=[r['i'] for r,d in zip(rs,dev) if d]))
    for key,omit in [('full',[]),('no_attr',['guard','available']),('no_gap',['gap','rank_gap','both']),('scores',['guard','available','gap','rank_gap','both','image','edit','change'])]:
        cols=[k for k in x if k not in omit];u=features(x,cols)
        mu=u[tr].mean((0,1));sd=u[tr].std((0,1)).clamp_min(.05)
        u=((u-mu)/sd).clamp(-5,5)
        torch.manual_seed(41);net=Residual(len(cols));opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.03)
        trace=[];best=1e9
        for ep in range(1,41):
            batches=tr.nonzero().flatten()[torch.randperm(int(tr.sum()))].split(64)
            for b in batches:
                opt.zero_grad();loss=F.cross_entropy(net(u[b],s[b]),y[b]);loss.backward();opt.step()
            with torch.no_grad():
                v=net(u,s);val=F.cross_entropy(v[va],y[va]).item()
                a=dict(epoch=ep,train_loss=F.cross_entropy(v[tr],y[tr]).item(),dev_loss=val,dev_counts=counts(ranks(y,v.argsort(dim=1,descending=True,stable=True))[dev.numpy()]))
                trace.append(a)
                if val<best:
                    best=val;bestrow=a
                    torch.save(dict(cols=cols,mu=mu,sd=sd,weights=net.state_dict(),epoch=ep),OUT/(key+'.pt'))
        meta['models'][key]=dict(best=bestrow,parameters=sum(p.numel() for p in net.parameters()),sha=sha(OUT/(key+'.pt')),trace=trace)
        print(key,bestrow)
    save(OUT/'train.json',meta);print({k:v for k,v in meta.items() if k!='models'})
def predict(s,x):
    meta=read(OUT/'train.json');out=dict(direct=torch.arange(20).expand(len(s),-1))
    for key,d in meta['models'].items():
        p=OUT/(key+'.pt');assert sha(p)==d['sha']
        ck=load_tensor(p);net=Residual(len(ck['cols']));net.load_state_dict(ck['weights']);net.eval()
        u=((features(x,ck['cols'])-ck['mu'])/ck['sd']).clamp(-5,5)
        out[key]=net(u,s).argsort(dim=1,descending=True,stable=True)
    return out
if __name__=='__main__':train()
