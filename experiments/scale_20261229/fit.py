"""Fit frozen-candidate residual rankers. Persist exact selected IDs, weights and losses."""
from core import *
import copy, random, statistics
SEEDS=range(41,51)
MODELS=HERE/'models'
def take(a,idx):
    idx=list(map(int,idx))
    return dict(rows=[a['rows'][i] for i in idx],**{k:a[k][idx] for k in ('x','y','s')})
def merge(*ds):
    return dict(rows=sum([d['rows'] for d in ds],[]),**{k:torch.cat([d[k] for d in ds]) for k in ('x','y','s')})
def bank(name,split=None,train=True):
    d=load(CACHE/(name+'.pt'))
    return take(d,(i for i,r in enumerate(d['rows']) if (not split or r['split']==split) and (not train or r['initial']<=20)))
def nested(d,seed,sizes):
    # Components are computed on ALL annotations, before dropping missed targets.
    pool=defaultdict(list)
    for i,r in enumerate(d['rows']):pool[r['group']].append(i)
    keys=sorted(pool,key=lambda k:digest(['scale-v1',seed,k]))
    ids=[];out={}
    for n in sorted(set(sizes)):
        for k in keys.copy():
            if len(ids)==n:break
            if len(pool[k])<=n-len(ids):
                ids.extend(pool[k]);keys.remove(k)
        assert len(ids)==n,(len(ids),n)
        # Keep original order so the full 678-arm is identical to the historical run.
        out[n]=take(d,sorted(ids))
    return out
def design(d):
    return [[a['source'],a['i']] for a in d['rows']]
def model(kind='full'):
    if kind=='full':return Residual(14)
    if kind in ('noattr','noimage'):
        class Reduced(Residual):
            def forward(self,x,s):return super().forward(x[...,self.keep],s)
        cols=load(ORIG/'full.pt')['cols']
        keep=[i for i,k in enumerate(cols) if k not in (['guard','available'] if kind=='noattr' else ['image'])]
        net=Reduced(len(keep));net.keep=keep;return net
    if kind=='wide':
        m=Residual(14);m.net=nn.Sequential(nn.Linear(14,64),nn.Tanh(),nn.Linear(64,1,bias=False))
        nn.init.zeros_(m.net[-1].weight);return m
    if kind=='linear':
        m=Residual(14);m.net=nn.Sequential(nn.Linear(14,1,bias=False));nn.init.zeros_(m.net[-1].weight);return m
    raise KeyError(kind)
def feature_hash(d):
    a=hashlib.sha256(digest(design(d)).encode())
    for k in ('x','s','y'):a.update(d[k].numpy().tobytes())
    return a.hexdigest()
def fit(tag,train,dev,seed,kind='full',steps=0,balanced=False):
    p=MODELS/f'{tag}_{seed}.pt'
    sig=digest(['v1',kind,seed,steps,feature_hash(train),feature_hash(dev)])
    if 'partition' in dev:sig=digest([sig,dev['partition'],balanced])
    if p.exists():
        ck=load(p)
        if ck['sig']==sig:return ck
        raise RuntimeError(f'{p} differs from requested inputs, use a new run name')
    t=time.monotonic()
    va=dev['y']>=0
    assert (va.sum()==157 or 'partition' in dev) and train['y'].min()>=0
    if 'partition' in dev:assert sum(dev['partition'])==int(va.sum())
    u,s,y=(train[k] for k in ('x','s','y'))
    mu=u.mean((0,1));sd=u.std((0,1)).clamp_min(.05)
    u=((u-mu)/sd).clamp(-5,5)
    v=((dev['x'][va]-mu)/sd).clamp(-5,5)
    torch.manual_seed(seed);net=model(kind)
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.03)
    trace=[];best=float('inf');updates=0
    # Optional sensitivity: exactly 11 updates per dev check (same as 678).
    def batches():
        while True:yield from torch.randperm(len(y)).split(64)
    source=batches()
    if balanced:
        # Each sample still has the same 20 candidates. Equalize total mass over sources.
        domains=[re.sub('[0-9]+$','',r['source']) for r in train['rows']]
        domains=['fashion' if k in ('old','top','dress') else k for k in domains]
        freqs=Counter(domains)
        w=torch.tensor([len(domains)/(len(freqs)*freqs[k]) for k in domains])
    for ep in range(1,41):
        for b in ([next(source) for _ in range(steps)] if steps else torch.randperm(len(y)).split(64)):
            opt.zero_grad()
            score=net(u[b],s[b])
            loss=(F.cross_entropy(score,y[b],reduction='none')*w[b]).mean() if balanced else F.cross_entropy(score,y[b])
            loss.backward();opt.step();updates+=1
        with torch.no_grad():
            logits=net(v,dev['s'][va])
            if 'partition' in dev:
                loss=F.cross_entropy(logits,dev['y'][va],reduction='none')
                val=torch.stack([x.mean() for x in loss.split(dev['partition'])]).mean().item()
            else:val=F.cross_entropy(logits,dev['y'][va]).item()
            tr=F.cross_entropy(net(u,s),y).item()
            trace.append(dict(epoch=ep,updates=updates,dev_loss=val,train_loss=tr))
            if val<best:
                best=val;epoch=ep;state=copy.deepcopy(net.state_dict())
    ck=dict(sig=sig,tag=tag,seed=seed,n=len(y),kind=kind,parameters=sum(p.numel() for p in net.parameters()),
            mu=mu,sd=sd,weights=state,epoch=epoch,trace=trace,train_ids=design(train),seconds=time.monotonic()-t)
    put(p,ck)
    return ck
@torch.no_grad()
def evaluate(ck,d):
    if ck is None:return np.array([r['initial'] for r in d['rows']])
    net=model(ck['kind']);net.load_state_dict(ck['weights']);net.eval()
    scores=net(((d['x']-ck['mu'])/ck['sd']).clamp(-5,5),d['s'])
    order=scores.argsort(dim=1,descending=True,stable=True)
    assert torch.equal(order.sort(1).values,torch.arange(20).expand_as(order))
    rr=ranks(d['y'],order)
    assert np.array_equal(rr<=20,d['y'].numpy()>=0)
    return rr
def describe(ck):
    if ck is None:return dict(arm='direct',n=0,seed=0)
    return dict(arm=ck['tag'],n=ck['n'],seed=ck['seed'],params=ck['parameters'],seconds=ck['seconds'],**ck['trace'][ck['epoch']-1])
def result(ck,d,name):
    rr=evaluate(ck,d);base=evaluate(None,d)
    row=dict(**describe(ck),test=name,total=len(rr))
    for k in (1,5,10,20):
        row['hits'+str(k)]=int(sum(rr<=k));row['R'+str(k)]=float(np.mean(rr<=k)*100)
    row.update(gain5=int(sum((rr<=5)&(base>5))),loss5=int(sum((rr>5)&(base<=5))))
    return row
def summarize(rows):
    sets=defaultdict(list)
    for r in rows:sets[r['arm'],r['n'],r['test']].append(r)
    agg=[]
    for (arm,n,test),rs in sets.items():
        out=dict(arm=arm,n=n,test=test,total=rs[0]['total'],seeds=len(rs))
        for k in ('R1','R5','R10','R20','hits5','epoch','dev_loss','train_loss','updates','seconds'):
            if k in rs[0]:
                a=[float(r[k]) for r in rs]
                out[k+'_mean']=statistics.mean(a)
                out[k+'_sd']=statistics.stdev(a) if len(a)>1 else 0
        agg.append(out)
    return agg
def original():
    if not (CACHE/'pants.pt').exists():historic()
    train=bank('old','train');dev=bank('old','dev',False);pants=bank('pants',train=False)
    ck=fit('old678',train,dev,41)
    prev=load(ORIG/'full.pt');r=evaluate(ck,pants)
    diff=max(float((v-prev['weights'][k]).abs().max()) for k,v in ck['weights'].items())
    assert ck['epoch']==prev['epoch']==25 and counts(r)==[51,98,111,120]
    assert r.tolist()==[a['ranks']['full'] for a in read(ORIG/'rows.json')]
    assert counts(evaluate(ck,dev))==[46,101,132,157]
    assert all(torch.equal(ck[k],prev[k]) for k in ['mu','sd'])
    check=dict(max_abs_weight_diff=diff,epoch=ck['epoch'],dev=counts(evaluate(ck,dev)),pants=counts(r),equal_ranks=len(r),equal_candidates=1851+394)
    print('verified',check,flush=True);put(OUT/'reproduction.json',check)
    tests=dict(dev=dev,pants=pants)
    rows=[result(None,d,k) for k,d in tests.items()]
    for seed in SEEDS:
        sub=nested(train,seed,[100,300,678])
        for n in [100,300,678]:
            c=fit('old'+str(n),sub[n],dev,seed)
            rows.extend(result(c,d,k) for k,d in tests.items())
            print(seed,n,c['epoch'],rows[-2]['hits5'],rows[-1]['hits5'],flush=True)
        table(OUT/'original.csv',rows);table(OUT/'original_means.csv',summarize(rows))
if __name__=='__main__':original()
