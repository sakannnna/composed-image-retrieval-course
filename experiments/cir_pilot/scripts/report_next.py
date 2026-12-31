from anti_set import *
import numpy as np
O=ROOT/'results/属性干预与迁移_20261209'
d=read(O/'intervene.json')
assert len(d)==48 and len({r['g'] for r in d})==48
m=read(D/'manifest.json')['images']
for r in d:
    a,b,c,u=[m[n] for n in r['ids']]
    keep,other=('subject','relation')[::1-2*r['field']]
    assert a[keep]==b[keep]!=c[keep] and b[other]==c[other]!=a[other] and b['anchor']==c['anchor']==u['anchor']
def num(x):return np.asarray(x).round(5).tolist()
base=np.array([r['base']['logprob'] for r in d])
top=np.array([[t==r['token'] for t in r['base']['top']] for r in d])
data=dict(base=num(base.mean(0)),same=num(top.sum(0)),patch={},transfer={})
for l in ('12','16','21','25'):
    y=np.array([r['patch'][l]['logprob'] for r in d])
    assert np.max(abs(y[:,4]-y[:,1]))<1e-5
    data['patch'][l]=num(np.stack([y[:,0]-y[:,1],y[:,2]-y[:,1],y[:,3]-y[:,1],y[:,4]-y[:,1],y[:,5]-y[:,0],y[:,6]-y[:,0]]).mean(1))
t=read(O/'transfer.json');manifest=read(O/'transfer_set.json')
assert sha(Path(__file__).with_name('next_lock.json'))==manifest['lock']
assert [{k:v for k,v in r.items() if k!='scores'} for r in t]==manifest['queries']
def rank(r):
    z=np.array(r['scores']);lab=np.array(r['lab'],bool)
    assert np.isfinite(z).all()
    diff=z[lab,None]-z[None,~lab]
    return ((diff>1e-8)+0.5*(abs(diff)<=1e-8)).mean((0,1))
for domain in ('new','old','fashion','circo'):
    rows=[r for r in t if r['domain']==domain]
    vals=np.array([rank(r) for r in rows])
    groups=sorted(set(r['key'] for r in rows))
    per=np.array([vals[[r['key']==k for r in rows]].mean(0) for k in groups])
    diff=per[:,2]-per[:,3]
    data['transfer'][domain]=dict(n=len(rows),groups=len(per),mean=num(vals.mean(0)),win_tie_loss=[int(sum(diff>1e-8)),int(sum(abs(diff)<=1e-8)),int(sum(diff< -1e-8))])
    if domain=='new':data['transfer'][domain]['scenes']=num(per)
b=read(O/'benchmark.json');times=np.array([b['ms'][str(n)][str(l)] for n in (1,4) for l in (21,28)])
assert times.shape==(4,22) and b['max_error']<1e-5 and len(b['block22_calls'])==1
data['bench']=dict(staged=b['staged'],median=num(np.median(times,1)),quartiles=num(np.percentile(times,[25,75],axis=1)),wins=num((times[::2]<times[1::2]).sum(1)),actual=num(np.mean([rank(r) for r in b['new']])),error=b['max_error'])
print(json.dumps(data,ensure_ascii=False))
save(O/'summary.json',data)
for domain in ('old','new'):
    rows=[r for r in t if r['domain']==domain]
    per=[]
    for r in rows:
        other=next(x for x in rows if x['a']==r['a'] and x['f']!=r['f'])
        assert other['bs']==r['bs'] and other['lab']!=r['lab']
        per.append(rank(dict(r,scores=other['scores'])))
    data['transfer'][domain]['swapped']=num(np.mean(per,0))
    print(domain,'swapped',data['transfer'][domain]['swapped'])
save(O/'summary.json',data)
