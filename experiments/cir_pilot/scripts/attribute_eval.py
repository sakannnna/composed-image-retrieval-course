"""Fit only on synthetic development data. Evaluate two- and three-option tasks."""
from open_attribute import OUT,DATA,scenes,read,save,cache,roles
import numpy as np
import itertools,random,sys,hashlib

def records(split):
    for scene,zh,paths,texts in scenes(split):
        if split=='dev':
            meta=read(DATA/'manifest.json')
            # Development convention puts the first field in the high bit.
            paths=sorted(paths,key=lambda p:[0,2,1,3].index(meta[p.name]['state']))
        yield scene,zh,[p.name for p in paths],texts,read(cache(split,scene))

def features(d,a,b,field):
    key='|'.join([*sorted([a,b]),field])
    return np.array([d['dist'][key],d['same'][key]])

def fit(recs):
    X=[];Y=[]
    for _,_,names,texts,d in recs:
        for i,j in itertools.combinations(range(4),2):
            for k,field in enumerate(roles(texts[0])):
                X.append(features(d,names[i],names[j],field))
                Y.append(int(((i^j)&(1<<k))==0))
    mu=np.mean(X,0);sd=np.std(X,0).clip(1e-6)
    X=np.c_[(X-mu)/sd,np.ones(len(X))]
    w=np.zeros(3); reg=np.diag([1.,1.,0.])
    for _ in range(40):
        p=1/(1+np.exp(-X@w))
        step=np.linalg.solve((X.T*(p*(1-p)))@X+reg,X.T@(p-Y)+reg@w)
        w-=step
        if np.linalg.norm(step)<1e-10:break
    return dict(mean=mu.tolist(),sd=sd.tolist(),weights=w.tolist(),n=len(X))

def rank(a,b,t,d,model):
    keep,change=roles(t)
    x,y=[features(d,a,b,f) for f in (keep,change)]
    def logit(u):
        return float(np.r_[(u-model['mean'])/model['sd'],1.]@model['weights'])
    lk,lc=logit(x),logit(y)
    uniform=(y[0]-x[0]+1/(1+np.exp(-x[1]))-1/(1+np.exp(-y[1])))/2
    def equal_probability(u):
        return np.clip((1-u[0]+1/(1+np.exp(-u[1])))/2,1e-9,1-1e-9)
    product=float(np.log(equal_probability(x))+np.log1p(-equal_probability(y)))
    return dict(product=product,direct=d['direct']['|'.join([a,b,t])],single=float(y[0]-x[0]),uniform=float(uniform),
                pair=float(x[1]-y[1]),keep=lk,change=-lc,
                fusion=float(-np.logaddexp(0,-lk)-np.logaddexp(0,lc)))

def evaluate(split,dev,model):
    out=[]; rng=random.Random(407)
    if split=='real':
        baseline=read(OUT/'gallery_baselines.json')
    for scene,zh,names,texts,d in records(split):
        if split=='real':
            pool=baseline[scene.split('-')[0]+'-'+scene.split('-')[-1]]
            indices=[pool['files'].index(n) for n in names]
        m=fit([r for r in dev if r[0]!=scene]) if split=='dev' else model
        for u,v in [([0,3],[1,2]),([1,2],[0,3])]:
            rng.shuffle(u);rng.shuffle(v)
            rows=[]
            for i in u:
                for k,t in enumerate(texts):
                    gold=i^(2>>k)
                    assert gold in v and (i^gold)&(1<<k)==0
                    opts=v+[i^3]
                    vals=[rank(names[i],names[j],t,d,m) for j in opts]
                    scores={key:[x[key] for x in vals] for key in vals[0]}
                    if split=='real':
                        scores['clip4cir']=[pool['cir'][indices[i]][k][indices[j]] for j in opts]
                        scores['ref']=[pool['ref'][indices[i]][indices[j]] for j in opts]
                    # Inference is pointwise. Option indices never enter rank().
                    rows.append(dict(ref=names[i],options=[names[j] for j in opts],text=t,
                                     gold=v.index(gold),scores=scores))
            assert [r['gold'] for r in rows] in [[0,1,1,0],[1,0,0,1]]
            out.append(dict(scene=scene,zh=zh,rows=rows,words=d['words']))
    return out

def pred(scores):
    s=sorted(scores)
    return -1 if s[-1]-s[-2]<=1e-8 else int(np.argmax(scores))

def summarize(out):
    result={}
    for key in out[0]['rows'][0]['scores']:
        stats={}
        for n in (2,3):
            groups=[];ties=over=0
            for g in out:
                p=[pred(row['scores'][key][:n]) for row in g['rows']]
                ties+=p.count(-1);over+=p.count(2)
                groups.append(sum(a==r['gold'] for a,r in zip(p,g['rows'])))
            stats[str(n)]=dict(correct=sum(groups),passed=groups.count(4),ties=ties,over=over,
                    both=sum(groups[i:i+2]==[4,4] for i in range(0,len(groups),2)))
        result[key]=stats
    return result

def intervals(groups,split):
    block=4 if split=='real' else 2
    rng=np.random.default_rng(825)
    ix=rng.integers(0,len(groups)//block,(10000,len(groups)//block))
    def acc(k,n):
        return np.array([pred(r['scores'][k][:n])==r['gold'] for g in groups for r in g['rows']]).reshape(-1,block*4).mean(1)
    return {k+str(n):np.round(np.quantile((acc('fusion',n)-acc(k,n))[ix].mean(1)*100,[.025,.975]),2).tolist()
            for k in ('direct','single','pair','uniform','product') for n in (2,3)}

def main(splits):
    dev=list(records('dev'))
    model=fit(dev)
    save(OUT/'model.json',model)
    print(model)
    for split in splits:
        groups=evaluate(split,dev,model)
        if split=='real':
            assert all(groups[i]['scene'].rsplit('-',1)[0]==groups[i+2]['scene'].rsplit('-',1)[0] for i in range(0,len(groups),4))
        st=summarize(groups)
        ci=intervals(groups,split)
        save(OUT/(split+'.json'),dict(groups=groups,summary=st,intervals=ci))
        print(split,ci)
        for k,v in st.items():print(k,*[tuple(s.values()) for s in v.values()])

if __name__=='__main__':main(sys.argv[1:])


