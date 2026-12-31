"""Paired query-cluster and seed bootstrap. Inputs are ranks, seed x query."""
from fit import *

def difference(a,b,groups,key,B=10000):
    # a = before, b = after. Paired samples across seeds AND items.
    x=(b<=5).astype(float)-(a<=5).astype(float)
    total=x.shape[1];n=x.shape[0]
    assert n>=3 and len(groups)==total
    labels,ix=np.unique(groups,return_inverse=True)
    g=len(labels);sizes=np.bincount(ix)
    cluster=np.stack([np.bincount(ix,weights=v) for v in x],1)
    rng=np.random.default_rng(914)
    bs=[];cluster_only=[]
    for i in range(0,B,250):
        k=min(250,B-i)
        sampled=rng.integers(0,g,(k,g))
        rows=cluster[sampled].sum(1)
        den=sizes[sampled].sum(1)
        seeds=rng.integers(0,n,(k,n))
        bs.extend(100*np.take_along_axis(rows,seeds,axis=1).mean(1)/den)
        cluster_only.extend(100*rows.mean(1)/den)
    ci=np.percentile(bs,[2.5,97.5]);co=np.percentile(cluster_only,[2.5,97.5])
    delta=x.mean(1)*100
    return dict(**key,total=total,groups=g,gain5_mean=float((x>0).sum(1).mean()),loss5_mean=float((x<0).sum(1).mean()),
                diff_hits_mean=float(x.sum(1).mean()),diff_pp=delta.mean(),diff_sd=delta.std(ddof=1),
                joint_lo=ci[0],joint_hi=ci[1],cluster_lo=co[0],cluster_hi=co[1],
                better=int(sum(delta>0)),tied=int(sum(delta==0)),worse=int(sum(delta<0)))

def initial():
    rows=[]
    for name,d in [('dev',bank('old','dev',False)),('pants',bank('pants',train=False))]:
        pred={'direct':evaluate(None,d)[None,:]}
        for tag in ['old100','old300','old678']:
            pred[tag]=np.stack([evaluate(load(MODELS/f'{tag}_{s}.pt'),d) for s in SEEDS])
        for a,b in [('direct','old678'),('old100','old300'),('old300','old678'),('old100','old678')]:
            rows.append(difference(pred[a],pred[b],[r['group'] for r in d['rows']],dict(test=name,before=a,after=b)))
    table(OUT/'original_deltas.csv',rows)
if __name__=='__main__':initial()
