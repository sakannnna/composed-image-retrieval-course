"""Paired nonparametric bootstrap. Unit is a dataset-specific cluster; seeds resampled jointly."""
from score import *
B=10000
def paired(g,x,y,tag,a,b,metric):
    d=y.astype(float)-x.astype(float)
    names,ix=np.unique(g,return_inverse=True);u=len(names);n,m=d.shape
    sizes=np.bincount(ix)
    c=np.stack([np.bincount(ix,weights=z) for z in d],1)
    rng=np.random.default_rng(914)
    samples=[]
    for i in range(0,B,250):
        idx=rng.integers(0,u,(250,u))
        ss=rng.integers(0,n,(250,n))
        f=c[idx].sum(1);den=sizes[idx].sum(1)
        samples.extend(100*np.take_along_axis(f,ss,axis=1).mean(1)/den)
    lo,hi=np.percentile(samples,[2.5,97.5])
    return dict(gallery=tag,before=a,after=b,metric=metric,n=m,groups=u,before_count=float(x.sum(1).mean()),
            after_count=float(y.sum(1).mean()),gain=float((d>0).sum(1).mean()),lost=float((d<0).sum(1).mean()),
            pp=100*d.mean(),lo=lo,hi=hi)
def mats(pp,s):
    i,j=np.array([[p['i'],p['j']] for p in pp]).T
    a,b,c,d=np.array([p['slots'] for p in pp]).T
    return ((s[:,i,a]>s[:,i,b])&(s[:,j,c]>s[:,j,d])).numpy()
def calc():
    output=[];comm=[]
    for name in TEST:
        d,s=fetch(name);groups=[r['group'] for r in d['rows']]
        special=name in ('whatsup','zapval')
        contrasts=[('base','learned'),('list_only','generic')]
        if special:
            s.update(load(O/f'scores/{name}_post.pt'))
            contrasts+=[('base','local'),('learned','local'),('equal_fields','learned'),
                 ('local_equal','local'),('local_role','local'),('local_value','local'),('generic','learned'),
                 ('local_no_clip','local'),('local_no_qa','local'),('local_blind','local'),('list_fields','learned')]
        ranks={k:rank(t,d['y']).numpy() for k,t in s.items()}
        pp=read(O/f'pair_sets/{name}.json')
        eligible=[p for p in pp if min(p['slots'])>=0 and p['pair'] in ('object_both','different')]
        for a,b in contrasts:
            for k in [1,5]:
                output.append(paired(groups,ranks[a]<=k,ranks[b]<=k,name,a,b,f'R{k}'))
            if eligible:
                output.append(paired([p['group'] for p in eligible],mats(eligible,s[a]),mats(eligible,s[b]),name,a,b,'both_order'))
                allp=[p for p in pp if p['pair'] in ('object_both','different')]
                i,j=np.array([[p['i'],p['j']] for p in allp]).T
                for k in [1,5]:
                    def hits(t):return (np.maximum(ranks[t][:,i],ranks[t][:,j])<=k)
                    output.append(paired([p['group'] for p in allp],hits(a),hits(b),name,a,b,f'both{k}'))
        print(name,flush=True)
    for file,v in [('common','learned'),('common_post','local')]:
        obs=rows(O/(file+'.csv'))
        for k in ['base','learned','swap_increment']:
            f=[r for r in obs if r['method']==k]
            comm.append(dict(stage=v,method=k if k!='learned' else v,n=len(f)//5,
              min_size=min(int(r['size']) for r in f),max_size=max(int(r['size']) for r in f),
              mean_size=sum(int(r['size']) for r in f)/len(f),both_order=sum(int(r['ok']) for r in f)/5,
              both1=sum(int(r['both1']) for r in f)/5))
    save(O/'common_summary.csv',comm);save(O/'ci.csv',output)
if __name__=='__main__':calc()
