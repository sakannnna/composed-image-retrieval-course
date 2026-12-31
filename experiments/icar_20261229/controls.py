"""After-the-fact checks of overall correction strength, re-used images and paired regressions."""
from statistics_ci import *
def summarise(name,d,t,method,pairs):
    y=d['y'];rr=rank(t,y);n=len(y)
    r=dict(gallery=name,method=method,R1=float((rr<=1).sum())*20/n,R5=float((rr<=5).sum())*20/n)
    if pairs:
        v=[summary(list(detail(pairs,s,y))) for s in t]
        r.update({k:float(np.mean([a[k] for a in v])) for k in v[0]})
    return r
def main():
    allres=[];res=[];intervals=[];trace=[]
    w=np.array(read(O/'lock.json')['synth']['weights'])
    for name in ('whatsup','zapval'):
        d,s=fetch(name);s.update(load(O/f'scores/{name}_post.pt'))
        pp=[p for p in allpairs(name,d) if p['pair']=='object_both']
        valid=[p for p in pp if min(p['slots'])>=0]
        for m,e in [('learned','equal_fields'),('local','local_equal')]:
            b=s['generic'];x=s[e]-b;v=s[m]-b
            linear=b+x*float(w.mean())
            # Equal coefficients with exactly the same residual variance as the learned correction per list.
            normed=b+x*(v.std(-1,keepdim=True)/x.std(-1,keepdim=True).clamp_min(1e-6))
            for tag,a in [(m,s[m]),(e,s[e]),(e+'_same_sum',linear),(e+'_same_sd',normed)]:
                allres.append(summarise(name,d,a,tag,pp))
                if valid and tag!=m:
                    intervals.append(paired([p['group'] for p in valid],mats(valid,a),mats(valid,s[m]),name,tag,m,'both_order'))
        if name!='whatsup':continue
        old=set(np.load(P/'results/单双图机制诊断_20261209/single0.npz')['names'].tolist())
        for p in valid:
            a,b=[d['rows'][p[k]] for k in ['i','j']]
            p['overlap']=sum(n in old for n in [a['a'],a['target'],b['target']])
            p['axis']=a['scene'].rsplit('-',1)[1]
            p['variant']=str(a['variant'])
        for col in ('overlap','axis','variant'):
            for label in sorted(set(p[col] for p in valid)):
                sub=[p for p in valid if p[col]==label]
                for m in ['base','learned','local']:
                    hit=mats(sub,s[m])
                    res.append(dict(stratum=col,label=label,method=m,n=len(sub),ok=float(hit.sum(1).mean()),pct=100*hit.mean()))
        for method in ['base','learned','local']:
            for idx,z in enumerate(s[method]):
                for p in detail(pp,z,d['y']):trace.append(dict(method=method,seed=SEEDS[idx],**p))
    save(O/'scale_control.csv',allres);save(O/'scale_control_ci.csv',intervals)
    save(O/'sensitivity.csv',res);save(O/'paired_audit.csv',trace)
    wdir=O/'rewrite';pred=load(wdir/'scores.pt')
    tab=read(wdir/'pairs.json')
    q=read(ROOT/'challenge/rewrites.json');p0=[p for p in tab if min(p['slots'])>=0]
    items=[];errors=[]
    for mode in ['base','rule_local','hybrid_learned','hybrid_local']:
        values=torch.stack([pred['scores'][mode,s] for s in SEEDS])
        items.append((mode,mats(p0,values)))
    ci=[paired([p['group'] for p in p0],items[0][1],a,'rewrites','base',m,'both_order') for m,a in items[1:]]
    save(wdir/'delta.csv',ci)
    d,_=fetch('whatsup');arr,r,g=wu_state(d);idx=[p['i']-1 for p in q]
    for mode in ['base','rule_local','hybrid_learned','hybrid_local']:
        for seed in SEEDS:
            top=pred['j'].gather(1,pred['scores'][mode,seed].argmax(-1,keepdim=True)).squeeze(-1).numpy()
            signals=error_flags((arr,r[idx],g[idx]),top)
            for j,kind in enumerate(['object','position','both']):
                errors.append(dict(method=mode,seed=seed,kind=kind,**{k:int(v[j::3].sum()) for k,v in signals.items()}))
    save(wdir/'errors.csv',meanby(errors,['method','kind']))
if __name__=='__main__':main()
