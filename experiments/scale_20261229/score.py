"""Score locked checkpoints on entire sets. No test decisions in this file change any checkpoint."""
from contrasts import *
import itertools
def groups(tags,pre):
    return sorted([t for t in tags if re.fullmatch(pre+'[0-9]+',t)],key=lambda t:int(t[len(pre):]))
def comparisons(tags):
    pairs=[]
    def add(a,b):
        if a in tags and b in tags and a!=b and (a,b) not in pairs:pairs.append((a,b))
    for pre in ['old','top','fresh','mix','hold']:
        family=groups(tags,pre)
        if not family:continue
        for a,b in zip(family,family[1:]):add(a,b)
        add(family[0],family[-1]);add('direct',family[-1]);add('old678',family[-1])
        add(pre+'678',family[-1]);add(pre+'1500',family[-1])
        add('old678',pre+'678')
    for name in tags:
        if name.startswith(('plus_','add')):add('old678',name)
    for a,b in [('plus_top','plus_auto'),('plus_dress','plus_auto'),('plus_color_top','plus_color'),
                ('plus_weak','plus_supported'),('plus_same_n','plus_novel'),('plus_auto','plus_filtered'),
                ('oldclean','clean_top'),('fixed_old100','old678')]:add(a,b)
    for pre in ['old','top']:
        f=groups(tags,pre)
        if not f:continue
        for kind in ['wide','linear','noimage','noattr']:add(kind+'_'+pre,f[-1])
        if pre=='top':
            add('fixed_top678','fixed_'+f[-1])
            if groups(tags,'mix'):add(f[-1],groups(tags,'mix')[-1])
            add('old678','add1500');add('add1500',f[-1])
    return pairs

def masks(name,d):
    rows=d['rows']
    def m(fn):return np.array([fn(r) for r in rows],dtype=bool)
    ans={}
    if name in ('pants','skirts'):
        for kind in ('color','cut','fabric','print'):ans[kind]=m(lambda r:r['kind']==kind)
        ans['noncolor']=~ans['color']
        bad=set(read(HERE/'audit/within_pairs.json')[name]['flags'])
        ans['exclude_similar']=m(lambda r:r['pair'] not in bad)
        if name=='skirts':
            qual={z['pair']:z for z in read(HERE/'f200k/skirts/quality.json')}
            ans['supported']=m(lambda r:qual[r['pair']]['support']==2 and not qual[r['pair']]['conflict'])
            ans['other_quality']=~ans['supported']
    else:
        for f in (0,1,2,None):ans['guard_'+str(f)]=m(lambda r:r['guard']==f)
        if name=='shirt':
            bad=set(read(HERE/'audit/shirt_template_ids.json'))
            ans['exclude_templates']=m(lambda r:not ({r['a'],r['target']}&bad))
            ans['color_only']=m(lambda r:r['kind']=='color')
            ans['multi']=m(lambda r:'+' in r['kind'])
    return {k:v for k,v in ans.items() if sum(v)>0}

def verify_lock(scope):
    lock=read(OUT/(scope+'_lock.json'))
    for k,v in lock['inputs'].items():assert sha(CACHE/(k+'.pt'))==v
    for k,v in lock['models'].items():assert sha(MODELS/(k+'.pt'))==v
    if scope=='expanded':
        for k,v in lock['code'].items():assert sha(HERE/k)==v
        audit=read(HERE/'audit/summary.json')
        assert not audit['cross_flags'] and len(audit['galleries'])==9
    return lock['arms']
def run(scope='expanded'):
    arms=verify_lock(scope)
    tests=dict(dev=bank('old','dev',False),pants=bank('pants',train=False))
    if scope=='expanded':
        for n in ('skirts','shirt','top3'):tests[n]=bank(n,train=False)
    dest=OUT if scope=='expanded' else OUT/'legacy'
    rows=[];attrs=[];delta=[];branches=[];keywords=[]
    for name,d in tests.items():
        tags=[t for t in arms if (name!='top3' or t.startswith('hold') or t=='old678')]
        base=evaluate(None,d)
        scores=dict(direct=base[None,:])
        rows.append(result(None,d,name))
        for tag in tags:
            rr=[]
            for seed in SEEDS:
                ck=load(MODELS/f'{tag}_{seed}.pt')
                assert not ({source for source,i in ck['train_ids']}&{name})
                if name=='dev':assert not {('old',r['i']) for r in d['rows']}&set(map(tuple,ck['train_ids']))
                a=evaluate(ck,d);rr.append(a)
                rows.append(result(ck,d,name))
                assert rows[-1]['hits20']==int((base<=20).sum())
            scores[tag]=np.stack(rr)
        ids=[r['group'] for r in d['rows']]
        for i,r in enumerate(d['rows']):
            item={k:r[k] for k in ('source','i','a','target','group','kind','guard','initial')}
            item.update({tag+'_'+str(seed):int(arr[j,i]) for tag,arr in scores.items() if tag!='direct' for j,seed in enumerate(SEEDS)})
            keywords.append(item)
        table(dest/'ranks'/(name+'.csv'),keywords);keywords=[]
        for k,mask in masks(name,d).items():
            for tag,arr in scores.items():
                a=arr[:,mask];hit=(a<=5)
                basehit=(base[mask]<=5)
                attrs.append(dict(test=name,stratum=k,arm=tag,total=int(mask.sum()),hits20=int(sum(base[mask]<=20)),
                        direct_hits5=int(basehit.sum()),hits5_mean=hit.sum(1).mean(),R5_mean=hit.mean()*100,
                        R5_sd=hit.mean(1).std(ddof=1)*100 if len(a)>1 else 0,gain5=(hit&~basehit).sum(1).mean(),loss5=(~hit&basehit).sum(1).mean()))
        for tag,arr in scores.items():
            inside=(base<=20)
            branches.append(dict(test=name,arm=tag,total=len(base),lost_recall=int(sum(~inside)),eligible=int(sum(inside)),
                                mean_hits5=(arr<=5).sum(1).mean(),miss_inside=(arr[:,inside]>5).sum(1).mean(),
                                R5_conditional=(arr[:,inside]<=5).mean()*100))
        table(dest/'seeds.csv',rows);table(dest/'means.csv',summarize(rows))
        table(dest/'strata.csv',attrs);table(dest/'bottlenecks.csv',branches)
        print('scored',name,len(tags),flush=True)
        for a,b in comparisons(scores):
            delta.append(difference(scores[a],scores[b],ids,dict(test=name,before=a,after=b)))
        table(dest/'deltas.csv',delta)
        print('bootstrap complete',name,flush=True)
    lines=summarize(rows)
    table(dest/'curves.csv',[r for r in lines if re.fullmatch('(old|top|fresh|mix|hold|add)[0-9]+|direct',r['arm'])])
if __name__=='__main__':run('legacy' if '--legacy' in sys.argv else 'expanded')
