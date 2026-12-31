"""Train real-scene and pooled models; no test scores used for fitting or selection."""
from experiment import *
from contrasts import difference
GENERAL=OUT/'general'
S=range(41,46)
CS=['cirr1','cirr2','cirr3']
MS=['mit'+str(i) for i in range(1,6)]
def combined(names):
    return merge(*[bank(n) for n in names])
def regroups(data):
    # Split isolation is upstream. Here, sample whole directed/reverse pairs in the TRAIN pool.
    for r in data['rows']:
        r['group']=r['source']+'/'+'/'.join(sorted([r['a'],r['target']]))
    return data
def prepare():
    old=bank('old','train');fashion=merge(old,combined(['top1','top2','top3','dress']))
    cirr=regroups(combined(CS));mit=combined(MS)
    human=merge(fashion,cirr);big=merge(human,mit)
    orig=bank('old','dev',False);cd=bank('cirrdev',train=False)
    dev=merge(orig,cd)
    dev['partition']=[int((a['y']>=0).sum()) for a in (orig,cd)]
    cd['partition']=dev['partition'][1:]
    assert all(r['split']=='train' for r in big['rows'])
    assert all(r['split']=='dev' for r in dev['rows'])
    assert not {r[k] for k in ('a','target') for r in dev['rows']}&{r[k] for k in ('a','target') for r in big['rows']}
    return cirr,human,big,cd,dev
def train_all():
    audit=read(HERE/'audit/scenes_summary.json')
    assert set(CS+MS+['cirrdev','cirrval','mitval'])<=set(audit['checked'])
    assert not audit['cross_flags'],audit['cross_flags']
    cirr,human,big,cd,dev=prepare()
    maximum=merge(big,bank('auto'))
    sizes=[n for n in (678,1500,3000,6000,10000) if n<size(cirr)]+[size(cirr)]
    print('CIRR',sizes,'manual',size(human),'incl. states',size(big),'validation',dev['partition'],flush=True)
    records=[];files={}
    for seed in S:
        subsets=nested(cirr,seed,sizes)
        last=set();names=[]
        for n,a in subsets.items():
            keys=set(map(tuple,design(a)))
            assert last<keys and len(keys)==n
            last=keys
        specs=[('cirr'+str(n),a,cd,False) for n,a in subsets.items()]
        specs.extend([('human_equal',human,dev,False),('human_balanced',human,dev,True),('all_states',big,dev,False),
                      ('all_sources',maximum,dev,False)])
        for tag,d,sel,balance in specs:
            ck=fit(tag,d,sel,seed,balanced=balance)
            names.append(tag);files[f'{tag}_{seed}']=sha(MODELS/f'{tag}_{seed}.pt')
            z=Counter(r['source'] for r in d['rows'])
            records.append(dict(**describe(ck),balanced=balance,**z))
            print(tag,seed,size(d),ck['epoch'],round(ck['seconds'],2),flush=True)
            table(GENERAL/'training.csv',records)
    put(GENERAL/'lock.json',dict(models=files,arms=names,inputs={k:sha(CACHE/(k+'.pt')) for k in CS+MS+['cirrdev','old','top1','top2','top3','dress','auto']},
           code={k:sha(HERE/k) for k in ['fit.py','general.py','跨域扩容.md']},primary='human_balanced'))
if __name__=='__main__':train_all()
