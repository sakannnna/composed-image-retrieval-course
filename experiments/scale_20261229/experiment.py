"""Research arms. This stage has no access to external labels."""
from fit import *
def size(d):return len(d['rows'])
def select(d,fn):return take(d,[i for i,r in enumerate(d['rows']) if fn(r)])
def pools(scope):
    data={'old':bank('old','train')}
    if scope=='legacy':return data
    for s in ('top1','top2','top3','dress','auto'):data[s]=bank(s)
    return data
def axes(d,seed):
    sizes=[n for n in [100,300,678,1500,2250,3000] if n<size(d)]+[size(d)]
    return nested(d,seed,sizes)

def plan(d,seed):
    old=d['old'];sub=axes(old,seed)
    for n,b in sub.items():
        yield 'old'+str(n),b,'full',0
        if n<678:yield 'fixed_old'+str(n),b,'full',11
    for kind in ['linear','wide','noattr','noimage']:
        yield kind+'_old',old,kind,0
    if len(d)==1:return
    fresh=merge(*[d[k] for k in ('top1','top2','top3')])
    top=merge(old,fresh)
    dress=d['dress'];auto=d['auto'];allhuman=merge(top,dress)
    for name,pool in [('top',top),('fresh',fresh),('mix',allhuman)]:
        for n,b in axes(pool,seed).items():
            yield name+str(n),b,'full',0
            if name=='top' and n in (678,1500,size(top)):
                yield 'fixed_top'+str(n),b,'full',11
    for kind in ['linear','wide','noattr','noimage']:
        yield kind+'_top',top,kind,0
    for n,b in nested(fresh,seed,[n-678 for n in [1500,2250,3000] if n<size(top)]).items():
        yield 'add'+str(n+678),merge(old,b),'full',0
    # Same number of extra effective examples. Variations in category and language remain.
    a=size(auto)
    for k,p in [('top',fresh),('dress',dress),('auto',auto)]:
        yield 'plus_'+k,merge(old,nested(p,seed,[a])[a]),'full',0
    yield 'plus_dress_all',merge(old,dress),'full',0
    qual={r['pair']:r for r in read(HERE/'f200k/auto/quality.json')}
    def supported(r):
        z=qual[r['pair']];return z['support']==2 and not z['conflict']
    color=select(auto,lambda r:r['kind']=='color')
    yield 'plus_color',merge(old,color),'full',0
    yield 'plus_color_top',merge(old,nested(select(fresh,lambda r:r['kind']=='color'),seed,[size(color)])[size(color)]),'full',0
    good=select(color,supported);weak=select(color,lambda r:not supported(r))
    n=min(size(good),size(weak))
    for name,p in [('supported',good),('weak',weak),('random_color',color)]:
        yield 'plus_'+name,merge(old,nested(p,seed,[n])[n]),'full',0
    novel=select(auto,lambda r:not qual[r['pair']]['old_frame'])
    yield 'plus_novel',merge(old,novel),'full',0
    yield 'plus_same_n',merge(old,nested(auto,seed,[size(novel)])[size(novel)]),'full',0
    flags=set(read(HERE/'audit/within_pairs.json')['auto']['flags'])
    yield 'plus_filtered',merge(old,select(auto,lambda r:r['pair'] not in flags)),'full',0
    # Sensitivity to repeated photos and ambiguous queries in the original labels.
    clean=select(old,lambda r:r['i'] not in (452,1330,107,406))
    yield 'oldclean',clean,'full',0
    yield 'clean_top',merge(clean,fresh),'full',0
    # A separate same-category holdout experiment. No model trained on top3 may be used here.
    holdpool=merge(old,d['top1'],d['top2'])
    for n,b in axes(holdpool,seed).items():
        yield 'hold'+str(n),b,'full',0

def learn(scope):
    dev=bank('old','dev',False);d=pools(scope)
    keys={r['group'] for r in dev['rows']}
    records=[];composition=[];allmodels={};trees={}
    for seed in SEEDS:
        perseed=[];t0=time.monotonic()
        for tag,train,kind,steps in plan(d,seed):
            assert not keys&{r['group'] for r in train['rows']}
            assert all(r['split']=='train' and r['initial']<=20 for r in train['rows'])
            ck=fit(tag,train,dev,seed,kind,steps)
            assert ck['train_ids']==design(train)
            sr=Counter(r['source'] for r in train['rows'])
            if tag.startswith('hold'):assert not sr['top3']
            if re.fullmatch('(old|top|mix|fresh|hold|add)[0-9]+',tag):
                curve=re.sub('[0-9]','',tag)
                ids={tuple(a) for a in design(train)};keys2={r['group'] for r in train['rows']}
                prev,prevgs=trees.get((curve,seed),(set(),set()))
                assert prev<ids and prevgs<=keys2
                trees[curve,seed]=ids,keys2
            prod={n for r in train['rows'] for n in (r['a'],r['target'])}
            comps=dict(arm=tag,seed=seed,n=size(train),components=len(set(r['group'] for r in train['rows'])),
                       products=len(prod),unordered_pairs=len(set(tuple(sorted([r['a'],r['target']])) for r in train['rows'])),
                       ref_text=len(set((r['a'],' '.join(re.findall('[a-z0-9]+',r['text'].lower()))) for r in train['rows'])),
                       **{k:sr[k] for k in d})
            composition.append(comps);records.append(describe(ck));perseed.append(tag)
            allmodels[f'{tag}_{seed}']=sha(MODELS/f'{tag}_{seed}.pt')
        print(seed,len(perseed),round(time.monotonic()-t0,1),flush=True)
        table(OUT/(scope+'_training.csv'),records);table(OUT/(scope+'_composition.csv'),composition)
    put(OUT/(scope+'_lock.json'),dict(inputs={n:sha(CACHE/(n+'.pt')) for n in d},models=allmodels,
        code={n:sha(HERE/n) for n in ['fit.py','core.py','experiment.py','设计记录.md']},arms=perseed))
if __name__=='__main__':learn('legacy' if '--legacy' in sys.argv else 'expanded')
