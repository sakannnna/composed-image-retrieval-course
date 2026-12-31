"""Read locked models. Compare identically seeded systems on full galleries."""
from general import *
from inventory import describe_rows
from score import groups
def rows_csv(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def indicators(name,rs):
    out={}
    if name=='cirrval':
        flags={int(r['i']):r for r in rows_csv(HERE/'cirr/lexical_rows.csv') if r['source']==name}
        for k in 'color position count action environment view add_remove size_shape human animal vehicle food built compound'.split():
            out[k]=np.array([flags[r['i']][k]=='1' for r in rs])
        out['no_color_word']=~out['color']
    else:
        for field in ('operation','kind','legacy_split','subset'):
            if field not in rs[0]:continue
            for k in sorted(set(r[field] for r in rs)):out[field+'_'+k]=np.array([r[field]==k for r in rs])
        if name in ('pants','skirts'):out['noncolor']=np.array([r['kind']!='color' for r in rs])
    return out
def record_general(names):
    records=[];data={};runs=[]
    for n in names:
        a=load(CACHE/(n+'.pt'));data[n]=a['rows']
        d=CACHE/n;tm=read(d/'encode.json');at=read(d/'attribute.json')
        runs.append(dict(pool=n,images=len(a['ids']),queries=len(a['rows']),clip_reused=tm['reused_clip'],
             retrieval_s=tm['seconds'],retrieval_peak_MiB=tm['max_allocated_MiB'],qwen_vectors=at['vectors'],
             attribute_compute_s=at['compute_s'],attribute_peak_MiB=at['max_allocated_MiB']))
    data['cirr_train']=sum([data[n] for n in CS],[])
    data['state_train']=sum([data[n] for n in MS],[])
    data['human_train']=data['cirr_train']+bank('old','train',False)['rows']+sum([bank(n,train=False)['rows'] for n in ('top1','top2','top3','dress')],[])
    data['with_states']=data['human_train']+data['state_train']
    data['max_train']=data['with_states']+bank('auto',train=False)['rows']
    for name,rs in data.items():
        for stage,q in [('all',rs),('in20',[r for r in rs if r['initial']<=20])]:
            z=describe_rows(name,q)
            for k in ('noun','new','set_id'):
                if all(k in r for r in q):z['distinct_'+k]=len({r[k] for r in q})
            records.append(dict(stage=stage,**z))
    table(GENERAL/'data.csv',records);table(GENERAL/'resources.csv',runs)
def run():
    lock=read(GENERAL/'lock.json');extra=read(OUT/'expanded_lock.json')
    assert not read(HERE/'audit/scenes_summary.json')['cross_flags']
    for k,v in lock['inputs'].items():assert sha(CACHE/(k+'.pt'))==v
    for k,v in lock['code'].items():assert sha(HERE/k)==v
    mix=groups(extra['arms'],'mix')[-1]
    tags=['old678',groups(extra['arms'],'top')[-1],mix]+lock['arms']
    for tag in tags:
        for seed in S:
            key=f'{tag}_{seed}'
            assert sha(MODELS/(key+'.pt'))==(lock['models']|extra['models'])[key]
    domains=['cirrval','mitval','macir','whatsup']
    if (CACHE/'zapval.pt').exists():domains.append('zapval')
    record_general(CS+MS+['cirrdev']+domains)
    tests=domains+['pants','skirts','shirt','dev','cirrdev']
    rows=[];attrs=[];deltas=[]
    for name in tests:
        d=bank('old','dev',False) if name=='dev' else bank(name,train=False)
        rs=d['rows'];base=evaluate(None,d)
        scores=dict(direct=base[None,:]);rows.append(result(None,d,name))
        test_ids={tuple(v) for v in design(d)}
        for tag in tags:
            a=[]
            for seed in S:
                ck=load(MODELS/f'{tag}_{seed}.pt')
                assert not test_ids.intersection(map(tuple,ck['train_ids']))
                a.append(evaluate(ck,d));rows.append(result(ck,d,name))
            scores[tag]=np.stack(a)
        flat=[]
        for i,r in enumerate(rs):
            item={k:r[k] for k in ('source','i','a','target','group','kind','guard','initial')}
            item.update({tag+'_'+str(seed):int(arr[j,i]) for tag,arr in scores.items() if tag!='direct' for j,seed in enumerate(S)})
            flat.append(item)
        table(GENERAL/'ranks'/(name+'.csv'),flat)
        for k,mask in indicators(name,rs).items():
            if not mask.any():continue
            for tag,arr in scores.items():
                a=arr[:,mask];hit=(a<=5);basehit=(base[mask]<=5)
                attrs.append(dict(test=name,stratum=k,arm=tag,total=int(mask.sum()),hits20=int(sum(base[mask]<=20)),
                        direct_hits5=int(basehit.sum()),hits5_mean=hit.sum(1).mean(),R5_mean=hit.mean()*100,
                        R5_sd=hit.mean(1).std(ddof=1)*100 if len(a)>1 else 0,gain5=(hit&~basehit).sum(1).mean(),loss5=(~hit&basehit).sum(1).mean()))
        table(GENERAL/'seeds.csv',rows);table(GENERAL/'means.csv',summarize(rows));table(GENERAL/'strata.csv',attrs)
        cir=groups(tags,'cirr')
        pairs=[('direct','human_balanced'),('old678','human_balanced'),(mix,'human_balanced'),
               (mix,'human_equal'),('human_balanced','all_states'),('old678','all_states'),('human_equal','all_states'),
               ('old678','all_sources'),('all_states','all_sources')]
        if name=='cirrval':pairs+=list(zip(cir,cir[1:]))+[(cir[0],cir[-1]),(cir[-1],'human_balanced')]
        for a,b in pairs:
            deltas.append(difference(scores[a],scores[b],[r['group'] for r in rs],dict(test=name,before=a,after=b)))
        table(GENERAL/'deltas.csv',deltas)
        print(name,len(rs),{t:round(np.mean(a<=5)*100,3) for t,a in scores.items()},flush=True)
    table(GENERAL/'transfer.csv',[row for row in summarize(rows) if row['arm'] in ('direct','old678',mix,'human_balanced','all_states','human_equal','all_sources')
                             and row['test'] not in ('dev','cirrdev')])
if __name__=='__main__':run()
