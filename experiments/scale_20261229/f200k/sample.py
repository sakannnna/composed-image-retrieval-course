"""Blind quality audit. Draw before viewing. Never load retrieval scores or model output."""
import random,csv
from build import HERE,read,save

def draw(name,seed):
    p=HERE/name
    exclude=set(read(p/'exclude.json')) if name=='pants4' else set()
    q=read(p/'queries.json');y=read(p/'labels.json')
    pool=[i for i in range(0,len(q),2) if {q[i]['a'],q[i+1]['a']}.isdisjoint(exclude)]
    sample=[]
    for i in random.Random(seed).sample(pool,24):
        assert y[i]['pair']==y[i+1]['pair'] and y[i]['target']==q[i+1]['a'] and y[i+1]['target']==q[i]['a']
        sample.append(dict(source=name,seed=seed,pool=len(pool),pair=y[i]['pair'],i=i,reverse_i=i+1,
                          a=q[i]['a'],b=q[i+1]['a'],edit=q[i]['text'],kind=y[i]['kind']))
    save(HERE/(name+'_sample.json'),sample)
    return sample

if __name__=='__main__':
    report=[]
    for name,seed in [('pants4',20261229),('skirts',20261230)]:
        if not (HERE/name/'manifest.json').exists():continue
        sample=draw(name,seed)
        print(name,sample[0]['pool'],len(sample))
        judgments=HERE/(name+'_judgments.json')
        if not judgments.exists():continue
        notes=read(judgments)
        qa=read(HERE/name/'quality.json')
        assert sorted(map(int,notes))==sorted(r['pair'] for r in sample)
        for r in sample:
            attr,other,note=notes[str(r['pair'])]
            assert attr in ['yes','no','unclear'] and other in ['yes','no','unclear']
            meta=qa[r['pair']]
            assert meta['pair']==r['pair']
            r.update(attribute_agrees=attr,other_change=other,note=note,
                     support=meta['support'],conflict=meta['conflict'],
                     supported=meta['support']==2 and not meta['conflict'])
        report.extend(sample)
        with (HERE/(name+'_review.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(sample[0]));w.writeheader();w.writerows(sample)
        for k in ['attribute_agrees','other_change']:
            print(k,{v:sum(r[k]==v for r in sample) for v in ['yes','no','unclear']})
        print('matches edit, no clear collateral change',sum(r['attribute_agrees']=='yes' and r['other_change']=='no' for r in sample))
    if len(report)==48:
        summary=[]
        for name in ['pants4','skirts','pooled']:
            for attr in ['all','color']:
                for status in ['all',True,False]:
                    subset=[r for r in report if (name=='pooled' or name==r['source']) and
                            (attr=='all' or attr==r['kind']) and (status=='all' or status==r['supported'])]
                    row=dict(source=name,kind=attr,supported=status,pairs=len(subset))
                    for k in ['attribute_agrees','other_change']:
                        for v in ['yes','no','unclear']:row[k+'_'+v]=sum(r[k]==v for r in subset)
                    row['agrees_no_other']=sum(r['attribute_agrees']=='yes' and r['other_change']=='no' for r in subset)
                    summary.append(row)
        with (HERE/'review_stats.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
