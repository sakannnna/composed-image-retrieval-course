"""Recheck source annotations, identities and all original six-image hyperedges."""
from collections import Counter
from itertools import combinations
from prepare import HERE, NAMES, read, write, norm, hashlib
import csv

def check():
    names=NAMES+['cirrval']
    lex=list(csv.DictReader((HERE/'lexical_rows.csv').open(encoding='utf-8-sig')))
    indices={(x['source'],int(x['i'])) for x in lex}
    assert len(lex)==len(indices)
    sets={};gallery={};groups={};hashes={};sizes={}
    for name in names:
        d=HERE/name
        queries=read(d/'queries.json');labels=read(d/'labels.json')
        split='val' if name=='cirrval' else 'train'
        source=read(HERE/('cap.rc2.'+split+'.json'))
        gallery[name]=set(read(d/'ids.json'))
        hashes[name]=set(read(d/'hashes.json').values())
        assert set(read(d/'paths.json'))==gallery[name]
        sets[name]=set();groups[name]=set();prompts=set()
        for q,y in zip(queries,labels,strict=True):
            assert set(q)=={'i','a','text','guard'} and q['guard']==0 and '$' not in q['text']
            i=q['i'];r=source[i]
            assert (r['reference'],r['caption'],r['target_hard'],r['img_set']['id'])==(q['a'],q['text'],y['target'],y['set_id'])
            assert q['a'] in gallery[name] and y['target'] in gallery[name] and i==y['i']
            sets[name].add((split,y['set_id']))
            groups[name].update(r['img_set']['members'])
            prompts.add((q['a'],norm(q['text'])))
            indices.remove((name,i))
        if split=='train':assert len(prompts)==len(queries) and len(gallery[name])==len(hashes[name])
        else:assert list(range(4181))==[q['i'] for q in queries] and len(gallery[name])==2297
        sizes[name]={'gallery':len(gallery[name]),'queries':len(queries),'ref_prompt':len(prompts)}
    assert not indices
    for a,b in combinations(names,2):
        assert not any(k[a]&k[b] for k in [sets,gallery,groups,hashes])
    for r in read(HERE/'cap.rc2.train.json'):
        edge=set(r['img_set']['members'])
        assert sum(bool(edge&gallery[s]) for s in NAMES)<=1
    active=set.union(*(gallery[n] for n in NAMES))
    assert active.isdisjoint(read(HERE/'dedup.json')['removed'])
    assert active|set(read(HERE/'dedup.json')['removed'])==set(read(HERE/'split.rc2.train.json'))
    fp=Counter()
    with (HERE/'train_cross.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['other_source']!='train':continue
            if r['other_index'] in active:assert r['source']=='train' and r['index'] not in active
            fp[r['source']+'/'+r['match']]+=1
    result=dict(sizes=sizes,overlap_ids=0,overlap_sha=0,overlap_six_image_members=0,
                retained_train_phash_matches=0,before_exclusion_pair_flags=dict(fp))
    write(HERE/'checked.json',result)
    print(result)

if __name__=='__main__':check()
