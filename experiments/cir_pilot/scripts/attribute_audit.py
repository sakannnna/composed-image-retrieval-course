"""Independent checks, tie sensitivity and within-scene ablations for the report."""
from open_attribute import *
from attribute_eval import pred,fit,records,evaluate,summarize,intervals,rank
import numpy as np
import math

def verify(split):
    data=read(OUT/f'{split}.json')
    groups=data['groups']
    assert len(groups)==dict(test=24,dev=40,real=200)[split]
    assert summarize(groups)==data['summary']
    if split=='dev':
        state={n:(s['state']//2,s['state']%2) for n,s in read(DATA/'manifest.json').items()}
    else:
        base=TEST if split=='test' else REAL
        manifest=read(base/'manifest.json')
        state={n:(i%2,i//2) for s in manifest['scenes'].values() for i,n in enumerate(s['state_files'])}
        if split=='real':
            for s in manifest['scenes'].values():
                for n in s['state_files']:
                    meta=manifest['images'][n]
                    assert (s['objects'].index(meta['subject']),s['relations'].index(meta['relation']))==state[n]
                    assert hashlib.sha256((REAL/'images'/n).read_bytes()).hexdigest()==meta['sha256']
        else:
            audit=read(TEST/'visual_audit.json')
            for key,s in manifest['scenes'].items():
                assert audit[key]['accepted'] and audit[key]['observed_states']==s['layout']
    assert len(state)==2*len(groups)
    paths=[p for _,_,ps,_ in scenes(split) for p in ps]
    digests={hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    assert len(digests)==len(paths)
    for g in groups:
        rows=g['rows']
        assert len({tuple(r['options'][:2]) for r in rows})==1
        assert len({r['text'] for r in rows})==2 and len({r['ref'] for r in rows})==2
        for j,r in enumerate(rows):
            a=state[r['ref']];k=j%2
            assert len(set([r['ref'],*r['options']]))==4
            for h,n in enumerate(r['options']):
                b=state[n]
                correct=b[k]==a[k] and b[1-k]!=a[1-k]
                assert correct==(h==r['gold']) and (h==2)==all(x!=y for x,y in zip(a,b))
            for s in r['scores'].values():assert len(s)==3 and all(math.isfinite(v) for v in s)
    out={}
    for m in data['summary']:
        ties=0; expected=0;best=0
        for g in groups:
            for r in g['rows']:
                s=r['scores'][m]; choices=[i for i,x in enumerate(s) if max(s)-x<=1e-8]
                if r['gold'] in choices:
                    expected+=1/len(choices)
                    best+=1
                    ties+=len(choices)>1
        out[m]=dict(random_tiebreak=round(expected,2),best_possible=best,tied_including_gold=ties)
    return digests,out

def extra(groups):
    result={}
    for direction in ('horizontal','vertical'):
        subset=[g for g in groups if g['scene'].endswith(direction)]
        assert len(subset)==100
        result[direction]=summarize(subset)
    pairs={}
    for m in ('direct','single','uniform','keep'):
        w=l=both=neither=0
        for g in groups:
            for r in g['rows']:
                a=pred(r['scores']['fusion'])==r['gold']
                b=pred(r['scores'][m])==r['gold']
                w+=a and not b;l+=b and not a;both+=a and b;neither+=not a and not b
        pairs[m]=dict(wins=w,losses=l,both=both,neither=neither)
    return dict(direction=result,paired=pairs)

def gallery_check():
    data=read(OUT/'gallery.json')
    meta=read(REAL/'manifest.json')['images']
    assert len(data['rows'])==800
    assert len({(r['ref'],r['task']) for r in data['rows']})==800
    for r in data['rows']:
        a=meta[r['ref']]
        def valid(n):
            b=meta[n]
            assert n!=r['ref'] and a['anchor']==b['anchor']
            return (a['subject']==b['subject'])==(r['task']==0) and (a['relation']==b['relation'])==(r['task']==1)
        assert valid(r['example'])
        for v in r['models'].values():
            assert valid(v['top'])==(v['rank']==1)
    print('Gallery verified',len(data['rows']))

def main():
    seen=set();ties={}
    for split in ['dev','test','real']:
        hashes,ties[split]=verify(split)
        assert not seen & hashes
        seen.update(hashes)
    result=extra(read(OUT/'real.json')['groups'])
    result['ties']=ties
    gallery_check()
    save(OUT/'audit.json',result)
    print('Unique images',len(seen),'Paired',result['paired'])
    for k,v in result['direction'].items():
        print(k,{m:x['3']['correct'] for m,x in v.items()})
    print('Direct judgment given all correct ties', {s:x['direct'] for s,x in ties.items()})

if __name__=='__main__':main()
