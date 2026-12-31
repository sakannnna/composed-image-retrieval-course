from anti_set import *
from open_attribute import Probe,ASK,SAME,DIRECT
from attribute_eval import rank
import torch,time,numpy as np
from PIL import Image
def parts(t):
    k,e=sorted(t.rstrip('.').split('. '),key=lambda x:not x.startswith('Keep '))
    assert k.startswith('Keep ')
    obj='type of the small object'
    pos='position of the small object relative to the furniture'
    if e.startswith('Place it '):
        return obj,pos,'Is the small object '+e[9:]+'?'
    assert e.startswith('Change the small object to ')
    return pos,obj,'Is the small object '+e.split(' to ')[1]+'?'

def run():
    rows,names,paths=inputs()
    model=Probe()
    photos={n:Image.open(p).convert('RGB') for n,p in zip(names,paths)}
    cache=OUT/'qcache.json'
    cfg=read(ROOT/'results/开放属性检索_20261209/model.json')
    signature=sha(BENCH/'queries.json')+sha(Path(__file__))
    lookup={}
    if cache.exists():
        old=read(cache)
        if old['signature']==signature:lookup=old['lookup']
    jobs={}; pairs=set()
    for r in rows:
        a=r['reference'];t=r['instruction'];k,f,request=parts(t)
        for b in r['candidates']:
            jobs[(a,b,DIRECT.format(t))]=0
            jobs[(b,'',request+' Answer Yes or No only.')]=0
            for field in (k,f):
                pairs.add((*sorted([a,b]),field))
                for u,v in [(a,b),(b,a)]:jobs[(u,v,SAME.format(field))]=0
    pending=[('|'.join([a,b,p]),[photos[a],photos[b]] if b else [photos[a]],p) for a,b,p in jobs if '|'.join([a,b,p]) not in lookup]
    print('pending',len(pending),flush=True)
    for i in range(0,len(pending),160):
        for key,y in model.batch(pending[i:i+160]):lookup[key]=y
        save(cache,dict(signature=signature,lookup=lookup))
        print('scored',len(lookup),flush=True)
    d=dict(direct={},same={},dist={})
    for field in sorted({x[2] for x in pairs}):
        vec={n:model.run([photos[n]],ASK.format(field))[0].cpu() for n in names}
        for a,b,f in pairs:
            if f!=field:continue
            key='|'.join([a,b,f])
            d['dist'][key]=float(1-vec[a]@vec[b])
            d['same'][key]=sum(lookup['|'.join([u,v,SAME.format(f)])] for u,v in [(a,b),(b,a)])/2
    scores={}
    for r in rows:
        a=r['reference'];t=r['instruction'];k,f,request=parts(t)
        general=f'Keep the {k} the same and change the {f}.'
        tmp=[]
        for b in r['candidates']:
            direct=lookup['|'.join([a,b,DIRECT.format(t)])]
            d['direct']['|'.join([a,b,general])]=direct
            z=rank(a,b,general,d,cfg)
            goal=lookup['|'.join([b,'',request+' Answer Yes or No only.'])]
            z.update(target=goal,explicit=float(-np.logaddexp(0,-z['keep'])-np.logaddexp(0,-goal)))
            tmp.append(z)
        for key in tmp[0]:scores.setdefault(key,[]).append([v[key] for v in tmp])
    save(OUT/'qwen.json',dict(scores=scores,queries=sha(BENCH/'queries.json')))
    print('done',len(rows))
if __name__=='__main__':run()
