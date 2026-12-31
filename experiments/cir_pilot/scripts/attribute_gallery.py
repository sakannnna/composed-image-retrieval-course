"""Larger gallery retrieval on real photographs. One embedding per image per field."""
from open_attribute import REAL,OUT,scenes,read,save,Probe,ASK,roles
from collections import defaultdict
import sys

def pools():
    sets=defaultdict(list)
    for scene,_,paths,texts in scenes('real'):
        key=scene.split('-')[0]+'-'+scene.split('-')[-1]
        sets[key].extend(paths)
    for key,items in sets.items():
        assert len(set(items))==len(items)
        texts=next(t for s,_,p,t in scenes('real') if p[0] in items)
        yield key,sorted(items),texts

def encode():
    from PIL import Image
    import torch
    model=Probe()
    for key,paths,texts in pools():
        emb=[[],[]]
        for p in paths:
            with Image.open(p) as im:
                x=im.convert('RGB')
            for k,f in enumerate(roles(texts[0])):
                emb[k].append(model.run([x],ASK.format(f))[0])
        obj,pos=[torch.stack(v).double() for v in emb]
        u=obj@obj.T;v=pos@pos.T
        save(OUT/(key+'.json'),dict(files=[p.name for p in paths],obj=u.tolist(),pos=v.tolist()))
        print(key,len(paths),flush=True)

def clip():
    import clip4cir_fashion_run as runner
    from paired_edits_model_scores import score_clip4cir
    import torch
    import torch.nn.functional as F
    paths=sorted({p for _,ps,_ in pools() for p in ps})
    ix={p:i for i,p in enumerate(paths)}
    rows=[(p,t) for _,ps,ts in pools() for p in ps for t in ts]
    with torch.inference_mode():
        model,combiner,hashes=runner.load_models()
        assert hashes==read(runner.OUT/'summary.json')['sha256']
        g=runner.image_features(model,paths)
        q,_,_=runner.queries(model,combiner,g,[ix[p] for p,t in rows],[t for p,t in rows])
        s=q@F.normalize(g).T
        ref=F.normalize(g)@F.normalize(g).T
    base={};row=0
    for key,ps,ts in pools():
        cols=[ix[p] for p in ps]
        base[key]=dict(files=[p.name for p in ps],ref=ref[cols][:,cols].tolist(),
                        cir=s[row:row+2*len(ps)][:,cols].reshape(len(ps),2,len(ps)).tolist())
        row+=2*len(ps)
    save(OUT/'gallery_baselines.json',base)

def evaluate():
    import numpy as np
    meta=read(REAL/'manifest.json')['images']
    base=read(OUT/'gallery_baselines.json')
    results=[]
    for key,paths,texts in pools():
        data=read(OUT/(key+'.json'))
        assert data['files']==base[key]['files']==[p.name for p in paths]
        for i,n in enumerate(data['files']):
            names=data['files']
            obj=np.array(data['obj'][i]);pos=np.array(data['pos'][i])
            for k,t in enumerate(texts):
                target=[j for j,b in enumerate(names) if j!=i and
                    (meta[n]['subject']==meta[b]['subject'])==(k==0) and
                    (meta[n]['relation']==meta[b]['relation'])==(k==1)]
                assert len(target)==(1 if k==0 else len(names)//2-1)
                scores=dict(clip4cir=base[key]['cir'][i][k],reference=base[key]['ref'][i],
                            keep=[obj,pos][k],change=[-pos,-obj][k],single=[obj-pos,pos-obj][k])
                row=dict(pool=key,ref=n,instruction=t,task=k,size=len(names)-1,positives=len(target),
                         example=names[target[0]],models={})
                for method,s in scores.items():
                    order=sorted((j for j in range(len(names)) if j!=i),key=lambda j:-s[j])
                    r=next(idx for idx,j in enumerate(order,1) if j in target)
                    row['models'][method]=dict(top=names[order[0]],rank=r,tie=bool(abs(s[order[0]]-s[order[1]])<=1e-8))
                results.append(row)
    stats={}
    for k in (0,1):
        rows=[r for r in results if r['task']==k]
        stats[k]={'random':np.mean([r['positives']/r['size'] for r in rows])}
        for method in rows[0]['models']:
            vals=[r['models'][method] for r in rows]
            stats[k][method]=dict(top1=sum(v['rank']==1 and not v['tie'] for v in vals),
                     top5=sum(v['rank']<=5 for v in vals),ties=sum(v['tie'] for v in vals))
    print(stats)
    save(OUT/'gallery.json',dict(summary=stats,rows=results))

if __name__=='__main__':
    {'qwen':encode,'clip':clip,'eval':evaluate}[sys.argv[1]]()
