"""Independently check both directions against the entire source catalog, plus simple visual diagnostics."""
import argparse,csv,io
from collections import defaultdict,Counter
from PIL import Image
import numpy as np
from build import metadata,HERE,ROOT,read,atomic,save,sha,GATE,B_FIELDS

def pixels(p):
    with Image.open(p) as im:
        size=im.size
        rgb=np.asarray(im.convert('RGB').resize((136,102),Image.Resampling.BILINEAR),dtype=np.float32)
    mask=rgb.min(axis=-1)<215
    assert mask.sum()>50
    return size,mask,rgb[mask].mean(0)

def describe(facts):
    colors=np.array([r['foreground_rgb_mae'] for r in facts])
    shapes=np.array([r['silhouette_iou'] for r in facts])
    return dict(pairs=len(facts),color_id_equal=sum(r['same_color_id'] for r in facts),
                same_model=sum(r['same_product_id'] for r in facts),
                foreground_rgb_mae_p25_p50_p75=np.round(np.percentile(colors,[25,50,75]),3).tolist(),
                silhouette_iou_p25_p50_p75=np.round(np.percentile(shapes,[25,50,75]),3).tolist())

def check(preview):
    d=HERE/('preview' if preview else 'zapval')
    data=metadata()
    ids,paths,hashes,q,y,products=[read(d/(k+'.json')) for k in ['ids','paths','hashes','queries','labels','products']]
    assert len(ids)==2048 and len(set(ids))==len(set(hashes.values()))==len(products)==2048
    assert all(products[n]==data[n] and sha(ROOT/paths[n])==hashes[n] for n in ids)
    assert len(q)==len(y) and len(set(r['a'] for r in q))==len(q)
    index=defaultdict(list)
    for n,r in data.items():
        for material in set(r['Material'].split(';')):
            index[r['ProductID'],'Material',material].append(n)
        for field in B_FIELDS:
            for value in set(r[field].split(';')):
                index[tuple(r[k] for k in GATE),field,value].append(n)
    groups=defaultdict(set)
    pid_to_groups=defaultdict(set)
    seen=set()
    facts=[]
    dims=Counter()
    for r,l in zip(q,y):
        assert set(r)=={'i','a','text','guard'} and r['i']==l['i'] and r['guard']==0
        x,z=r['a'],l['target']
        a,b=data[x],data[z]
        f=l['kind'];g=l['group_id']
        assert x!=z and x in products and z in products
        assert a['Brand']==b['Brand']
        diffs={k for k in ['Category','SubCategory','HeelHeight','Insole','Closure','Gender','Material','ToeStyle'] if a[k]!=b[k]}
        assert diffs=={f}
        if l['subset']=='A':
            assert f=='Material' and a['ColorID']!=b['ColorID']
            k=a['ProductID']
        else:
            assert f in B_FIELDS and a['ProductID']!=b['ProductID']
            k=tuple(a[s] for s in GATE)
        assert index[k,f,b[f]]==[z] and index[k,f,a[f]]==[x]
        groups[g].add((x,z))
        pid_to_groups[a['ProductID']].add(g)
        if g in seen:continue
        seen.add(g)
        d1,m1,c1=pixels(ROOT/paths[x]);d2,m2,c2=pixels(ROOT/paths[z])
        dims[str(d1)]+=1;dims[str(d2)]+=1
        facts.append(dict(group_id=g,field=f,subset=l['subset'],source=x,target=z,
                          same_product_id=int(a['ProductID']==b['ProductID']),same_color_id=int(a['ColorID']==b['ColorID']),
                          foreground_rgb_mae=round(float(np.abs(c1-c2).mean()),4),
                          silhouette_iou=round(float((m1&m2).sum()/(m1|m2).sum()),5)))
    assert all(len(v)==2 and {(b,a) for a,b in v}==v for v in groups.values())
    assert all(len(v)==1 for v in pid_to_groups.values())
    assert len({products[n]['ProductID'] for n in ids})==len(ids)-sum(r['subset']=='A' for r in facts)
    out=dict(catalog_rows=len(data),directed_queries_checked=len(y),single_solution_count=len(y),
             unique_product_groups=len(groups),query_image_sizes=dims,
             by_subset={k:describe([r for r in facts if r['subset']==k]) for k in 'AB'},
             by_field={k:describe([r for r in facts if r['field']==k]) for k in ('Material',*B_FIELDS)})
    buf=io.StringIO(newline='')
    c=csv.DictWriter(buf,fieldnames=list(facts[0]))
    c.writeheader();c.writerows(facts)
    atomic(d/'visual_diagnostics.csv',buf.getvalue().encode('utf-8-sig'))
    save(d/'verification.json',out)
    print(out,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    check(p.parse_args().preview)

