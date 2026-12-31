"""Construct new disjoint Fashion200K pairs and evaluation galleries, without model scores."""
from collections import Counter,defaultdict
import argparse, json, re
import pyarrow.parquet as pq
from fetch import HERE,FILES,URL,verify
from photos import OLD,Photos,digest,read

vocab={
'color':'black blue gray grey white green brown red pink purple beige orange yellow gold silver navy burgundy ivory khaki multicolor',
'cut':'slim flared skinny straight tailored tapered wide-leg straight-leg slim-leg bootcut wide-legged cropped capri relaxed fitted slouchy loose pleated baggy high-rise mid-rise low-rise',
'fabric':'denim velvet cotton silk crepe wool jersey suede linen leather satin lace stretch polyester knit ponte jacquard corduroy twill cotton-blend wool-blend',
'print':'striped floral solid printed patterned checked plaid plain leopard paisley textured embroidered pinstripe polka-dot'}
KIND={w:k for k,ws in vocab.items() for w in ws.split()}
def key(s):return digest(('transfer41|'+str(s)).encode())
def save(p,v):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(v,ensure_ascii=False,indent=1),encoding='utf-8')
    t.replace(p)
def frames(title):
    a=title.split()
    for j,w in enumerate(a):
        if w in KIND and (j==0)==(KIND[w]=='color'):
            yield (KIND[w],tuple(a[:j]+['*']+a[j+1:])),w
def mentioned(w,caption):
    tokens=set(re.findall('[a-z]+(?:-[a-z]+)*',caption.lower()))
    return w in tokens or w in ('gray','grey') and bool(tokens&{'grey','gray'})
def pairs(rows,old_frames):
    blocks=defaultdict(list)
    for r in rows:
        for f,w in frames(r['title']):blocks[f].append((r['id'],w))
    used=set()
    for f,g in sorted(blocks.items(),key=lambda a:key(a[0])):
        g=sorted([a for a in g if a[0] not in used],key=lambda a:key(a[0]))
        for left,right in zip(g[::2],g[1::2]):
            if {left[1],right[1]}=={'gray','grey'}:continue
            assert left[1]!=right[1]
            used.update((left[0],right[0]))
            yield left,right,f,f in old_frames

def make(opt):
    out=HERE/opt.name
    old=read(OLD/'products.json')
    masks={f for r in old for f,w in frames(r['title'])}
    photos=Photos()
    photos.load_old()
    prior={r['id'] for r in old}
    prior.update(k.split('/')[-1] for k in photos.bytes.values())
    titles={r['title'] for r in old}
    for n in opt.exclude:
        for r in read(HERE/n/'products.json'):
            prior.add(r['id']);titles.add(r['title'])
            fp=photos.fp((HERE/n/'images'/(r['id']+'.jpg')).read_bytes())
            assert fp[0]==r['digest']
            photos.add(fp,n+'/'+r['id'])
    roots={};blocked=set()
    if opt.aliases:
        aliases=read(HERE/opt.aliases)
        assert set(opt.shards)<=set(aliases['shards'])
        roots=aliases['roots']
        blocked=set(aliases['blocked'])|{roots.get(k,k) for k in prior}
    pool=[];seen=set();ts=set();stat=Counter();bad=[]
    for shard in opt.shards:
        p=verify(shard)
        for batch in pq.ParquetFile(p).iter_batches(batch_size=256):
            for r in batch.to_pylist():
                if r['category1']!=opt.category:continue
                stat['views']+=1
                sku=r['item_ID'].split('_')[0];title=' '.join(r['category3'].lower().split())
                if not sku.isdigit() or len(title.split())<2:stat['invalid']+=1;continue
                if sku in prior or title in titles:stat['excluded_id_or_title']+=1;continue
                if sku in seen or title in ts:stat['repeat_id_or_title']+=1;continue
                if opt.aliases and roots[sku] in blocked:stat['excluded_component']+=1;continue
                raw=r['image']['bytes'];fp=photos.fp(raw)
                match=photos.match(fp)
                if match:
                    reason,other=match
                    stat['duplicate_'+reason]+=1
                    bad.append([sku,r['item_ID'],reason,other])
                    continue
                photos.add(fp,opt.name+'/'+sku);seen.add(sku);ts.add(title)
                if opt.aliases:blocked.add(roots[sku])
                pool.append(dict(id=sku,title=title,category=r['category2'],view=r['item_ID'],shard=shard,
                    digest=fp[0],pixel_sha256=fp[1],raw=raw,caption=r['text'] or ''))
    photos.con.commit()
    rows=sorted(pool,key=lambda r:key(r['id']))[:opt.gallery]
    if opt.gallery:assert len(rows)==opt.gallery
    idx={r['id']:r for r in rows}
    qs=[];ys=[];quality=[]
    for i,(left,right,f,same) in enumerate(pairs(rows,masks)):
        k,skeleton=f
        support=sum(mentioned(w,idx[a]['caption']) for a,w in (left,right))
        conflict=any(mentioned(w,idx[a]['caption']) for (a,_),(_,w) in [(left,right),(right,left)])
        quality.append(dict(pair=i,kind=k,a=left[0],b=right[0],skeleton=' '.join(skeleton),
                            old_frame=same,support=support,conflict=conflict,
                            same_subtype=idx[left[0]]['category']==idx[right[0]]['category']))
        for (a,w),(b,v) in [(left,right),(right,left)]:
            qs.append(dict(i=len(qs),a=a,text=f'replace {w} with {v}',guard=0 if k=='color' else 1))
            ys.append(dict(i=len(ys),target=b,kind=k,pair=i))
    assert len(qs)==len({q['a'] for q in qs})>0
    assert {q['a'] for q in qs}=={y['target'] for y in ys}<=set(idx)
    assert not set(idx)&prior and not {r['title'] for r in rows}&titles
    assert len(rows)==len(idx)==len({r['digest'] for r in rows})==len({r['pixel_sha256'] for r in rows})
    # Do not silently replace an existing finished variant.
    ids=list(idx)
    if (out/'manifest.json').exists():
        assert ids==read(out/'ids.json') and qs==read(out/'queries.json') and ys==read(out/'labels.json')
    images=out/'images';images.mkdir(parents=True,exist_ok=True)
    for r in rows:
        p=images/(r['id']+'.jpg')
        raw=r.pop('raw')
        if not p.exists() or digest(p.read_bytes())!=r['digest']:p.write_bytes(raw)
    info=dict(config=vars(opt),sources=[dict(url=URL+FILES[i]['path'],sha256=FILES[i]['lfs']['oid']) for i in opt.shards],
              filtering=dict(stat),eligible=len(pool),gallery=len(rows),n=len(qs),pairs=len(quality),
              kinds=dict(Counter(y['kind'] for y in ys)),pair_support=dict(Counter(q['support'] for q in quality)),
              pair_conflict=sum(q['conflict'] for q in quality),pairs_old_frame=sum(q['old_frame'] for q in quality),
              pairs_same_subtype=sum(q['same_subtype'] for q in quality),files={})
    for name,obj in [('ids',ids),('products',rows),('queries',qs),('labels',ys),('quality',quality),('dups',bad)]:
        file=out/(name+'.json')
        save(file,obj);info['files'][name]=digest(file.read_bytes())
    save(out/'manifest.json',info)
    print(info,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('category')
    p.add_argument('shards',type=int,nargs='+')
    p.add_argument('--gallery',type=int)
    p.add_argument('--exclude',nargs='+',default=[])
    p.add_argument('--aliases')
    make(p.parse_args())
