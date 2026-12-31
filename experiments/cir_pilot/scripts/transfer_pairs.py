"""Frozen external test construction. One view per item and title, no model scores."""
from transfer_fetch import *
from collections import Counter,defaultdict
from PIL import Image
import pyarrow.parquet as pq,io
vocab={
'color':'black blue gray grey white green brown red pink purple beige orange yellow gold silver navy burgundy ivory khaki multicolor',
'cut':'slim flared skinny straight tailored tapered wide-leg straight-leg slim-leg bootcut wide-legged cropped capri relaxed fitted slouchy loose pleated baggy high-rise mid-rise low-rise',
'fabric':'denim velvet cotton silk crepe wool jersey suede linen leather satin lace stretch polyester knit ponte jacquard corduroy twill cotton-blend wool-blend',
'print':'striped floral solid printed patterned checked plaid plain leopard paisley textured embroidered pinstripe polka-dot'}
kind={word:k for k,words in vocab.items() for word in words.split()}
def key(t):return hashlib.sha256(('transfer41|'+str(t)).encode()).hexdigest()
def make():
    p=F/'pants.parquet';image=F/'images';image.mkdir(exist_ok=True)
    assert sha(p)=='1587d14f31864d1294192a9cae83de47cab6d0fa3ab8d215da9eecff78e6c9fc'
    prev={sha(DATA/'images'/(n+'.jpg')) for n in read(PRE/'manifest.json')['ids']}
    taken=set();titles=set();seen=set();allrows=[]
    tab=pq.ParquetFile(p)
    for batch in tab.iter_batches(batch_size=256,columns=['item_ID','category1','category2','category3','image']):
        for r in batch.to_pylist():
            if r['category1']!='pants':continue
            sku=r['item_ID'].split('_')[0];title=' '.join(r['category3'].strip().lower().split())
            if not re.fullmatch('[0-9]+',sku) or sku in taken or title in titles or len(title.split())<2:continue
            raw=r['image']['bytes'];digest=hashlib.sha256(raw).hexdigest()
            if digest in seen or digest in prev:continue
            taken.add(sku);titles.add(title);seen.add(digest)
            allrows.append(dict(id=sku,title=title,category=r['category2'],view=r['item_ID'],digest=digest,raw=raw))
    rows=sorted(allrows,key=lambda r:key(r['id']))[:3072];assert len(rows)==3072
    blocks=defaultdict(list)
    for r in rows:
        raw=r.pop('raw')
        with Image.open(io.BytesIO(raw)) as im:im.load()
        (image/(r['id']+'.jpg')).write_bytes(raw)
        a=r['title'].split()
        for j,w in enumerate(a):
            if w in kind and (j==0)==(kind[w]=='color'):
                blocks[(kind[w],tuple(a[:j]+['*']+a[j+1:]))].append((r['id'],w))
    pairs=[];qs=[];ys=[];used=set()
    for (k,skeleton),group in sorted(blocks.items(),key=lambda a:key(a[0])):
        g=sorted([(n,w)for n,w in group if n not in used],key=lambda t:key(t[0]))
        for left,right in zip(g[::2],g[1::2]):
            if {left[1],right[1]}=={'gray','grey'}:continue
            used.update([left[0],right[0]]);pairs.append([left,right])
            for (a,old),(b,new) in [(left,right),(right,left)]:
                i=len(qs);text=f'replace {old} with {new}'
                qs.append(dict(i=i,a=a,text=text,guard=0 if k=='color' else 1))
                ys.append(dict(i=i,target=b,kind=k,pair=len(pairs)-1))
    assert len(used)==len(qs) and len(qs)>0
    save(F/'ids.json',[r['id'] for r in rows]);save(F/'products.json',rows)
    save(F/'queries.json',qs);save(F/'labels.json',ys)
    info=dict(source=url,sha256=sha(p),eligible=len(allrows),gallery=len(rows),n=len(qs),categories=dict(Counter(r['category'] for r in rows)),kinds=dict(Counter(y['kind'] for y in ys)),queries=sha(F/'queries.json'),labels=sha(F/'labels.json'))
    save(F/'manifest.json',info);print(info)
if __name__=='__main__':make()

