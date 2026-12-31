"""Unify SKUs connected through ANY view or normalized short title, including unused photos."""
from collections import Counter
from pathlib import Path
from build import HERE, FILES, OLD, Photos, pq, read, save, verify, digest
from photos import DATA
import sys, numpy as np

def aliases(shards):
    ph=Photos()
    parent={};old=set();titles={};edges=[];stat=Counter()
    def find(x):
        parent.setdefault(x,x)
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    def join(a,b,why):
        x,y=find(a),find(b)
        if x!=y:
            parent[max(x,y)]=min(x,y)
            edges.append((a,b,why))
            stat[why]+=1
    def take(sku,b):
        fp=ph.fp(b)
        sha,px,dh,t=fp
        if sha in ph.bytes:return join(sku,ph.bytes[sha],'file')
        if px in ph.pixels:return join(sku,ph.pixels[px],'pixel')
        # Scan every nearby visual signature rather than only the first hit.
        for bucket in ph.buckets_of(dh):
            for other,(_,_,h,t2) in ph.buckets[bucket]:
                if (h^dh).bit_count()<=4 and sku!=other and np.abs(t.astype('int16')-t2).mean()<=3:
                    join(sku,other,'near')
        ph.add(fp,sku)
    for d in [OLD,*sorted(DATA.glob('fashioniq_*_val'))]:
        for p in sorted((d/'images').glob('*.jpg')):
            old.add(p.stem);take(p.stem,p.read_bytes())
    for r in read(OLD/'products.json'):
        titles[r['title']]=r['id']
    for i in shards:
        for batch in pq.ParquetFile(verify(i)).iter_batches(batch_size=256,columns=['item_ID','image','category3']):
            for r in batch.to_pylist():
                sku=r['item_ID'].split('_')[0]
                if not sku.isdigit():continue
                find(sku)
                title=' '.join(r['category3'].lower().split())
                if len(title.split())>=2:join(sku,titles.setdefault(title,sku),'title')
                take(sku,r['image']['bytes'])
        ph.con.commit()
        print(i,len(ph.bytes),len(parent),stat,flush=True)
    blocked={find(k) for k in old}
    roots={k:find(k) for k in sorted(parent)}
    file=HERE/('aliases_'+''.join(map(str,shards))+'.json')
    save(file,dict(shards=shards,counts=dict(stat),roots=roots,blocked=sorted(blocked),edges=edges))
    p=HERE/'pants4'
    if p.exists():
        invalid={k for k in read(p/'ids.json') if roots.get(k,k) in blocked}
        overlap=invalid&{q['a'] for q in read(p/'queries.json')}
        print('excluded from pilot gallery / queries',len(invalid),len(overlap),sorted(overlap),flush=True)
    print(file,flush=True)

if __name__=='__main__':aliases([int(i) for i in sys.argv[1:]])
