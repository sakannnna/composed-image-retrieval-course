"""Build a fixed, non-training shoe test with bidirectional, unique catalog answers."""
from collections import Counter,defaultdict
from pathlib import Path
from itertools import combinations
from PIL import Image
import argparse,csv,hashlib,io,json,re,sys,zipfile,zlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SRC=ROOT/'mit/dataset.zip'
SRC_SHA='ebd1b4bce5fcd9918f12d78ab7f1160dd3cccb61d9887301958d5bca96b03d4b'
OFFICIAL='https://vision.cs.utexas.edu/projects/finegrained/utzap50k/'
FILES={'ut-zap50k-data.zip':'3fe11bf5842084b65b9ef9535a4b2fd8be9e6167b8d866a43e11f4c98a03330a',
       'readme.txt':'25a3b819891306692720c9292fa2d34e5f6b13a8aeba6c33d52e6cd5eaba80d7'}
N=2048
BASE='dataset/ut-zappos/_images/'
GATE=('Brand','ColorID','Category','SubCategory','Gender')
B_FIELDS=('ToeStyle','Closure','HeelHeight')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def key(x):return hashlib.sha256(('zap-scale-20261229|'+str(x)).encode()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def atomic(p,b):
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():
        if p.read_bytes()==b:return
        assert p.parent==HERE/'preview','refusing to change frozen file '+str(p)
    t=p.with_suffix('.part');t.write_bytes(b);t.replace(p)
def save(p,v):atomic(p,json.dumps(v,ensure_ascii=False,indent=1).encode())
def metadata():
    for n,h in FILES.items():
        p=HERE/n
        if not p.exists():
            import requests
            r=requests.get(OFFICIAL+n,timeout=(10,60));r.raise_for_status()
            assert hashlib.sha256(r.content).hexdigest()==h
            atomic(p,r.content)
        assert sha(p)==h
    with zipfile.ZipFile(HERE/'ut-zap50k-data.zip') as z:
        rows=list(csv.DictReader(io.StringIO(z.read('ut-zap50k-data/meta-data.csv').decode('latin1'))))
        data=z.read('ut-zap50k-data/image-path.mat')
        # Pinned v5 MATLAB zlib payload. Verify alignment against every independent product ID.
        assert data[:6]==b'MATLAB' and data[128:132]==b'\x0f\0\0\0'
        paths=[x.decode('utf8') for x in re.findall(rb'[^\x00]+[.]jpg',zlib.decompress(data[136:]))]
    assert len(paths)==len(rows)==len(set(paths))==50025
    for r,path in zip(rows,paths):
        assert path.split('/')[-1].removesuffix('.jpg').replace('.','-')==r['CID']
        r['Brand']=path.split('/')[-2]
        r['ProductID'],r['ColorID']=r['CID'].split('-')
        r['path']=BASE+path
    by_id={r['CID']:r for r in rows}
    assert len(by_id)==50025
    return by_id

def only_value(v):return v and ';' not in v
def signature(r,f):return (r['ProductID'],) if f=='Material' else tuple(r[k] for k in GATE)
def changed(a,b,f):
    return [k for k in a if k not in ('CID','path','ProductID','ColorID') and a[k]!=b[k]]==[f]

def find_pairs(data,available):
    audit={}
    options=[]
    for f in (*B_FIELDS,'Material'):
        groups=defaultdict(list)
        for n,r in data.items():groups[signature(r,f)].append(n)
        candidates=set()
        for g,items in groups.items():
            if len(items)<2 or not all(g):continue
            # Also count shoes which list the requested value alongside other values.
            counts=Counter(s for n in items for s in data[n][f].split(';'))
            unique=[n for n in items if n in available and only_value(data[n][f]) and counts[data[n][f]]==1]
            for i,j in combinations(unique,2):
                a,b=data[i],data[j]
                if not changed(a,b,f) or not a['Gender'] or not a['Brand']:continue
                if f in B_FIELDS and (a['ProductID']==b['ProductID'] or a['ColorID']!=b['ColorID']):continue
                if f=='Material' and (a['ProductID']!=b['ProductID'] or a['ColorID']==b['ColorID']):continue
                candidates.add((f,i,j))
        audit[f]=len(candidates)
        options+=sorted(candidates,key=key)
    return options,audit

def instruction(a,b,f):
    x,y=a[f].lower(),b[f].lower()
    if f=='Material':return f'Find the same shoe model in {y} instead of {x}. The color may differ.'
    if f=='HeelHeight':
        digits={'Flat':'flat','Under 1in':'under 1 inch','1in - 1 3/4in':'1-1.75 inches',
                '2in - 2 3/4in':'2-2.75 inches','3in - 3 3/4in':'3-3.75 inches',
                '4in - 4 3/4in':'4-4.75 inches','5in & over':'at least 5 inches'}
        x,y=digits[a[f]],digits[b[f]]
    feature={'Closure':'closure','ToeStyle':'toe style','HeelHeight':'heel height'}[f]
    return f'Change the {feature} from {x} to {y}. Keep the same brand, catalog color, shoe type and intended wearer.'

def select(data,available,options):
    used=set();chosen=[];used_blocks=set()
    # B before A. Prioritize the less frequent toe-style and closure changes.
    for f,i,j in options:
        a,b=data[i],data[j]
        block=signature(a,f)
        products={a['ProductID'],b['ProductID']}
        if products&used or block in used_blocks:continue
        if len(chosen)*2+2>N:break
        chosen.append((f,i,j));used.update(products);used_blocks.add(block)
    gallery=[n for f,i,j in chosen for n in (i,j)]
    for n in sorted(available,key=key):
        if len(gallery)==N:break
        pid=data[n]['ProductID']
        if pid not in used:
            gallery.append(n);used.add(pid)
    assert len(gallery)==len(set(gallery))==N
    return chosen,sorted(gallery,key=key)

def images(z,data,ids):
    files={};hashes={}
    for n in ids:
        p=HERE/'images'/(n+'.jpg')
        b=z.read(data[n]['path'])
        atomic(p,b)
        with Image.open(io.BytesIO(b)) as im:im.load();assert im.format=='JPEG' and min(im.size)>=50
        files[n]=p.relative_to(ROOT).as_posix()
        hashes[n]=hashlib.sha256(b).hexdigest()
    return files,hashes

def internal(files):
    sys.path.insert(0,str(ROOT/'audit'))
    from fingerprints import compute,pairs
    fp={}
    for n,path in files.items():
        b=(ROOT/path).read_bytes()
        pix,ph,dh,thumb=compute(b)
        fp[n]=(hashlib.sha256(b).hexdigest(),pix,int(ph,16),int(dh,16),thumb)
    return [(a,b,tag) for a,b,tag,*_ in pairs(fp) if tag!='check']

def build(preview):
    data=metadata()
    assert sha(SRC)==SRC_SHA
    banned=set() if preview else set(read(HERE/'exclude.json'))
    skips=[];prim=HERE/'preview' if preview else HERE/'zapval'
    with zipfile.ZipFile(SRC) as z:
        matching={n for n,r in data.items() if r['path'] in z.NameToInfo}
        for cycle in range(10):
            available=matching-banned
            options,stats=find_pairs(data,available)
            chosen,ids=select(data,available,options)
            paths,hashes=images(z,data,ids)
            conflict=internal(paths)
            if not conflict:break
            skips.extend(conflict)
            banned.update(b for a,b,tag in conflict)
        else:raise RuntimeError('dedup failed')
    labels=[];questions=[];quality=[]
    for pair,(f,n,m) in enumerate(chosen,1):
        tag='A' if f=='Material' else 'B'
        group=f'z{pair:04d}'
        for ref,tgt in [(n,m),(m,n)]:
            a,b=data[ref],data[tgt]
            i=len(labels)+1
            text=instruction(a,b,f)
            # Confirm the stated target exists uniquely in the source catalog, not just the sampled gallery.
            assert signature(a,f)==signature(b,f)
            assert changed(a,b,f) and a[f]!=b[f]
            questions.append(dict(i=i,a=ref,text=text,guard=0))
            labels.append(dict(i=i,target=tgt,kind=f,group_id=group,pair=pair,subset=tag))
            quality.append(dict(i=i,group_id=group,subset=tag,ref=ref,target=tgt,field=f,old=a[f],new=b[f],
                                product1=a['ProductID'],product2=b['ProductID'],brand=a['Brand'],color1=a['ColorID'],
                                color2=b['ColorID'],category=a['Category'],subcategory=a['SubCategory'],gender=a['Gender'],
                                text=text))
    assert len(set(hashes.values()))==len(ids)
    assert len(set(q['a'] for q in questions))==len(questions)
    assert len(set(x['target'] for x in labels))==len(labels)
    assert not any('$' in q['text'] for q in questions)
    report=dict(source=len(data),exact_source_path=len(matching),input_exclusions=0 if preview else len(read(HERE/'exclude.json')),
                initial_matches=stats,internal_exclusions=skips,gallery=len(ids),
                gallery_products=len({data[n]['ProductID'] for n in ids}),pairs=len(chosen),
                queries=len(questions),unique_texts=len({q['text'] for q in questions}),
                paired_products=len({data[q['a']]['ProductID'] for q in questions}),
                kinds=Counter(x['kind'] for x in labels),subsets=Counter(x['subset'] for x in labels),
                categories=Counter(r['category'] for r in quality),brands=len({r['brand'] for r in quality}),
                archive_sha=SRC_SHA,metadata_sha=FILES)
    print(report,flush=True)
    for name,obj in {'paths':paths,'hashes':hashes,'ids':ids,'queries':questions,'labels':labels,
                     'stats':report,'products':{n:data[n] for n in ids}}.items():
        save(prim/(name+'.json'),obj)
    sio=io.StringIO(newline='')
    c=csv.DictWriter(sio,fieldnames=list(quality[0]))
    c.writeheader();c.writerows(quality)
    atomic(prim/'quality.csv',sio.getvalue().encode('utf-8-sig'))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--preview',action='store_true')
    build(ap.parse_args().preview)
