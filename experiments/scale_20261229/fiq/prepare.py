"""Create disjoint, de-duplicated FashionIQ pools without running old entry points."""
from collections import Counter,defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,ast,hashlib,io,json,os,re
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PILOT=ROOT.parent/'cir_pilot'
DATA=PILOT/'data'
digest=lambda b:hashlib.sha256(b).hexdigest()
read=lambda p:json.loads(p.read_bytes())
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    b=json.dumps(x,ensure_ascii=False,indent=1).encode()
    if p.exists() and p.read_bytes()==b:return
    t=p.with_suffix('.tmp')
    t.write_bytes(b)
    t.replace(p)

# Only execute the parser/constants; top20.py also contains legacy mkdir calls.
parser_file=PILOT/'scripts/top20.py'
nodes=ast.parse(parser_file.read_text(encoding='utf8')).body
selected=[n for n in nodes if (isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None) in ['keep','rx']) or
          (isinstance(n,ast.FunctionDef) and n.name=='parse')]
namespace={'re':re}
assert len(selected)==3
exec(compile(ast.Module(body=selected,type_ignores=[]),str(parser_file),'exec'),namespace)
parse=namespace['parse']

def attr_type(edits):
    fields=['sleeve','color','graphic']
    return '+'.join(fields[k] for k,pat in enumerate(namespace['rx']) if any(re.search(pat,s) for s in edits)) or 'other'

def norm_text(c):
    return ' '.join(re.findall(r'[a-z0-9]+',' '.join(c).lower()))

def fp(p):
    b=p.read_bytes()
    h=digest(b)
    with Image.open(io.BytesIO(b)) as img:
        rgb=img.convert('RGB')
        px=digest(str(rgb.size).encode()+rgb.tobytes())
        tiny=np.asarray(rgb.resize((32,32),Image.Resampling.LANCZOS),dtype=np.int16)
        gray=np.asarray(rgb.convert('L').resize((9,8),Image.Resampling.LANCZOS))
        dh=int.from_bytes(np.packbits(gray[:,1:]>gray[:,:-1]).tobytes(),'big')
    return h,px,dh,tiny

def keys(dh):
    # Six non-overlapping segments ensure no missed Hamming<=5 candidate.
    return [(k,(dh>>k)&2047) for k in (0,11,22,33,44,55)]

class Registry:
    def __init__(self):
        self.asin={};self.files={};self.pixels={};self.index=defaultdict(list)
    def add(self,src,n,item):
        h,px,dh,tiny=item
        k=(src,n)
        self.asin.setdefault(n,k);self.files.setdefault(h,k);self.pixels.setdefault(px,k)
        entry=(dh,tiny,k)
        for key in keys(dh): self.index[key].append(entry)
    def find(self,n,item):
        h,px,dh,tiny=item
        for what,d,v in [('id',self.asin,n),('file',self.files,h),('pixel',self.pixels,px)]:
            if v in d:return what,d[v]
        for key in keys(dh):
            for other,im,k in self.index[key]:
                if (dh^other).bit_count()<=5 and np.abs(tiny-im).mean()<=4.0:
                    return 'similar',k
        return None

def components(ids,rows):
    uf={n:n for n in ids}
    def root(i):
        while uf[i]!=i:uf[i]=uf[uf[i]];i=uf[i]
        return i
    for _,a,t,_,_ in rows:
        x,y=root(a),root(t)
        uf[max(x,y)]=min(x,y)
    groups=defaultdict(list)
    for n in ids:groups[root(n)].append(n)
    return groups

def partition(ids,rows,k):
    groups=components(ids,rows)
    by_id={}
    counts=[0]*k
    # Greedy largest-first allocation, fixed hash breaks ties.
    for g,names in sorted(groups.items(),key=lambda p:(-len(p[1]),digest(('scale20261229-'+p[0]).encode()))):
        pool=min(range(k),key=lambda i:counts[i])
        counts[pool]+=len(names)
        by_id.update(dict.fromkeys(names,pool))
    assert all(by_id[a]==by_id[t] for _,a,t,_,_ in rows)
    return [([n for n in ids if by_id[n]==j],[r for r in rows if by_id[r[1]]==j]) for j in range(k)]

def prepare(src,names,caps,folder,registry,outnames,known=None):
    paths={n:folder/(n+'.jpg') for n in names}
    available=[n for n in names if paths[n].is_file()]
    files=set(available)
    keep={}; dropped={n:['missing',None] for n in names if n not in files}
    audit=ROOT/'audit'
    if src=='toptee_train':
        assert read(audit/'toptee_train_size.json')['toptee']==len(files),'Complete audit/preflight.py train first'
        exclude=set(read(audit/'toptee_train_exclude.json')['toptee'])
        order={n:i for i,n in enumerate(names)}
        near=dict()
        for a,b in read(audit/'toptee_train_near.json'):
            assert order[a]<order[b]
            near.setdefault(b,a)
    else:
        exclude=set(read(audit/'fiq_prelim_exclude.json').get(src,[]))
    old=not outnames
    with ThreadPoolExecutor(6) as pool:
        for n,item in zip(available,pool.map(fp,[paths[n] for n in available])):
            if known is not None: assert item[0]==known[n],n
            if not old:
                prior=registry.find(n,item)
                if prior is None and n in exclude:prior=('audit_near',('previous' if src=='toptee_train' else 'old_toptee',None))
                if prior is None and src=='toptee_train' and n in near:prior=('audit_near',(src,near[n]))
                if prior is not None:
                    dropped[n]=prior
                    # Keep its alternative signatures in the registry for later pools.
                    registry.add(src,n,item)
                    continue
            registry.add(src,n,item)
            keep[n]=item[0]
    print(src,len(names),'->',len(keep),flush=True)
    if old:return
    rows=[];seen=set();reject={};seen_query=set()
    if src=='toptee_train':
        prior_texts={norm_text(x['captions']) for x in read(DATA/'fashioniq_toptee_val/cap.toptee.val.json')}
        grouped=defaultdict(set)
        for r in caps:grouped[r['candidate'],norm_text(r['captions'])].add(r['target'])
        ambiguous={k for k,values in grouped.items() if len(values)>1}
    for i,r in enumerate(caps):
        a,t,c=r['candidate'],r['target'],r['captions']
        if a not in keep or t not in keep:
            reject[i]='excluded endpoint'
            continue
        if a==t or len(c)!=2 or any(not x.strip() for x in c):
            reject[i]='invalid'
            continue
        prompt=norm_text(c)
        if src=='toptee_train':
            if (a,prompt) in ambiguous:
                reject[i]='ambiguous reference and instruction'
                continue
            if prompt in prior_texts:
                reject[i]='repeated toptee.val instruction'
                continue
        if (a,t) in seen or (a,prompt) in seen_query:
            reject[i]='repeated direction or query'
            continue
        seen.add((a,t));seen_query.add((a,prompt))
        rows.append((i,a,t,c,parse(c)))
    reasons=Counter((other[0] if other else 'missing')+'.'+kind for kind,other in dropped.values())
    audit={'source':src,'input_products':len(names),'input_queries':len(caps),'retained_products':len(keep),
           'retained_queries':len(rows),'dropped_by_reason':reasons,'query_reasons':Counter(reject.values()),
           'dropped':dropped,'excluded_queries':reject,'pools':{}}
    for name,(ids,sub) in zip(outnames,partition(list(keep),rows,len(outnames))):
        dest=HERE/name
        qs=[dict(i=i,a=a,text=' '.join(c),guard=p['guard'],caps=c) for i,a,t,c,p in sub]
        labs=[dict(i=i,target=t,kind=attr_type(p['edits'])) for i,a,t,c,p in sub]
        groups=components(ids,sub)
        used={n for _,a,t,_,_ in sub for n in (a,t)}
        assert len(set(ids))==len(ids) and used<=set(ids)
        meta={'source':src,'gallery':len(ids),'queries':len(sub),'used_products':len(used),
              'unique_references':len({r['a'] for r in qs}),'unique_targets':len({r['target'] for r in labs}),
              'unordered_pairs':len({tuple(sorted([a,t])) for _,a,t,_,_ in sub}),
              'components_with_queries':sum(len(g)>1 for g in groups.values()),
              'max_component':max(map(len,groups.values())),'kind':Counter(r['kind'] for r in labs),
              'guard':Counter(str(r['guard']) for r in qs),'mode':Counter(p['mode'] for _,a,t,c,p in sub),
              'parser_sha256':digest(parser_file.read_bytes())}
        for key,value in {'ids':ids,'paths':{n:Path(os.path.relpath(paths[n],ROOT)).as_posix() for n in ids},
                          'hashes':{n:keep[n] for n in ids},'labels':labs,'queries':qs,'stats':meta}.items():
            save(dest/(key+'.json'),value)
        print(name,meta,flush=True)
        audit['pools'][name]=meta
    save(HERE/(src+'_audit.json'),audit)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--top',action='store_true',help='Also process completed Toptee.train download')
    args=ap.parse_args()
    reg=Registry()
    top=DATA/'fashioniq_toptee_val'
    pants=DATA/'fashion200k_pants'
    prepare('old_toptee',read(top/'split.toptee.val.json'),[],top/'images',reg,[])
    prepare('old_pants',read(pants/'ids.json'),[],pants/'images',reg,[])
    for category in ['dress','shirt']:
        source=DATA/('fashioniq_'+category+'_val')
        doc=read(source/'manifest.json')
        hashes=doc.get('image_sha256') or {n:r['sha256'] for n,r in doc['photos'].items()}
        prepare(category,read(source/f'split.{category}.val.json'),read(source/f'cap.{category}.val.json'),source/'images',reg,[category],hashes)
    if args.top:
        doc=read(HERE/'download.json')
        names=read(HERE/'split.toptee.train.json')
        assert set(names)==set(doc['photos']), 'finish fetch.py before --top'
        hashes={n:r['sha256'] for n,r in doc['photos'].items() if 'sha256' in r}
        assert all((HERE/'images'/(n+'.jpg')).is_file() for n in hashes)
        prepare('toptee_train',names,read(HERE/'cap.toptee.train.json'),HERE/'images',reg,['top1','top2','top3'],hashes)
if __name__=='__main__':
    main()

