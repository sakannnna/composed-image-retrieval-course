"""MIT-States: distinct object-state queries, noun-disjoint holdout. No trained feature selection."""
import sys,json,zipfile,hashlib,io
from pathlib import Path, PurePosixPath
from collections import defaultdict,Counter
from PIL import Image
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'audit'))
from fingerprints import scan,pairs
from download import SHA
def key(x):return hashlib.sha256(('state-scale-v1|'+str(x)).encode()).hexdigest()
def save(p,v):
    p.parent.mkdir(exist_ok=True,parents=True)
    data=json.dumps(v,ensure_ascii=False,indent=1).encode()
    if p.exists():
        assert data==p.read_bytes(),f'Changed data, choose a new directory: {p}'
        return
    t=p.with_suffix('.part');t.write_bytes(data);t.replace(p)
def matching(states,round_no):
    # A round-robin matching. Never repeat an unordered semantic pair across galleries.
    vs=sorted(states,key=key)
    if len(vs)%2:vs.append(None)
    if round_no>=len(vs)-1:return []
    for _ in range(round_no):vs=[vs[0],vs[-1]]+vs[1:-1]
    return [(a,b) for a,b in zip(vs[:len(vs)//2],vs[::-1]) if a and b]
def make():
    src=HERE/'dataset.zip'
    with src.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==SHA
    directory=HERE/'images';directory.mkdir(exist_ok=True)
    # Pre-inference review: same dog as CIRR val, same satellite view as an MIT training photo.
    blocked={'dataset/mitstates/images/small_dog/Dogs9.jpg',
             'dataset/mitstates/images/windblown_smoke/seawifs_safrica_smoke.jpg'}
    files=defaultdict(list)
    with zipfile.ZipFile(src) as z:
        for path in z.namelist():
            p=PurePosixPath(path)
            if not path.startswith('dataset/mitstates/images/') or p.suffix.lower() not in ('.jpg','.jpeg','.png'):continue
            if p.parent.name.count('_')!=1:continue
            state,noun=p.parent.name.split('_')
            if state in ('adj','NA',''):continue
            files[noun,state].append(path)
        print('source',len(files),sum(map(len,files.values())),flush=True)
        nouns=defaultdict(list)
        for noun,state in files:nouns[noun].append(state)
        names=sorted([n for n,a in nouns.items() if len(a)>=2],key=key)
        hold=set(names[:len(names)//4])
        choice=defaultdict(dict);taken=set();bad=[]
        for (noun,state),seq in sorted(files.items()):
            if noun not in names:continue
            want=1 if noun in hold else min(5,len(nouns[noun])-1+len(nouns[noun])%2)
            got=0
            for path in sorted(seq,key=key):
                if path in blocked:continue
                data=z.read(path);h=hashlib.sha256(data).hexdigest()
                if h in taken:continue
                try:
                    with Image.open(io.BytesIO(data)) as im:
                        im.load()
                        if min(im.size)<40:continue
                except (OSError,ValueError):bad.append(path);continue
                mid='ms_'+key(path)[:20];dest=directory/(mid+'.jpg')
                if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest()!=h:
                    part=dest.with_suffix('.part');part.write_bytes(data);part.replace(dest)
                d='mitval' if noun in hold else 'mit'+str(got+1)
                choice[d][noun,state]=(mid,path,h)
                taken.add(h);got+=1
                if got>=want:break
    print('selected',[(k,len(v)) for k,v in choice.items()],flush=True)
    idx={(k,v[0]):directory/(v[0]+'.jpg') for k,pool in choice.items() for v in pool.values()}
    fp=dict(scan(idx));exclude=set();near=[]
    for a,b,reason,*etc in pairs(fp):
        if reason=='check':continue
        # Remove suspected repeats, prefer preserving the unseen-noun evaluation.
        exclude.add(b if a[0]=='mitval' else a);near.append([a,b,reason,*etc])
    manifest=dict(sha256=SHA,invalid=bad,near=near,excluded_aliases=sorted(blocked),source_files=sum(map(len,files.values())),
                  noun_holdout=sorted(hold),source_classes=len(files),pools={})
    semantic=set();used=set()
    for d,pool in sorted(choice.items()):
        j=0 if d=='mitval' else int(d[3:])-1
        keep={k:v for k,v in pool.items() if (d,v[0]) not in exclude}
        ids=sorted([v[0] for v in keep.values()],key=key)
        qs=[];ys=[]
        for noun in names:
            if (d=='mitval')!=(noun in hold):continue
            for a,b in matching(nouns[noun],j):
                if (noun,a) not in keep or (noun,b) not in keep:continue
                x=keep[noun,a][0];y=keep[noun,b][0]
                assert not {x,y}&used
                used.update([x,y])
                pair=len(qs)//2
                for m,n,u,v in [(x,y,a,b),(y,x,b,a)]:
                    triple=(noun,u,v)
                    assert triple not in semantic
                    semantic.add(triple)
                    i=len(qs)
                    qs.append(dict(i=i,a=m,text=f'make it {v} instead of {u}',guard=0))
                    ys.append(dict(i=i,target=n,kind='state',pair=pair,group_id=noun,noun=noun,old=u,new=v))
        info=dict(gallery=len(ids),queries=len(qs),pairs=len(qs)//2,nouns=len({y['noun'] for y in ys}),states=len({y['new'] for y in ys}),
                  transitions=len(set((y['old'],y['new']) for y in ys)))
        assert len(qs)==len({a['a'] for a in qs}) and len(qs)>0
        for k,v in dict(queries=qs,labels=ys,ids=ids,paths={n:'mit/images/'+n+'.jpg' for n in ids},
                        hashes={v[0]:v[2] for v in keep.values()},files={v[0]:v[1] for v in keep.values()},stats=info).items():
            save(HERE/d/(k+'.json'),v)
        manifest['pools'][d]=info;print(d,info,flush=True)
    save(HERE/'manifest.json',manifest)
if __name__=='__main__':make()
