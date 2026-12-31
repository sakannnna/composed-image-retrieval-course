"""Re-index the complete MA-CIR and What'sUp galleries as supplemental full-gallery tests."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib, json, os

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD=ROOT.parent/'cir_pilot'
DATA=OLD/'data'
RESULTS=OLD/'results'

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    b=json.dumps(obj,ensure_ascii=False,indent=1).encode()
    if p.exists():
        assert p.read_bytes()==b,f'{p} differs from frozen index'
        return
    t=p.with_suffix('.tmp'); t.write_bytes(b); t.replace(p)
def generate(name,src,ids,q,labels,docs,known=None):
    assert len(ids)==len(set(ids)) and set(ids)=={p.name for p in (src/'images').glob('*.jp*g')}
    paths={n:Path(os.path.relpath(src/'images'/n,ROOT)).as_posix() for n in ids}
    checks={n:sha(ROOT/path) for n,path in paths.items()}
    if known is not None:assert known==checks
    assert [r['i'] for r in q]==[r['i'] for r in labels] and len(set(r['i'] for r in q))==len(q)
    assert all(r['a'] in checks and l['target'] in checks and r['a']!=l['target'] for r,l in zip(q,labels))
    assert all('$' not in r['text'] and r['text'].strip() and set(r)=={'i','a','text','guard'} for r in q)
    pairs={(r['a'],l['target']) for r,l in zip(q,labels)}
    groups=defaultdict(set)
    for r,l in zip(q,labels):
        for n in (r['a'],l['target']):groups[n].add(l['group_id'])
    assert all(len(g)==1 for g in groups.values())
    stats=dict(name=name,gallery=len(ids),unique_image_sha256=len(set(checks.values())),queries=len(q),
               unique_references=len({r['a'] for r in q}),unique_targets=len({l['target'] for l in labels}),
               endpoint_images=len(groups),ordered_pairs=len(pairs),unordered_pairs=len({tuple(sorted(p)) for p in pairs}),
               unique_texts=len({r['text'] for r in q}),unique_ref_text=len({(r['a'],r['text']) for r in q}),
               groups=len({l['group_id'] for l in labels}),kinds=Counter(l['kind'] for l in labels),
               operations=Counter(l['operation'] for l in labels),
               sources={p.relative_to(OLD).as_posix():sha(p) for p in docs})
    for key,obj in {'ids':ids,'paths':paths,'hashes':checks,'queries':q,'labels':labels,'stats':stats}.items():
        save(HERE/name/(key+'.json'),obj)
    print(stats,flush=True)

def whatsup():
    src=DATA/'whatsup_paired_transfer_20261126'
    docs=[src/(key+'.json') for key in ('queries','answers','manifest')]
    rows,answers,manifest=map(read,docs)
    state=manifest['images'];ids=sorted(state)
    assert len(ids)==400 and len(rows)==len(answers)==1200
    assert len({v['subject'] for v in state.values()})>1
    # Cross-check uniqueness of the intended state in the new 400-photo gallery.
    assert len({(v['subject'],v['relation'],v['anchor']) for v in state.values()})==400
    queries=[];labels=[]
    for i,row in enumerate(rows,1):
        key=row['qid'];assert key==f'w{i:04}'
        ans=answers[key];a=row['reference'];t=ans['target']
        x,y=state[a],state[t]
        assert x['anchor']==y['anchor']
        mask=int(x['subject']!=y['subject'])+2*int(x['relation']!=y['relation'])
        assert t in row['candidates'] and ans['mask']==mask and mask in (1,2,3)
        kind={1:'object',2:'position',3:'both'}[mask]
        queries.append(dict(i=i,a=a,text=row['instruction'],guard=0))
        labels.append(dict(i=i,qid=key,target=t,kind=kind,operation=kind,group_id=ans['pair_id'],
                           scene=ans['scene'],variant=ans['template_variant']))
    assert len(set(l['group_id'] for l in labels))==50
    assert len({(r['a'],r['text']) for r in queries})==1200
    assert len({(r['a'],l['target']) for r,l in zip(queries,labels)})==1200
    assert Counter(l['kind'] for l in labels)==dict(object=400,position=400,both=400)
    generate('whatsup',src,ids,queries,labels,docs,{n:v['sha256'] for n,v in state.items()})

def macir():
    src=DATA/'MACIR_dataset'
    docs=[src/'meta_data/macir_meta_full.json',src/'meta_data/image_ids.json',RESULTS/'frozen_split.json']
    rows,ids,split=map(read,docs)
    assert sha(docs[0])==split['metadata_sha256'] and sha(docs[1])==split['gallery_sha256']
    assert len(ids)==2298 and len(rows)==1913
    dev=set(split['development_ids'])
    assert set(range(1913))-dev==set(split['heldout_ids'])
    queries=[];labels=[]
    family=lambda k:Path(k).stem.split('_edit_')[0]
    for i,row in enumerate(rows):
        a=row['reference_image'];t=row['target_image'];text=row['relative_caption']
        assert family(a)==family(t)
        queries.append(dict(i=i,a=a,text=text,guard=0))
        labels.append(dict(i=i,target=t,kind=row['composition_type'],operation=row['condition_type'],
                           group_id=family(a),legacy_split='development' if i in dev else 'heldout'))
    assert len({l['group_id'] for l in labels})==286
    generate('macir',src,ids,queries,labels,docs)
if __name__=='__main__':
    whatsup();macir()
