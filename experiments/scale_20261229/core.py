"""Shared read-only interface to the frozen CIR study. No historical entry points run."""
import ast, json, csv, hashlib, os, sys, time, re
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'cir_pilot'
SRC=OLD/'scripts'
ORIG=OLD/'results/双路学习重排_20261209'
DUAL=OLD/'results/全库多路召回_20261209'
NAT=OLD/'results/自然召回与属性重排_20261209'
TOP=OLD/'results/真实商品多改与漏改_20261126'
CACHE=HERE/'cache'
OUT=HERE/'results'
for directory in [CACHE,OUT]: directory.mkdir(exist_ok=True)
torch.set_num_threads(2)
sys.dont_write_bytecode=True
os.environ.update(USE_FLAX='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
sys.path.insert(0,str(SRC))

def definitions(filename,names,scope=None):
    # Whitelist named definitions only. Ignore module initializers, fixed mkdirs and mains.
    file=SRC/(filename+'.py')
    tree=ast.parse(file.read_text(encoding='utf-8-sig'))
    tree.body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    assert {n.name for n in tree.body}==set(names)
    exec(compile(tree,str(file),'exec'),globals() if scope is None else scope)
definitions('summarize_validation_statistics',['components'])
definitions('recall_run',['rank','z'])
definitions('transfer_rank',['groups_for','Residual','build_x','features','pos','ranks','counts'])

def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def load(path):return torch.load(path,weights_only=True,map_location='cpu')
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def tmp(path):
    assert path.resolve().is_relative_to(HERE)
    path.parent.mkdir(exist_ok=True,parents=True)
    return path.with_suffix(path.suffix+'.tmp')
def put(path,obj):
    p=tmp(path)
    if path.suffix=='.pt':torch.save(obj,p)
    else:p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
    p.replace(path)
def table(path,rows):
    if not rows:return
    p=tmp(path)
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
    p.replace(path)
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def attach(name,ids,rs,j,s,x):
    assert len(set(ids))==len(ids)
    assert j.size()==s.size()==(len(rs),20)
    assert (j.sort(1).values.diff(dim=1)>0).all()
    assert all(r['a'] not in [ids[k] for k in row] for r,row in zip(rs,j.tolist()))
    assert list(x)==load(ORIG/'full.pt')['cols']
    y=pos(ids,rs,j)
    gs=groups_for(rs)
    if name in ('macir','whatsup'):gs=[r['group_id'] for r in rs]
    if name.startswith(('mit','zap')):gs=[r['group_id'] for r in rs]
    for i,r in enumerate(rs):
        r.update(source=name,group=name+'/'+str(gs[i]),initial=int(y[i])+1 if y[i]>=0 else 21)
    out=dict(rows=rs,y=y,s=s,x=features(x,list(x)),cols=list(x),j=j,ids=ids)
    put(CACHE/(name+'.pt'),out)
    print(name,len(ids),len(rs),len(set(gs)),counts(np.array([r['initial'] for r in rs])),flush=True)
    return out

def historic():
    mf=read(TOP/'manifest.json');ids=mf['ids']
    rs=read(NAT/'shortlist.json')
    assert [r['i'] for r in rs]==mf['queries'] and sha(NAT/'shortlist.json')==read(NAT/'initial.json')['sig']
    g=load(DUAL/'queries.pt');m=load(DUAL/'magic.pt');h=load(DUAL/'qwen.pt');v=load(TOP/'gallery.pt')
    assert ids==g['ids']==m['ids']==h['ids']==v['ids']
    cap=OLD/'data/fashioniq_toptee_val/cap.toptee.val.json'
    assert sha(cap)==mf['caption_sha256']
    q=[dict(i=r['i'],a=r['a'],text=' '.join(r['caps']),guard=r['guard']) for r in rs]
    j,s,x=build_x(ids,q,g['sim'],m['sim'],v['raw'],torch.stack([g['emb'][r['text']] for r in q]),h['h'])
    assert torch.equal(j,load(DUAL/'lists.pt')['equal'][:,:20])
    del g,m,h,v
    caps=read(cap);part=read(ORIG/'split.json')
    for r in q:
        r['target']=caps[r['i']]['target']
        r['split']='dev' if r['i'] in part['dev'] else 'train'
        r['kind']='guard_'+str(r['guard'])
    for k in part: assert [r['i'] for r in q if r['split']==k]==part[k]
    for r,g in zip(q,groups_for(q)):
        assert (r['split']=='dev')==(int(hashlib.sha256(str(g).encode()).hexdigest(),16)%5==0)
    d=attach('old',ids,q,j,s,x)
    assert Counter((r['split'],r['initial']<=20) for r in q)=={('dev',True):157,('train',True):678,('dev',False):197,('train',False):819}
    ext=load(ORIG/'external.pt');ids=ext['ids'];ix={n:i for i,n in enumerate(ids)}
    h=torch.full((3,len(ix),2048),float('nan'))
    bank=load(ORIG/'features.pt');assert bank['signature']==sha(ORIG/'tasks.json')
    for (n,f),v in bank['vectors'].items():h[f,ix[n]]=v
    p=OLD/'data/fashion200k_pants/queries.json';assert ext['qs']==sha(p)
    q=read(p)
    j,s,x=build_x(ids,q,ext['lin'],ext['mag'],ext['raw'],ext['text'],h)
    assert torch.equal(j,ext['j'])
    rows=read(ORIG/'rows.json')
    for r,a,row in zip(q,rows,j.tolist()):
        assert all(a[k]==r[k] for k in r) and a['top']['direct']==[ids[k] for k in row]
        r.update(target=a['target'],kind=a['kind'],pair=a['pair'],split='test')
    attach('pants',ids,q,j,s,x)
    assert counts(np.array([r['initial'] for r in q]))==[34,69,94,120]
    put(OUT/'history_sha.json',{str(p.relative_to(OLD)):sha(p) for p in [TOP/'gallery.pt',NAT/'shortlist.json',cap,*[DUAL/n for n in ['queries.pt','magic.pt','lists.pt','qwen.pt']],*[ORIG/n for n in ['split.json','train.json','full.pt','features.pt','external.pt','rows.json']],*[SRC/(n+'.py') for n in ['transfer_rank','recall_run','summarize_validation_statistics']]]})
if __name__=='__main__':historic()
