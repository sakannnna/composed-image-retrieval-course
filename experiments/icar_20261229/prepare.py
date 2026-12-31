"""Project historical inputs onto a label-free view. Encode requested values once."""
from base import *
from language import parse
import time, ast
TRAIN=['old','top1','top2','top3','dress','cirr1','cirr2','cirr3']
DEV=['old','cirrdev']
ALL=TRAIN+['cirrdev']+TEST
def path(name):return C/f'{name}_public.pt'
def natural(name):
    if name=='old':return P/'results/真实商品多改与漏改_20261126/gallery.pt'
    if name=='pants':return P/'results/双路学习重排_20261209/external.pt'
    return S/f'cache/{name}/natural.pt'
def audit_guard(name,rows):
    # The legacy guard must agree with a text-only decision even on evaluation rows.
    if name in ('pants','skirts'):
        colours=set('black blue gray grey white green brown red pink purple beige orange yellow gold silver navy burgundy ivory khaki multicolor'.split())
        expected=[0 if r['text'].lower().split()[-1] in colours else 1 for r in rows]
    elif name in ['old','top1','top2','top3','shirt','dress']:
        file=P/'scripts/top20.py';env=dict(re=re)
        nodes=ast.parse(file.read_text(encoding='utf8')).body
        selected=[n for n in nodes if (isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None) in ['keep','rx']) or
                 (isinstance(n,ast.FunctionDef) and n.name=='parse')]
        exec(compile(ast.Module(body=selected,type_ignores=[]),str(file),'exec'),env)
        orig=read(P/'data/fashioniq_toptee_val/cap.toptee.val.json') if name=='old' else None
        caps=[orig[r['i']]['captions'] if orig else r['caps'] for r in rows]
        assert [' '.join(c) for c in caps]==[r['text'] for r in rows]
        expected=[env['parse'](c)['guard'] for c in caps]
    else:expected=[0]*len(rows)
    assert expected==[r['guard'] for r in rows],name
def profile(name):
    # A gallery supplies its available visual fields. They are shared by every query.
    return {'whatsup':'tabletop','zapval':'footwear','pants':'apparel','skirts':'apparel',
        'shirt':'apparel','old':'apparel','top1':'apparel','top2':'apparel','top3':'apparel','dress':'apparel'}.get(name,'general')
def project(name):
    d=data(name);n=load(natural(name))
    assert n['ids']==d['ids']
    if name!='old':assert torch.equal(n['j'],d['j'])
    assert torch.isfinite(d['x']).all()
    audit_guard(name,d['rows'])
    if name in TEST:
        assert (d['x'][:,:,13].bool().all(1)==torch.tensor([r['guard'] is not None for r in d['rows']])).all()
    ids=d['ids'];ref=indices(d);j=d['j']
    assert j.size()==(len(ref),20) and (j!=ref[:,None]).all() and (j.sort(1).values.diff(dim=1)>0).all()
    texts=[r['text'] for r in d['rows']]
    research=dict(profile=profile(name),x=d['x'],s=d['s'],j=j,ids=ids,ref=ref,texts=texts,
                  raw=F.normalize(n['raw'].float(),dim=-1))
    if name=='whatsup':
        w=load(C/'wu.pt');assert w['ids']==ids
        research['fields']=w['h']
    save(path(name),research)
    return texts
def terms(p):
    from verify_values import goals
    return set([p['positive'],p['negative'],*goals(p)])-{''}
@torch.inference_mode()
def encode(phrases):
    from transformers import CLIPTextModelWithProjection,CLIPTokenizer
    wd=P/'weights/clip-vit-large-patch14'
    tokenizer=CLIPTokenizer.from_pretrained(wd,local_files_only=True)
    model=CLIPTextModelWithProjection.from_pretrained(wd,local_files_only=True,torch_dtype=torch.float16).eval().cuda()
    vectors=[]
    for i in range(0,len(phrases),64):
        tx=['a photo of '+s for s in phrases[i:i+64]]
        ids=tokenizer(tx,padding=True,max_length=77,truncation=True,return_tensors='pt').input_ids.cuda()
        vectors.append(F.normalize(model(input_ids=ids).text_embeds.float(),dim=-1).cpu())
        if i%4096==0:print(i,len(phrases),flush=True)
    return torch.cat(vectors)
def main():
    t=time.monotonic();vocab=set();log=[]
    for name in ALL:
        texts=project(name);params=[parse(s) for s in texts]
        for p in params:vocab.update(terms(p))
        save(O/f'parses/{name}.json',params)
        log.append(dict(gallery=name,count=len(texts),pos=sum(bool(p['positive']) for p in params),
                 neg=sum(bool(p['negative']) for p in params),keep=sum(bool(p['keep']) for p in params),
                 **Counter(p['mode'] for p in params)))
        print(name,len(texts),len(vocab),round(time.monotonic()-t,1),flush=True)
    save(O/'coverage.csv',log)
    p=C/'phrases.pt';lex=sorted(vocab)
    if not p.exists():save(p,dict(lex=lex,x=encode(lex)))
    a=load(p);assert a['lex']==lex and torch.isfinite(a['x']).all()
    print('complete',len(vocab),time.monotonic()-t,flush=True)
if __name__=='__main__':main()
