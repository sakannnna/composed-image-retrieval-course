"""Freeze natural top-20 first. Encode only missing pictures, checkpoint every block."""
from core import *
import gc
from PIL import Image
def folder(name):
    for key in ('fiq','f200k','cirr','scenes','mit','zap'):
        if (HERE/key/name/'ids.json').exists():return HERE/key/name
    raise FileNotFoundError(name)
def scene(name):return name.startswith(('cirr','mit','zap')) or name in ('macir','whatsup')
def files(name):
    root=folder(name);ids=read(root/'ids.json');q=read(root/'queries.json')
    if (root/'paths.json').exists():
        paths=read(root/'paths.json');paths=[HERE/paths[i] for i in ids]
    else:paths=[root/'images'/(i+'.jpg') for i in ids]
    return ids,q,paths
def stage(name):
    path=CACHE/name;path.mkdir(exist_ok=True);return path
def sync():
    gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
def metrics(t):
    torch.cuda.synchronize()
    return dict(seconds=time.perf_counter()-t,max_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                max_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
def verify(name):
    d=stage(name);ids,q,paths=files(name)
    obs=dict(ids=ids,queries=q,sha256=[sha(p) for p in paths])
    if (d/'input.json').exists():assert read(d/'input.json')==obs,'new inputs require a fresh cache name'
    else:put(d/'input.json',obs)
    return obs
@torch.inference_mode()
def encode(name):
    start=time.perf_counter()
    d=stage(name);ids,q,paths=files(name)
    assert all('target' not in r and 'pair' not in r for r in q)
    ix={n:i for i,n in enumerate(ids)}
    assert len(ix)==len(ids)
    refs=torch.tensor([ix[r['a']] for r in q]);txt=[r['text'] for r in q]
    assert not any('$' in t for t in txt)
    obs=verify(name)
    if (d/'natural.pt').exists():return
    from train_lincir_adapter import Retriever
    from train_candidate_ranker import encode_captions
    from transformers import CLIPVisionModelWithProjection,CLIPImageProcessor
    from magiclens_fashion_run import load_model,gallery_features,query_features,CONVERTED
    assert CONVERTED.exists()
    print('encoding',name,len(ids),len(q),torch.cuda.get_device_name(),flush=True)
    clip=OLD/'weights/clip-vit-large-patch14'
    chunks=list(range(0,len(ids),384));known={}
    if name=='dress':
        saved=load(OLD/'cache/fashioniq_dress_val_vitl14.pt')
        known=dict(zip(saved['hashes'],saved['raw']))
    if name=='macir':
        saved=load(folder(name)/'reused.pt')
        known=dict(zip(obs['sha256'],saved['raw']))
    model=None;reused=sum(a in known for a in obs['sha256'])
    for i in chunks:
        path=d/f'clip_{i}.pt'
        if path.exists():continue
        current=obs['sha256'][i:i+384]
        miss=[j for j,h in enumerate(current) if h not in known]
        if miss and model is None:
            model=CLIPVisionModelWithProjection.from_pretrained(clip,local_files_only=True,torch_dtype=torch.float16).eval().cuda()
            processor=CLIPImageProcessor.from_pretrained(clip,local_files_only=True)
        for lo in range(0,len(miss),32):
            batch=miss[lo:lo+32];images=[]
            for j in batch:
                with Image.open(paths[i+j]) as im:images.append(im.convert('RGB'))
            pixels=processor(images=images,return_tensors='pt').pixel_values.cuda().half()
            x=model(pixel_values=pixels).image_embeds.float().cpu()
            assert torch.isfinite(x).all()
            known.update({current[j]:v for j,v in zip(batch,x)})
        put(path,torch.stack([known[h] for h in current]))
        print('clip',i,round(time.perf_counter()-start,1),flush=True)
    del model,known;sync()
    raw=torch.cat([load(d/f'clip_{i}.pt') for i in chunks])
    if not (d/'lin.pt').exists():
        if name=='macir':
            v=saved['lin'];bank=saved['text']
            missing=sorted(set(txt)-bank.keys())
            if missing:bank.update(zip(missing,encode_captions(missing)))
            text=torch.stack([bank[t] for t in txt]);lin=None
            assert len(v)==len(txt)
        else:
            unq=sorted(set(txt))
            if len(unq)<.85*len(txt):
                bank=dict(zip(unq,encode_captions(unq)))
                text=torch.stack([bank[t] for t in txt])
            else:text=encode_captions(txt)
            lin=Retriever()
            v=torch.cat([lin.predict(*lin.prefix(raw[refs[i:i+24]],txt[i:i+24])).cpu() for i in range(0,len(q),24)])
        put(d/'lin.pt',dict(lin=v,text=text))
        del lin;sync()
    l=load(d/'lin.pt')
    print('lincir',metrics(start),flush=True)
    model=load_model('cuda')
    for i in chunks:
        path=d/f'magic_{i}.pt'
        if not path.exists():put(path,gallery_features(model,paths[i:i+384],12))
        print('magic',i,round(time.perf_counter()-start,1),flush=True)
    mraw,bank=[torch.cat(x) for x in zip(*[load(d/f'magic_{i}.pt') for i in chunks])]
    mq,_=query_features(model,mraw,refs.tolist(),txt)
    del model;sync()
    a=l['lin']@F.normalize(raw,dim=-1).T;b=mq@bank.T
    if scene(name):
        top=torch.cat([rank((z(l,r)+z(m,r))/2,r)[0][:,:20].clone()
                       for l,m,r in zip(a.split(256),b.split(256),refs.split(256))])
    else:top=rank((z(a,refs)+z(b,refs))/2,refs)[0][:,:20].clone()
    assert (top!=refs[:,None]).all()
    put(d/'natural.pt',dict(ids=ids,lin=a,mag=b,raw=raw,text=l['text'],j=top))
    rec=dict(name=name,images=len(ids),queries=len(q),reused_clip=reused,**metrics(start))
    put(d/'encode.json',rec);print(rec,flush=True)

def schedule(name,external=False):
    d=stage(name);root=folder(name);ids,q,_=files(name);ext=load(d/'natural.pt')
    assert ext['ids']==ids
    j=ext['j']
    # Training labels are used only AFTER rankings are frozen, to skip unused Qwen vectors.
    # External mode processes every row without opening labels.
    if not external:
        ys=read(root/'labels.json')
        assert [r['i'] for r in q]==[r['i'] for r in ys]
        y=pos(ids,ys,j)
        keep=y>=0
        print('training hits',int(keep.sum()),len(ys),flush=True)
        info=[]
        for m in [min(128,len(q)),len(q)]:
            a=ys[:m]
            info.append(dict(n=m,hits=int(keep[:m].sum()),rate=float(keep[:m].float().mean()),
                attrs=dict(Counter(r['kind'] for r in a)),included=dict(Counter(r['kind'] for i,r in enumerate(a) if keep[i]))))
        print(info,flush=True);put(d/'coverage.json',info)
    else:keep=torch.ones(len(q),dtype=torch.bool)
    jobs=sorted({(n,r['guard']) for i,(r,row) in enumerate(zip(q,j.tolist())) if keep[i] and r['guard']!=None for n in [r['a']]+[ids[k] for k in row]})
    task=dict(external=external,jobs=[list(x) for x in jobs],natural_sha=sha(d/'natural.pt'))
    if (d/'tasks.json').exists():assert read(d/'tasks.json')==task
    else:put(d/'tasks.json',task)
    print(name,len(jobs),'attribute vectors',flush=True)
if __name__=='__main__':
    n=sys.argv[1]
    encode(n);schedule(n,'--external' in sys.argv or n=='top3' or scene(n))
