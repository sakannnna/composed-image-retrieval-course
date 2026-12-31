"""Same frozen Qwen3-VL-2B layer-21 representation as top20_qwen.py.
Use short-lived visual embeddings and persist normalized vectors in restartable blocks.
"""
from encode import *
ASK='Look at this photo. What is the {}? Answer with only the specific value, in one word or a short phrase. No explanation.'
FIELDS=['sleeve length of the garment','main color of the garment','presence of a large printed graphic on the front of the garment']

class Reader:
    def __init__(self,fields):
        from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
        p=OLD/'weights/Qwen3-VL-2B-Instruct'
        proc=self.proc=AutoProcessor.from_pretrained(p,local_files_only=True)
        proc.image_processor.size={'longest_edge':320*320,'shortest_edge':4096}
        proc.tokenizer.padding_side='left'
        m=Qwen3VLForConditionalGeneration.from_pretrained(p,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval().model
        self.m=m
        lm=m.language_model
        lm.layers=lm.layers[:21]
        lm.layers[-1].register_forward_hook(self.capture)
        m.cuda()
        self.templates=[]
        for field in fields:
            msg=[dict(role='user',content=[dict(type='image'),dict(type='text',text=ASK.format(field))])]
            self.templates.append(proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True))
        self.original=m.get_image_features
        m.get_image_features=self.cached
    def capture(self,m,args,h):
        self.out=F.normalize(h[:,-1].float(),dim=-1).cpu()
    def cached(self,pixel_values,image_grid_thw):
        items=[self.bank[n] for n in pixel_values]
        return [v[0] for v in items],[torch.cat(z) for z in zip(*[v[1] for v in items])]
    def block(self,ns,paths,tasks,bs=10):
        bank=self.bank={}
        for i in range(0,len(ns),min(12,bs+2)):
            batch=ns[i:i+min(12,bs+2)];imgs=[]
            for n in batch:
                with Image.open(paths[n]) as im:imgs.append(im.convert('RGB'))
            v=self.proc.image_processor(images=imgs,return_tensors='pt').to('cuda');g=v.image_grid_thw
            a,b=self.original(v.pixel_values,g)
            blocks=[torch.split(z,[len(h) for h in a]) for z in b]
            for k,n in enumerate(batch):bank[n]=(a[k],[c[k] for c in blocks],g[k])
        todo=sorted([(n,f) for n,f in tasks if n in bank],key=lambda r:(r[1],len(bank[r[0]][0])))
        saved={};token=self.proc.image_token
        for i in range(0,len(todo),bs):
            batch=todo[i:i+bs]
            tx=[self.templates[f].replace(token,token*len(bank[n][0])) for n,f in batch]
            x=self.proc.tokenizer(tx,padding=True,return_tensors='pt').to('cuda')
            x['image_grid_thw']=torch.stack([bank[n][2] for n,f in batch])
            x['pixel_values']=[n for n,f in batch]
            assert (x.input_ids==self.m.config.image_token_id).sum().item()==sum(len(bank[n][0]) for n,f in batch)
            self.m(**x,use_cache=False)
            assert torch.isfinite(self.out).all() and torch.allclose(self.out.norm(dim=1),torch.ones(len(batch)),atol=1e-5)
            saved.update({nf:v.clone() for nf,v in zip(batch,self.out)})
        self.bank={}
        return saved

@torch.inference_mode()
def run(name,first=False):
    t=time.perf_counter();d=stage(name);verify(name)
    tasks=read(d/'tasks.json');assert sha(d/'natural.pt')==tasks['natural_sha']
    ids,q,paths=files(name);paths=dict(zip(ids,paths))
    fields=FIELDS.copy()
    if name.startswith('pants') or name=='auto':fields[0]='leg length of the pants'
    if name=='skirts':fields[0]='length of the skirt'
    if scene(name):fields[0]='main subject or object in the scene'
    jobs=tasks['jobs'];names=sorted(set(n for n,f in jobs))
    signature=digest([sha(d/'tasks.json'),fields,ASK])
    print('jobs',name,len(names),len(jobs),fields,flush=True)
    reader=None;bs=10;vecs={};stats=[]
    for i in range(0,len(names),192):
        ns=names[i:i+192];p=d/f'attribute_{i}.pt'
        if not p.exists():
            if reader is None:reader=Reader(fields)
            start=time.perf_counter()
            while True:
                try:
                    block=reader.block(ns,paths,jobs,bs)
                    break
                except torch.cuda.OutOfMemoryError:
                    if bs<=2:raise
                    bs//=2;reader.bank={};sync()
            rec=dict(start=i,pictures=len(ns),vectors=len(block),batch=bs,**metrics(start))
            put(p,dict(signature=signature,stats=rec,vectors=block))
        data=load(p);assert signature==data['signature']
        stats.append(data['stats']);vecs.update(data['vectors'])
        print(stats[-1],round(time.perf_counter()-t,2),flush=True)
        if first:
            put(d/'pilot.json',dict(**stats[-1],wall_with_load=time.perf_counter()-t));return
    assert sorted(vecs)==list(map(tuple,jobs))
    put(d/'attribute.json',dict(fields=fields,job_sha=signature,images=len(names),vectors=len(jobs),blocks=stats,
        compute_s=sum(a['seconds'] for a in stats),max_allocated_MiB=max(a['max_allocated_MiB'] for a in stats)))
    put(d/'features.pt',dict(signature=signature,vectors=vecs))
    print('complete',name,len(vecs),flush=True)

def assemble(name):
    d=stage(name);root=folder(name);ids,q,_=files(name);ix={n:i for i,n in enumerate(ids)}
    jobs=read(d/'tasks.json');ext=load(d/'natural.pt');att=load(d/'features.pt')
    assert sha(d/'natural.pt')==jobs['natural_sha'] and ext['ids']==ids
    assert att['signature']==read(d/'attribute.json')['job_sha']
    h=torch.full((3,len(ids),2048),float('nan'))
    for (n,f),v in att['vectors'].items():h[f,ix[n]]=v
    # Skipped training queries never enter fitting. Preserve their original metadata and ranks.
    qa=[dict(r) for r in q]
    if not jobs['external']:
        yy=pos(ids,read(root/'labels.json'),ext['j'])
        for i,r in enumerate(qa):
            if yy[i]<0:r['guard']=None
    if scene(name):
        parts=[]
        for i in range(0,len(q),256):
            sl=slice(i,i+256)
            parts.append(build_x(ids,qa[sl],ext['lin'][sl],ext['mag'][sl],ext['raw'],ext['text'][sl],h))
        j=torch.cat([p[0] for p in parts]);s=torch.cat([p[1] for p in parts])
        x={k:torch.cat([p[2][k] for p in parts]) for k in parts[0][2]}
    else:j,s,x=build_x(ids,qa,ext['lin'],ext['mag'],ext['raw'],ext['text'],h)
    assert torch.equal(j,ext['j'])
    labels=read(root/'labels.json');assert [r['i'] for r in q]==[r['i'] for r in labels]
    for r,y in zip(q,labels):
        r.update(y,split='dev' if name=='cirrdev' else 'test' if name in ('skirts','shirt','cirrval','mitval','zapval','macir','whatsup') else 'train')
        assert r['a']!=r['target']
    attach(name,ids,q,j,s,x)
if __name__=='__main__':
    name=sys.argv[1]
    if '--assemble' in sys.argv:assemble(name)
    else:run(name,'--pilot' in sys.argv)
