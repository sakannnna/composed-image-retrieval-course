from top20 import *
from probe_next import Engine,ASK
from PIL import Image
import torch
@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    jobs=read(O/'tasks.json');assert sha(O/'tasks.json')==read(O/'initial.json')['tasks']
    names=sorted(set(j[0] for j in jobs));folder=O/'vision_cache';folder.mkdir(exist_ok=True)
    blocks=[names[i:i+200] for i in range(0,len(names),200)]
    t=time.perf_counter()
    e=Engine()
    print('loaded',len(names),len(jobs),flush=True)
    def update(obj,path):
        tmp=path.with_suffix('.part');torch.save(obj,tmp);tmp.replace(path)
    for j,names in enumerate(blocks):
        path=folder/f'v{j}.pt'
        if path.exists():continue
        start=time.perf_counter();bank={}
        for i in range(0,len(names),12):
            ns=names[i:i+12];imgs=[]
            for n in ns:
                with Image.open(DATA/'images'/(n+'.jpg')) as im:imgs.append(im.convert('RGB'))
            v=e.proc.image_processor(images=imgs,return_tensors='pt').to('cuda');g=v.image_grid_thw
            a,b=e.m.get_image_features(v.pixel_values,g);bs=[torch.split(z,[len(h) for h in a]) for z in b]
            for k,n in enumerate(ns):
                bank[n]=(a[k].cpu(),[c[k].cpu() for c in bs],g[k].cpu())
        update((bank,time.perf_counter()-start),path)
        print('vision',j,round(time.perf_counter()-t),flush=True)
    del e.m.visual
    e.lm.layers=e.lm.layers[:21];e.lm.layers.cuda()
    torch.cuda.empty_cache()
    result={}
    def cached(pixel_values,image_grid_thw):
        items=[bank[n] for n in pixel_values]
        return [v[0].cuda() for v in items],[torch.cat(z).cuda() for z in zip(*[v[1] for v in items])]
    e.m.get_image_features=cached
    def record(m,args,h):result['feat']=torch.nn.functional.normalize(h[:,-1].float(),dim=-1).cpu()
    e.lm.layers[-1].register_forward_hook(record)
    templates=[]
    for field in FIELDS:
        msg=[dict(role='user',content=[dict(type='image'),dict(type='text',text=ASK.format(field))])]
        templates.append(e.proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True))
    token=e.proc.image_token;assert all(x.count(token)==1 for x in templates)
    for j,ns in enumerate(blocks):
        path=folder/f'h{j}.pt'
        if path.exists():continue
        start=time.perf_counter();bank,vt=torch.load(folder/f'v{j}.pt',weights_only=True,map_location='cpu')
        assert sorted(bank)==ns
        todo=sorted([(n,f) for n,f in jobs if n in bank],key=lambda r:(r[1],len(bank[r[0]][0])))
        saved={}
        for i in range(0,len(todo),10):
            batch=todo[i:i+10]
            tx=[templates[f].replace(token,token*len(bank[n][0])) for n,f in batch]
            x=e.proc.tokenizer(tx,padding=True,return_tensors='pt').to('cuda')
            x['image_grid_thw']=torch.stack([bank[n][2] for n,f in batch]).cuda()
            x['pixel_values']=[n for n,f in batch]
            assert (x.input_ids==e.m.config.image_token_id).sum().item()==sum(len(bank[n][0]) for n,f in batch)
            e.run(x)
            saved.update(zip(batch,result['feat']))
        update((saved,vt,time.perf_counter()-start),path)
        print('language',j,len(saved),round(time.perf_counter()-t),flush=True)
    out={};vis=lang=0
    for j in range(len(blocks)):
        z,a,b=torch.load(folder/f'h{j}.pt',weights_only=True,map_location='cpu')
        out.update(z);vis+=a;lang+=b
    assert sorted(out)==list(map(tuple,jobs))
    update(dict(vectors=out,vision=vis,language=lang,signature=sha(O/'tasks.json')),O/'features.pt')
    print('done',vis,lang,flush=True)
if __name__=='__main__':main()
