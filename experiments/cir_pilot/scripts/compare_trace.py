"""Frozen Qwen3-VL 2B, single-image layers and paired diagnostic interventions."""
from anti_set import *
from open_attribute import Probe,ASK,SAME
from PIL import Image
import torch,numpy as np
DEST=ROOT/'results/单双图机制诊断_20261209'
DEST.mkdir(exist_ok=True)
F=['type of the small object','position of the small object relative to the furniture']
def design():
    rows,names,paths=inputs()
    keys=read(BENCH/'answers.json')
    sub=[]
    for r in sorted(rows,key=lambda x:keys[x['qid']]['group']):
        k=keys[r['qid']]
        if k['refbit'] or k['editbit'] or k['order']:continue
        for role in ['correct','extra']:
            sub.append([r['reference'],r['candidates'][k['errors'].index(role)],int(k['kind']=='replace'),role,k['group']])
    assert len(sub)==96
    return names,paths,sub

@torch.inference_mode()
def main():
    names,paths,sub=design()
    save(DEST/'protocol.json',dict(query=sha(BENCH/'queries.json'),fields=F,sub=sub,depth=28,steps=8,model='Qwen3-VL-2B-Instruct',split='even group pairs of furniture indexes 0,2,4 calibration; 1,3,5 check',selection='max calibration within-query pairwise accuracy; earliest tie'))
    m=Probe();p=m.proc;model=m.model;lm=model.model.language_model
    p.tokenizer.padding_side='left'
    images={n:Image.open(path).convert('RGB') for n,path in zip(names,paths)}
    def pack(jobs):
        texts=[];imgs=[]
        for ns,t in jobs:
            msg=[dict(role='user',content=[dict(type='image') for n in ns]+[dict(type='text',text=t)])]
            texts.append(p.apply_chat_template(msg,tokenize=False,add_generation_prompt=True))
            imgs.extend(images[n] for n in ns)
        return p(text=texts,images=imgs,padding=True,return_tensors='pt').to('cuda')
    def decode(x):
        ids=model.generate(**x,max_new_tokens=8,do_sample=False,use_cache=True)
        return p.batch_decode(ids[:,x.input_ids.shape[1]:],skip_special_tokens=True)
    for f in range(2):
        file=DEST/f'single{f}.npz'
        if file.exists():continue
        texts=[];vec=[];h=[]
        for j in range(0,len(names),6):
            x=pack([([n],ASK.format(F[f])) for n in names[j:j+6]])
            o=model(**x,output_hidden_states=True,logits_to_keep=1,use_cache=False)
            vec.append(o.logits[:,-1].float().softmax(-1).sqrt().cpu())
            z=torch.stack([v[:,-1] for v in o.hidden_states[1:]],1)
            assert z.shape[1]==28
            h.append(torch.nn.functional.normalize(z.float(),dim=-1).cpu())
            del o
            texts.extend(decode(x))
            if j%60==0:print('single',f,j,texts[-2:],flush=True)
        np.savez(file,h=torch.cat(h).numpy(),v=torch.cat(vec).numpy(),texts=texts,names=names)
    jobs={}
    for a,b,f,role,g in sub:
        for u,v in [(a,b),(b,a)]:
            for ns in [(u,),(u,v)]:
                jobs[(*ns,f)]=(ns,'Look at the first photo. What is the '+F[f]+' in the first photo? Answer with only the specific value, in one word or a short phrase. No explanation.')
    answers=[]
    if (DEST/'context.json').exists():answers=read(DEST/'context.json')
    for j in range(len(answers),len(jobs),6):
        ks=list(jobs)[j:j+6]
        ans=decode(pack([jobs[k] for k in ks]))
        answers.extend([[list(k),t] for k,t in zip(ks,ans)])
        if j%60==0:print('context',j,len(jobs),flush=True)
    save(DEST/'context.json',answers)
    lm.config._attn_implementation='eager'
    out=[]
    jobs=[([u,v],SAME.format(F[f])) for a,b,f,_,_ in sub for u,v in [(a,b),(b,a)]]
    for j in range(0,len(jobs),4):
        x=pack(jobs[j:j+4]); o=model(**x,output_attentions=True,output_hidden_states=True,use_cache=False,logits_to_keep=1)
        st=torch.stack([z[:,-1,:] for z in o.hidden_states[1:]],1)
        st=lm.norm(st)
        w=model.lm_head.weight[m.ids]
        ys=(st@w.T).float()
        masks=x.input_ids==model.config.image_token_id
        first=masks & (masks.cumsum(1)<=masks.sum(1,keepdim=True)//2)
        at=torch.stack([a[:,:,-1,:].float().mean(1) for a in o.attentions],1)
        mass=torch.stack([(at*mask[:,None,:]).sum(-1) for mask in (first,masks&~first)],-1)
        for k in range(len(st)):
            out.append(dict(ids=jobs[j+k][0],logit=(ys[k,:,0]-ys[k,:,1]).tolist(),mass=mass[k].tolist(),final=float(o.logits[k,-1,m.ids[0]]-o.logits[k,-1,m.ids[1]])))
        del o
        if j%48==0:print('joint',j,flush=True)
    print('max readout error',max(abs(r['final']-r['logit'][-1]) for r in out))
    assert max(abs(r['final']-r['logit'][-1]) for r in out)<0.51
    save(DEST/'joint.json',out)
if __name__=='__main__':main()

