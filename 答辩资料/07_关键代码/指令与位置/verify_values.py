"""Frozen single-image VQA on unique (candidate, parsed requirement). No answer inputs."""
from base import *
import time
from language import parse
from PIL import Image
sys.path.insert(0,str(S))
from attributes import Reader
from encode import files
PROMPT='Does this photo show {}? Answer Yes or No only.'
def goals(p):
    if p['mode']=='scene':
        loc={'left_of':'to the left of','right_of':'to the right of','on':'on','under':'under'}
        return [('a '+p['subject']) if p['subject'] else '',
            'a small object '+loc[p['relation']]+' the furniture' if p['relation'] else '']
    return [p['positive']]
class Judge(Reader):
    def __init__(self,values):
        from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
        path=P/'weights/Qwen3-VL-2B-Instruct'
        proc=self.proc=AutoProcessor.from_pretrained(path,local_files_only=True)
        proc.image_processor.size={'longest_edge':320*320,'shortest_edge':4096}
        proc.tokenizer.padding_side='left'
        model=Qwen3VLForConditionalGeneration.from_pretrained(path,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval()
        y,n=[proc.tokenizer.encode(s,add_special_tokens=False) for s in ('Yes','No')]
        assert len(y)==len(n)==1
        self.proj=model.lm_head.weight[y+n].clone().float().cuda()
        m=self.m=model.model.cuda()
        self.original=m.get_image_features;m.get_image_features=self.cached
        self.templates=[]
        for field in values:
            msg=[dict(role='user',content=[dict(type='image'),dict(type='text',text=PROMPT.format(field))])]
            self.templates.append(proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True))
    def chunk(self,ns,paths,tasks,bs):
        self.bank={}
        for i in range(0,len(ns),12):
            batch=ns[i:i+12];imgs=[]
            for n in batch:
                with Image.open(paths[n]) as im:imgs.append(im.convert('RGB'))
            v=self.proc.image_processor(images=imgs,return_tensors='pt').to('cuda')
            g=v.image_grid_thw
            a,b=self.original(v.pixel_values,g)
            blocks=[torch.split(z,[len(h) for h in a]) for z in b]
            for k,n in enumerate(batch):self.bank[n]=(a[k],[c[k] for c in blocks],g[k])
        todo=sorted([(n,f) for n,f in tasks if n in self.bank],key=lambda r:(len(self.bank[r[0]][0]),r[1],r[0]))
        token=self.proc.image_token;out={}
        for i in range(0,len(todo),bs):
            batch=todo[i:i+bs]
            tx=[self.templates[f].replace(token,token*len(self.bank[n][0])) for n,f in batch]
            x=self.proc.tokenizer(tx,padding=True,return_tensors='pt').to('cuda')
            x['image_grid_thw']=torch.stack([self.bank[n][2] for n,f in batch])
            x['pixel_values']=[n for n,f in batch]
            assert (x.input_ids==self.m.config.image_token_id).sum().item()==sum(len(self.bank[n][0]) for n,f in batch)
            y=self.m(**x,use_cache=False).last_hidden_state[:,-1].float()@self.proj.T
            assert torch.isfinite(y).all()
            out.update(zip(batch,(y[:,0]-y[:,1]).cpu().tolist()))
        self.bank={}
        return out
@torch.inference_mode()
def main(names):
    configs={};allvalues=set()
    for name in names:
        ids,q,paths=files(name);inp=read(S/f'cache/{name}/input.json')
        assert ids==inp['ids'] and q==inp['queries']
        assert [sha(p) for p in paths]==inp['sha256']
        j=load(S/f'cache/{name}/natural.pt')['j']
        values=[goals(parse(r['text'])) for r in q]
        tasks=sorted({(ids[n],f) for js,fs in zip(j.tolist(),values) for n in js for f in fs if f})
        configs[name]=(dict(zip(ids,paths)),tasks);allvalues.update(f for n,f in tasks)
        print(name,len(tasks),flush=True)
    lex=sorted(allvalues);index={s:i for i,s in enumerate(lex)}
    reader=None
    for name,(paths,tasks) in configs.items():
        names=sorted(set(n for n,f in tasks));out={};stats=[]
        jobs=[(n,index[f]) for n,f in tasks]
        signature=hashlib.sha256(json.dumps([tasks,PROMPT,sha(Path(__file__)),sha(S/'attributes.py')]).encode()).hexdigest()
        size=96 if len(names)<700 else 192
        for i in range(0,len(names),size):
            ns=names[i:i+size];p=C/f'{name}_qa_{i}.pt'
            if not p.exists():
                if reader is None:reader=Judge(lex)
                t=time.monotonic()
                tmp=reader.chunk(ns,paths,jobs,12)
                save(p,dict(signature=signature,scores={(n,lex[f]):v for (n,f),v in tmp.items()},seconds=time.monotonic()-t))
            a=load(p);assert a['signature']==signature
            out.update(a['scores']);stats.append([i,len(a['scores']),a['seconds']])
            print(name,stats[-1],flush=True)
        assert set(out)==set(tasks)
        save(C/f'{name}_qa.pt',out)
        save(O/f'{name}_qa.json',dict(prompt=PROMPT,signature=signature,blocks=stats))
if __name__=='__main__':main(sys.argv[1:] or ['whatsup','zapval'])
