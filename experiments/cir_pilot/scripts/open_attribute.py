"""Open-valued attribute comparison. Offline Qwen3-VL, no attribute value list."""
import hashlib, itertools, re, sys, time
from pathlib import Path
from crossed_retrieval import ROOT, DATA, read, save

TEST=ROOT/'data/paired_edits_fresh_20261126'
REAL=ROOT/'data/whatsup_paired_transfer_20261126'
OUT=ROOT/'results/开放属性检索_20261209'
OUT.mkdir(parents=True,exist_ok=True)
# Translations of the two query fields, never their possible values.
FIELDS="""upper color|shoelace color
type of berry|presence of butter
mailbox door state|position of the mailbox flag
lighthouse stripe color|weather
number of sushi pieces|plate color
type of vessel|side of the lemon relative to the vessel
washing machine door state|towel color
shape of the figure|color of the figure
type of white chess piece|presence of a black pawn
tent entrance state|time of day
direction the train faces|bridge material
shape of the soap|form of the towel""".splitlines()
ASK="Look at this photo. What is the {}? Answer with only the specific value, in one word or a short phrase. No explanation."
SAME="Compare the two photos. Is the {} the same in both photos? Ignore other differences. Answer Yes or No only."
DIRECT="Image 1 is the reference. Image 2 is a candidate. User request: {} Does image 2 satisfy the request relative to image 1? Answer Yes or No only."

def scenes(split):
    if split=='real':
        for key,s in read(REAL/'manifest.json')['scenes'].items():
            direction='horizontal' if key.endswith('horizontal') else 'vertical'
            axes=['identity of the small object',f"{direction} position of the small object relative to the {s['anchor']}"]
            texts=[f'Keep the {axes[k]} the same and change the {axes[1-k]}.' for k in (0,1)]
            yield key,[key,'物体种类','左右位置' if direction=='horizontal' else '上下位置'],[REAL/'images'/n for n in s['state_files']],texts
    elif split=='dev':
        from crossed_retrieval import design
        for g in design()[::2]:
            yield g['scene'],g['zh'],[DATA/'images'/n for n in g['refs']+g['opts']],g['texts']
    elif split=='test':
        m=read(TEST/'manifest.json')['scenes']
        assert list(m)== 'sneaker pancake mailbox lighthouse sushi pitcher washer easel chess tent train soap'.split()
        for (key,s),line in zip(m.items(),FIELDS,strict=True):
            axes=line.split('|')
            texts=[f'Keep the {axes[k]} the same and change the {axes[1-k]}.' for k in (0,1)]
            yield key,[s['name'],*s['axes']],[TEST/'images'/n for n in s['state_files']],texts

def roles(text):
    m=re.fullmatch(r'Keep the (.+?) the same and change the (.+?)\.',text)
    if not m: raise ValueError(text)
    return m.groups()

class Probe:
    def __init__(self):
        import torch
        from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
        self.t=torch
        p=ROOT/'weights/Qwen3-VL-2B-Instruct'
        self.proc=AutoProcessor.from_pretrained(p,local_files_only=True)
        self.proc.image_processor.size={'longest_edge': 320*320,'shortest_edge':4096}
        self.model=Qwen3VLForConditionalGeneration.from_pretrained(p,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval().cuda()
        self.ids=[self.proc.tokenizer.encode(w,add_special_tokens=False) for w in ['Yes','No']]
        assert all(len(x)==1 for x in self.ids)
        self.ids=[x[0] for x in self.ids]
    def run(self,images,prompt):
        msg=[dict(role='user',content=[dict(type='image') for _ in images]+[dict(type='text',text=prompt)])]
        rendered=self.proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
        x=self.proc(text=[rendered],images=images,return_tensors='pt').to('cuda')
        with self.t.inference_mode():
            y=self.model(**x,logits_to_keep=1,use_cache=False).logits[0,-1].float()
            if len(images)==1:
                return y.softmax(0).sqrt(),self.proc.tokenizer.decode([int(y.argmax())])
            return float(y[self.ids[0]]-y[self.ids[1]])

    def batch(self,jobs):
        self.proc.tokenizer.padding_side='left'
        for i in range(0,len(jobs),8):
            batch=jobs[i:i+8]
            prompts=[]; images=[]
            for _,imgs,prompt in batch:
                msg=[dict(role='user',content=[dict(type='image') for _ in imgs]+[dict(type='text',text=prompt)])]
                prompts.append(self.proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True))
                images.extend(imgs)
            x=self.proc(text=prompts,images=images,return_tensors='pt',padding=True).to('cuda')
            with self.t.inference_mode():
                y=self.model(**x,logits_to_keep=1,use_cache=False).logits[:,-1].float()
                out=(y[:,self.ids[0]]-y[:,self.ids[1]]).tolist()
            for (key,_,_),score in zip(batch,out,strict=True):
                yield key,score

def extract(model,paths,texts,batched=True):
    from PIL import Image
    # Image paths are sorted by their content-based names before inference.
    photos={p.name:Image.open(p).convert('RGB') for p in sorted(paths)}
    dist={}; same={}; direct={}; words={}; jobs=[]
    for field in sorted(set(f for t in texts for f in roles(t))):
        vec={}; words[field]={}
        for n,x in photos.items():
            vec[n],words[field][n]=model.run([x],ASK.format(field))
        for a,b in itertools.combinations(photos,2):
            key='|'.join([a,b,field])
            dist[key]=float(1-vec[a]@vec[b])
            for u,v in ((a,b),(b,a)):
                jobs.append((('same',key),[photos[u],photos[v]],SAME.format(field)))
    for a,b in itertools.permutations(photos,2):
        for t in texts:
            jobs.append((('direct','|'.join([a,b,t])),[photos[a],photos[b]],DIRECT.format(t)))
    answers=model.batch(jobs) if batched else ((key,model.run(imgs,prompt)) for key,imgs,prompt in jobs)
    for (kind,key),s in answers:
        if kind=='same':same[key]=same.get(key,0)+s/2
        else:direct[key]=s
    return dict(dist=dist,same=same,direct=direct,words=words)

def cache(split,scene):
    return OUT/'features'/f'{split}_{scene}.json'

def infer(splits):
    assert set(splits)<=set(['real','test','dev']) and splits
    (OUT/'features').mkdir(exist_ok=True)
    model=Probe()
    for split in splits:
        for scene,_,paths,texts in scenes(split):
            path=cache(split,scene)
            sig=hashlib.sha256(str([ASK,SAME,DIRECT,texts,sorted(hashlib.sha256(p.read_bytes()).hexdigest() for p in paths)]).encode()).hexdigest()
            if path.exists() and read(path)['signature']==sig:continue
            start=time.perf_counter()
            features=extract(model,paths,texts,batched=split=='real')
            save(path,dict(signature=sig,**features))
            print(split,scene,round(time.perf_counter()-start,2),features['words'].keys(),flush=True)
    print('Peak MB',model.t.cuda.max_memory_allocated()/2**20)

if __name__=='__main__':
    infer(sys.argv[1:])

