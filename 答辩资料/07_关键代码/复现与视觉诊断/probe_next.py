from compare_trace import *
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
import time
O=ROOT/'results/属性干预与迁移_20261209'
O.mkdir(exist_ok=True)
class Engine:
    def __init__(self):
        p=ROOT/'weights/Qwen3-VL-2B-Instruct'
        self.proc=AutoProcessor.from_pretrained(p,local_files_only=True)
        self.proc.image_processor.size={'longest_edge':320*320,'shortest_edge':4096}
        self.proc.tokenizer.padding_side='left'
        m=Qwen3VLForConditionalGeneration.from_pretrained(p,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval()
        self.m=m.model;self.lm=self.m.language_model
        self.w=m.lm_head.weight.detach().float()
        self.m.visual.cuda();self.lm.norm.cuda();self.lm.rotary_emb.cuda()
        self.lm.embed_tokens.register_forward_pre_hook(lambda m,args:(args[0].cpu(),))
        self.lm.embed_tokens.register_forward_hook(lambda m,args,o:o.cuda())
        self.ids=self.proc.tokenizer.convert_tokens_to_ids(['Yes','No'])
        assert self.ids==[self.proc.tokenizer.encode(w,add_special_tokens=False)[0] for w in ['Yes','No']]
        self.yn=self.w[self.ids].cuda()
    def prepare(self,photos):
        self.bank={}
        for i in range(0,len(photos),8):
            ims=photos[i:i+8]
            v=self.proc.image_processor(images=ims,return_tensors='pt').to('cuda')
            grid=v.image_grid_thw
            vs,ds=self.m.get_image_features(v.pixel_values,grid)
            chunks=[torch.split(t,[len(h) for h in vs]) for t in ds]
            for j,img in enumerate(ims):self.bank[id(img)]=(vs[j].cpu(),[c[j].cpu() for c in chunks],grid[j].cpu())
        self.m.visual.cpu()
        torch.cuda.empty_cache()
        self.lm.layers.cuda()
        def cached(pixel_values,image_grid_thw):
            items=[self.bank[i] for i in pixel_values]
            assert torch.equal(torch.stack([v[2] for v in items]),image_grid_thw.cpu())
            return [v[0].cuda() for v in items],[torch.cat(parts).cuda() for parts in zip(*[v[1] for v in items])]
        self.m.get_image_features=cached
        print('cached',len(photos),torch.cuda.memory_allocated()/1e9,flush=True)
    def pack(self,jobs):
        texts=[];imgs=[]
        for ns,t in jobs:
            msg=[dict(role='user',content=[dict(type='image') for n in ns]+[dict(type='text',text=t)])]
            texts.append(self.proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True))
            imgs.extend(ns)
        x=self.proc(text=texts,images=imgs,padding=True,return_tensors='pt');x.pop('pixel_values');x=x.to('cuda');x['pixel_values']=[id(im) for im in imgs];return x
    def run(self,x):
        return self.m(**x,use_cache=False).last_hidden_state[:,-1].float()
    def logits(self,h):return h.cpu()@self.w.T

@torch.inference_mode()
def intervention():
    names,paths,sub=design()
    images={n:Image.open(path).convert('RGB') for n,path in zip(names,paths)}
    e=Engine();grey=Image.new('RGB',(1280,960),(128,128,128))
    e.prepare(list(images.values())+[grey])
    result=[];other=read(D/'manifest.json')['images']
    for i in range(0,len(sub),2):
        a,b,f,_,g=sub[i];c=sub[i+1][1]
        # same furniture as b and c, neither property equal to a or b
        u=next(n for n in names if other[n]['anchor']==other[b]['anchor'] and all(other[n][k] not in [other[a][k],other[b][k],other[c][k]] for k in ('subject','relation')))
        prompt='Look at the first photo. What is the '+F[f]+' in the first photo? Answer with only the specific value, in one word or a short phrase. No explanation.'
        s=e.logits(e.run(e.pack([([images[a]],prompt)])))[0]
        token=int(s.argmax())
        def score(x,layer=None):
            handle=None
            if layer:
                mask=x.input_ids[0]==e.m.config.image_token_id
                second=mask & (mask.cumsum(0)>mask.sum()//2)
                def edit(m,args,h):
                    z=h.clone()
                    z[2,second]=h[0,second]
                    z[3,-1]=h[0,-1]
                    z[4,mask&~second]=h[0,mask&~second]
                    z[5,second]=h[1,second]
                    z[6,-1]=h[1,-1]
                    return z
                handle=e.lm.layers[layer-1].register_forward_hook(edit)
            try:y=e.logits(e.run(x))
            finally:
                if handle:handle.remove()
            return dict(logprob=y.log_softmax(1)[:,token].tolist(),top=y.argmax(1).tolist())
        def pack(ns):return e.pack([([images[a],v],prompt) for v in ns])
        vals=score(pack([grey,images[a],images[b],images[c],images[u]]))
        x=pack([images[n] for n in [b,c,c,c,c,b,b]])
        assert (x.input_ids==x.input_ids[0]).all()
        patched={str(l):score(x,l) for l in (12,16,21,25)}
        result.append(dict(g=g,field=f,ids=[a,b,c,u],token=token,word=e.proc.tokenizer.decode([token]),single=float(s.log_softmax(0)[token]),base=vals,patch=patched))
        save(O/'intervene.json',result)
        if i%8==0:print(g,torch.cuda.max_memory_allocated()/1e9,flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    intervention()
