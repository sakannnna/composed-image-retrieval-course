"""Frozen attribute retriever: use --reference FILE --field TEXT --candidates FILE ..."""
from probe_next import *
import argparse,statistics
class Early:
    def __init__(self,pics=None):
        self.cached=None
        if pics is not None:
            p=Engine()
            p.prepare(pics)
            self.cached=p
            self.net=p.m
        else:
            p=Probe()
            self.net=p.model.model
        self.proc=p.proc
        self.proc.tokenizer.padding_side='left'
        self.lm=self.net.language_model
        self.full=self.lm.layers
        self.early=self.full[:21]
        self.feature=None
        self.depth(21)
    def depth(self,n):
        assert n in (21,28)
        self.lm.layers=self.early if n==21 else self.full
    def pack(self,images,field):
        if self.cached:return self.cached.pack([([im],ASK.format(field)) for im in images])
        msg=[dict(role='user',content=[dict(type='image'),dict(type='text',text=ASK.format(field))])]
        t=self.proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
        return self.proc(text=[t]*len(images),images=images,padding=True,return_tensors='pt').to('cuda')
    def encode(self,x):
        # Raw residuals, before final RMSNorm. No token generation or vocabulary head.
        def collect(m,args,h):self.feature=h[:,-1].float()
        hook=self.lm.layers[-1].register_forward_hook(collect)
        try:self.net(**x,use_cache=False)
        finally:hook.remove()
        return torch.nn.functional.normalize(self.feature,dim=-1)
    def search(self,images,field):
        vec=torch.cat([self.encode(self.pack(images[i:i+4],field)) for i in range(0,len(images),4)])
        return (vec[1:]@vec[0]).tolist()

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--reference');parser.add_argument('--candidates',nargs='+');parser.add_argument('--field')
    parser.add_argument('--bench',action='store_true')
    parser.add_argument('--cached',action='store_true')
    args=parser.parse_args()
    if not args.bench and not all([args.reference,args.candidates,args.field]):parser.error('Provide --bench or all three retrieval arguments')
    if not args.bench:
        e=None
        imgs=[Image.open(v).convert('RGB') for v in [args.reference,*args.candidates]]
        e=Early(imgs if args.cached else None)
        print(json.dumps(sorted(zip(args.candidates,e.search(imgs,args.field)),key=lambda z:-z[1]),ensure_ascii=False,indent=2))
        return
    from transfer_next import dataset
    pics,qs=dataset()
    staged=args.cached or torch.cuda.mem_get_info()[0]<5500000000
    e=Early(list(pics.values())[:16] if staged else None)
    print('staged',staged,flush=True)
    def batch(r):return [pics[n] for n in [r['a'],*r['bs']]]
    r=qs[0];x=e.pack(batch(r),r['f'])
    feats=[];calls=[]
    def count(m,a,v):calls.append(1)
    def grab(m,a,v):feats.append(torch.nn.functional.normalize(v[:,-1].float(),dim=-1))
    c=e.full[21].register_forward_hook(count)
    h=e.full[20].register_forward_hook(grab)
    e.depth(28);e.encode(x);assert len(calls)==1
    e.depth(21);cut=e.encode(x);assert len(calls)==1
    h.remove();c.remove()
    err=float((feats[0]-cut).abs().max())
    assert err<1e-5,err
    times={}
    for size in [1,4]:
        x=e.pack(batch(r)[:size],r['f'])
        d={21:[],28:[]}
        for i in range(26):
            for n in ([21,28] if i%2==0 else [28,21]):
                e.depth(n)
                torch.cuda.synchronize();start=time.perf_counter()
                e.encode(x)
                torch.cuda.synchronize()
                if i>=4:d[n].append(1000*(time.perf_counter()-start))
        times[size]=d
        print(size,{k:statistics.median(v) for k,v in d.items()},flush=True)
    e.depth(21)
    actual=[]
    for r in qs:
        if r['domain']!='new':continue
        actual.append(dict(**r,scores=e.search(batch(r),r['f'])))
    save(O/'benchmark.json',dict(staged=staged,gpu=torch.cuda.get_device_name(),ms=times,max_error=err,block22_calls=calls,new=actual))
if __name__=='__main__':main()


