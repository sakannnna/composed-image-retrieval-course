"""Run one new English request on the full local toptee gallery. The query has no target."""
from top20 import *
import argparse,subprocess,gc
import torch,torch.nn.functional as F
from top20_rank import order
from train_lincir_adapter import Retriever
from train_candidate_ranker import encode_captions,make_features,load_tensor,Ranker
from train_paired_preservation import OUT as paired
def path(n):return str(DATA/'images'/(n+'.jpg'))
@torch.no_grad()
def search(ref,captions):
    t0=time.perf_counter()
    r=dict(a=ref,caps=captions,**parse(captions))
    g=load_tensor(PRE/'gallery.pt');ids=g['ids']
    if ref not in ids:raise ValueError('Reference must be a de-duplicated toptee gallery ID')
    a=ids.index(ref);raw=g['raw'];gallery=F.normalize(raw,dim=-1)
    text=' '.join(captions)
    lin=Retriever();q=lin.predict(*lin.prefix(raw[a:a+1],[text])).cpu()
    sim=(q@gallery.T)[0];sim[a]=-torch.inf
    ind=sim.argsort(descending=True,stable=True)[:20]
    r['ids']=[ids[j] for j in ind];r['lin']=sim[ind].tolist()
    del lin;gc.collect();torch.cuda.empty_cache()
    txt=encode_captions([text]+['a photo of '+s for s in r['edits']])
    model=Ranker('mlp');model.load_state_dict(load_tensor(paired/'paired_41.pt'));model.eval()
    r['paired']=model(make_features(dict(lincir=q,text_only=txt[:1]),raw[ind][None],raw[a:a+1])).flatten().tolist()
    r['goal']=[(gallery[ind]@e).tolist() for e in txt[1:]]
    g=r['guard'];ns=[ref,*r['ids']];s=None
    if g is not None:
        file=O/'features.pt'
        cache=torch.load(file,weights_only=True,map_location='cpu')['vectors'] if file.exists() else {}
        if all((n,g) in cache for n in ns):
            h=torch.stack([cache[n,g] for n in ns]);s=(h[1:]@h[0]).tolist();r['source']='cache'
        else:
            cmd=[str(ROOT/'.vlm-venv/Scripts/python.exe'),'-X','utf8',str(ROOT/'scripts/early_retriever.py'),'--cached','--field',FIELDS[g],'--reference',path(ref),'--candidates',*[path(n) for n in ns[1:]]]
            proc=subprocess.run(cmd,check=True,stdout=subprocess.PIPE,encoding='utf8')
            vals={Path(k).stem:v for k,v in json.loads(proc.stdout[proc.stdout.index('['):])}
            s=[vals[n] for n in ns[1:]];r['source']='live'
    r['order']=order(r,s,(gallery[ind]@gallery[a]).tolist());r['preserve']=s
    r['results']=[r['ids'][i] for i in r['order']['joint']]
    r['elapsed_s']=time.perf_counter()-t0
    assert len(set(r['results']))==20 and ref not in r['results']
    return r
if __name__=='__main__':
    torch.set_num_threads(4)
    p=argparse.ArgumentParser()
    p.add_argument('--ref',required=True)
    p.add_argument('--text',required=True,nargs='+')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    r=search(args.ref,args.text)
    if args.output:save(args.output,r)
    print(json.dumps({k:r.get(k) for k in ['a','caps','mode','guard','source','results','elapsed_s']},ensure_ascii=False,indent=2))
