"""New-category inference. Inputs deliberately contain no target ID or target caption."""
from top20 import *
import torch
OUT=ROOT/'results/双路学习重排_20261209'
EXT=ROOT/'data/fashion200k_pants'
def inputs():
    q=read(EXT/'queries.json');ids=read(EXT/'ids.json')
    assert all(set(r)=={'i','a','text','guard'} for r in q)
    return ids,q
@torch.no_grad()
def encode():
    from train_synthetic_transfer import encode_photos
    from train_candidate_ranker import encode_captions
    from train_lincir_adapter import Retriever
    from recall_run import rank,z
    import os,gc
    os.environ['USE_FLAX']='0'
    from magiclens_fashion_run import load_model,gallery_features,query_features
    ids,rs=inputs();idx={n:i for i,n in enumerate(ids)};paths=[EXT/'images'/(n+'.jpg') for n in ids]
    refs=torch.tensor([idx[r['a']] for r in rs]);txt=[r['text'] for r in rs]
    raw=encode_photos(paths);text=encode_captions(txt);lin=Retriever()
    q=torch.cat([lin.predict(*lin.prefix(raw[refs[i:i+24]],txt[i:i+24])).cpu() for i in range(0,len(rs),24)])
    l=q@torch.nn.functional.normalize(raw,dim=-1).T
    print('lin done',l.shape,flush=True)
    del lin;gc.collect();torch.cuda.empty_cache()
    model=load_model('cuda')
    mraw,bank=gallery_features(model,paths,12)
    mq,_=query_features(model,mraw,refs.tolist(),txt)
    m=mq@bank.T
    j=rank((z(l,refs)+z(m,refs))/2,refs)[0][:,:20].clone()
    torch.save(dict(ids=ids,lin=l,mag=m,raw=raw,text=text,j=j,qs=sha(EXT/'queries.json')),OUT/'external.pt')
    jobs=sorted({(n,r['guard']) for r,row in zip(rs,j.tolist()) for n in [r['a']]+[ids[k] for k in row]})
    save(OUT/'tasks.json',jobs);save(OUT/'initial.json',dict(tasks=sha(OUT/'tasks.json')))
    print('tasks',len(jobs),flush=True)
def qwen():
    import top20_qwen as w
    w.O=OUT;w.DATA=EXT
    w.FIELDS=['leg length of the pants','main color of the garment','presence of a large printed pattern on the pants']
    w.main()
@torch.no_grad()
def predict_external():
    from transfer_rank import build_x,predict,load_tensor
    ids,rs=inputs();ext=load_tensor(OUT/'external.pt')
    assert ext['ids']==ids and ext['qs']==sha(EXT/'queries.json')
    bank=load_tensor(OUT/'features.pt')
    assert bank['signature']==sha(OUT/'tasks.json')
    h=torch.full((3,len(ids),2048),float('nan'));ix={n:i for i,n in enumerate(ids)}
    for (n,f),v in bank['vectors'].items():h[f,ix[n]]=v
    j,s,x=build_x(ids,rs,ext['lin'],ext['mag'],ext['raw'],ext['text'],h)
    assert torch.equal(j,ext['j'])
    orders=predict(s,x)
    rows=[]
    for i,(r,row) in enumerate(zip(rs,j.tolist())):
        assert len(set(row))==20 and ix[r['a']] not in row
        rows.append(dict(**r,top={k:[ids[row[a]] for a in o[i].tolist()] for k,o in orders.items()}))
    save(OUT/'predictions.json',rows)
    print('predicted',len(rows))
if __name__=='__main__':
    torch.set_num_threads(4)
    {'encode':encode,'qwen':qwen,'predict':predict_external}[sys.argv[1]]()
