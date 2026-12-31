from recall_index import *
from train_lincir_adapter import Retriever
from train_candidate_ranker import encode_captions,load_tensor
@torch.no_grad()
def main():
    torch.set_num_threads(4)
    ids,rs=inputs();ix={n:i for i,n in enumerate(ids)}
    g=load_tensor(PRE/'gallery.pt');assert g['ids']==ids and sha(PRE/'gallery.pt')==read(O/'initial.json')['gallery']
    refs=torch.tensor([ix[r['a']] for r in rs]);txt=[' '.join(r['caps']) for r in rs]
    raw=g['raw']
    lin=Retriever()
    q=torch.cat([lin.predict(*lin.prefix(raw[refs[i:i+24]],txt[i:i+24])).cpu() for i in range(0,len(rs),24)])
    del lin;torch.cuda.empty_cache()
    sentences=sorted(set(txt)|{'a photo of '+s for r in rs for s in r['edits']})
    emb=dict(zip(sentences,encode_captions(sentences)))
    sim=q@torch.nn.functional.normalize(raw,dim=-1).T
    sim[torch.arange(len(rs)),refs]=-torch.inf
    short=sim.argsort(dim=1,descending=True,stable=True)[:,:20]
    diff=sum([ids[k] for k in row]!=r['ids'] for row,r in zip(short.tolist(),rs))
    print('Lin top20 lists differing',diff)
    assert diff==0
    torch.save(dict(ids=ids,q=q,emb=emb,sim=sim),D/'queries.pt')
if __name__=='__main__':main()
