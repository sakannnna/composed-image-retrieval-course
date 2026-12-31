"""Small numerical check against historic Qwen vectors without using retrieval labels."""
from attributes import *
@torch.inference_mode()
def test():
    bank=load(ORIG/'features.pt')['vectors'];p=OLD/'data/fashion200k_pants/images'
    jobs=sorted(bank,key=lambda a:digest(['parity',a]))[:24]
    ns=sorted(set(n for n,f in jobs));paths={n:p/(n+'.jpg') for n in ns}
    f=FIELDS.copy();f[0]='leg length of the pants'
    t=time.perf_counter()
    r=Reader(f);emb=r.block(ns,paths,jobs)
    cos=[float(emb[k]@bank[k]) for k in jobs]
    data=dict(n=len(jobs),min_cos=min(cos),mean_cos=np.mean(cos),**metrics(t))
    print(data);assert min(cos)>.995
    put(OUT/'parity.json',data)
if __name__=='__main__':test()
