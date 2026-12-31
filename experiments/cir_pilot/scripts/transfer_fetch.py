from top20 import *
import requests,concurrent.futures as c
F=ROOT/'data/fashion200k_pants'
F.mkdir(exist_ok=True)
url='https://huggingface.co/datasets/Marqo/fashion200k/resolve/b9d0e6c9c14337620e442c93f40f7906942fe893/data/data-00004-of-00009.parquet'
size=265302392
def get(a):
    b=min(a+4194304,size)-1;p=F/f'{a}.chunk'
    if p.exists() and p.stat().st_size==b-a+1:return p
    for i in range(6):
        try:
            r=requests.get(url,headers={'Range':f'bytes={a}-{b}'},timeout=(15,60))
            assert r.status_code==206 and r.headers['Content-Range']==f'bytes {a}-{b}/{size}' and len(r.content)==b-a+1
            p.write_bytes(r.content);print(a,flush=True);return p
        except Exception as e:print(a,str(e)[:90],flush=True)
    raise IOError(a)
if __name__=='__main__':
    import pyarrow.parquet as pq
    p=F/'pants.parquet'
    if not p.exists():
        with c.ThreadPoolExecutor(10) as ex:files=list(ex.map(get,range(0,size,4194304)))
        tmp=p.with_suffix('.part')
        with tmp.open('wb') as out:
            for f in files:out.write(f.read_bytes())
        assert tmp.stat().st_size==size and pq.ParquetFile(tmp).metadata.num_rows>20000
        tmp.replace(p)
        for f in files:f.unlink()
    print(sha(p),pq.read_table(p,columns=['category1','category2','category3','text','item_ID']).slice(0,6).to_pylist())
