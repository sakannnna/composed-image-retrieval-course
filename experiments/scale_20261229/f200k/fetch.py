"""Pinned public Marqo/Fashion200K shards. Resume by verified byte ranges."""
import concurrent.futures as futures
import hashlib, json, sys, time
from pathlib import Path
import requests

HERE = Path(__file__).resolve().parent
REV = 'b9d0e6c9c14337620e442c93f40f7906942fe893'
URL = 'https://huggingface.co/datasets/Marqo/fashion200k/resolve/' + REV + '/'
FILES = json.loads((HERE/'hf.json').read_bytes())
BLOCK = 4194304

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''): h.update(block)
    return h.hexdigest()

def path(i):
    if i==4: return HERE.parents[1]/'cir_pilot/data/fashion200k_pants/pants.parquet'
    return HERE/'shards'/f'{i}.parquet'

def verify(i):
    p=path(i)
    assert p.stat().st_size==FILES[i]['size'] and digest(p)==FILES[i]['lfs']['oid'],p
    return p

def fetch(i):
    p=path(i)
    if p.exists(): return verify(i)
    if i==4: raise FileNotFoundError(p)
    size=FILES[i]['size']
    tmpdir=p.with_suffix('.chunks')
    tmpdir.mkdir(parents=True,exist_ok=True)
    def chunk(a):
        b=min(size,a+BLOCK)-1
        out=tmpdir/str(a)
        if out.exists() and out.stat().st_size==b-a+1:return out
        for attempt in range(7):
            try:
                url=URL+FILES[i]['path']
                r=requests.get(url,headers={'Range':f'bytes={a}-{b}'},timeout=(15,60))
                assert r.status_code==206 and r.headers['Content-Range']==f'bytes {a}-{b}/{size}' and len(r.content)==b-a+1,r.status_code
                t=out.with_suffix('.tmp')
                t.write_bytes(r.content)
                t.replace(out)
                return out
            except (requests.RequestException,AssertionError,OSError) as exc:
                print('retry',i,a,type(exc).__name__,flush=True)
                time.sleep(min(15,1.75**attempt))
        raise IOError((i,a))
    with futures.ThreadPoolExecutor(7) as ex:
        files=[]
        for f in ex.map(chunk,range(0,size,BLOCK)):
            files.append(f)
            if len(files)%10==0:print(i,len(files)*BLOCK,'/',size,flush=True)
    t=p.with_suffix('.tmp')
    with t.open('wb') as f:
        for part in files:f.write(part.read_bytes())
    assert t.stat().st_size==size and digest(t)==FILES[i]['lfs']['oid'],t
    t.replace(p)
    for part in files:part.unlink()
    tmpdir.rmdir()
    print('verified',p,flush=True)
    return p

if __name__=='__main__':
    for arg in sys.argv[1:]:fetch(int(arg))
