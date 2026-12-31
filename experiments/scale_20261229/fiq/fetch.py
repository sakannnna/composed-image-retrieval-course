"""Fetch public FashionIQ Toptee train images and metadata into this experimental directory."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse, hashlib, io, json, threading, time
from pathlib import Path
from urllib.parse import urlsplit
from PIL import Image
import requests

HERE=Path(__file__).resolve().parent
IMG=HERE/'images'
OFFICIAL='https://raw.githubusercontent.com/XiaoxiaoGuo/fashion-iq/master/'
META={
'cap.toptee.train.json':(OFFICIAL+'captions/cap.toptee.train.json','6daa171a9e744823087780a3b69b8b697bd05526adb6dd55a38ee6c4904ab348'),
'split.toptee.train.json':(OFFICIAL+'image_splits/split.toptee.train.json','aa9b3a55332340f21360fb6a3fe174badd27ce389fe7d78d890bf2b9032ffe05'),
'asin2url.toptee.txt':('https://raw.githubusercontent.com/hongwang600/fashion-iq-metadata/master/image_url/asin2url.toptee.txt','c41e0652cbdf59fa8a7d2068e7ec01795a97aee1bf98b7d5a20be6c775e27f65')}
local=threading.local()
sha=lambda b:hashlib.sha256(b).hexdigest()
def atomic(p,b):
    t=p.with_suffix(p.suffix+'.part')
    t.write_bytes(b)
    t.replace(p)

def metadata():
    for key,(url,h) in META.items():
        p=HERE/key
        if not p.exists():
            r=requests.get(url,timeout=(10,50))
            r.raise_for_status()
            assert sha(r.content)==h,key
            atomic(p,r.content)
        assert sha(p.read_bytes())==h,key

def verify(b):
    with Image.open(io.BytesIO(b)) as im:
        im.load()
        if im.format not in ['JPEG','PNG','WEBP'] or min(im.size)<40:
            raise ValueError('unexpected image format/size')
        return {'sha256':sha(b),'size':list(im.size),'bytes':len(b)}

def download(n,url,known):
    p=IMG/(n+'.jpg')
    if p.exists():
        try:
            info=verify(p.read_bytes())
            if known and info['sha256']!=known['sha256']:
                raise RuntimeError('source changed '+n)
            return known if known else dict(info,source='resumed')
        except (OSError,ValueError):
            pass
    if not hasattr(local,'client'):
        local.client=requests.Session()
        local.next=0
    errors=[]
    for host in ('m.media-amazon.com','images-na.ssl-images-amazon.com','ecx.images-amazon.com'):
        link='https://'+host+urlsplit(url).path
        try:
            time.sleep(max(0,local.next-time.monotonic()))
            local.next=time.monotonic()+.5
            r=local.client.get(link,timeout=(6,15))
            if r.status_code==429:
                time.sleep(20)
            r.raise_for_status()
            info=verify(r.content)
            if known and info['sha256']!=known['sha256']:
                raise RuntimeError('source changed '+n)
            atomic(p,r.content)
            return dict(info,source=host)
        except (OSError,ValueError,requests.RequestException) as exc:
            errors.append(str(exc)[:180])
    return {'error':errors}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',default=12,type=int)
    parser.add_argument('--retry-missing',action='store_true',help='Retry known failed IDs before freezing a run.')
    args=parser.parse_args()
    metadata()
    IMG.mkdir(exist_ok=True)
    ids=json.loads((HERE/'split.toptee.train.json').read_bytes())
    urls=dict(line.split()[:2] for line in (HERE/'asin2url.toptee.txt').read_text().splitlines() if line.strip())
    assert len(ids)==len(set(ids))==16121 and set(ids)<=urls.keys()
    ledger=HERE/'download.json'
    prev=json.loads(ledger.read_bytes())['photos'] if ledger.exists() else {}
    result={}
    t=time.perf_counter()
    with ThreadPoolExecutor(args.workers) as pool:
        queued={}
        for n in ids:
            old=prev.get(n)
            if old and 'error' in old:
                if not args.retry_missing:
                    result[n]=old
                    continue
                old=None
            queued[pool.submit(download,n,urls[n],old)]=n
        for job in as_completed(queued):
            result[queued[job]]=job.result()
            if len(result)%500==0 or len(result)==len(ids):
                print(len(result),'/',len(ids),'failed',sum('error' in x for x in result.values()),'elapsed',round(time.perf_counter()-t,2),'s',flush=True)
                atomic(ledger,json.dumps({'sources':META,'photos':{n:result[n] for n in ids if n in result}}).encode())
if __name__=='__main__':
    main()

