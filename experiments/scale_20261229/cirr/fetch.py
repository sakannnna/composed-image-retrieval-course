"""Fetch only official CIRR IDs from the pinned, short-side-256 M-BEIR image mirror."""
import hashlib, io, json, re, requests, threading, time, argparse, random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from PIL import Image

HERE=Path(__file__).resolve().parent
IMGS=HERE/'images'
SHA='ed2d90f4d612c07955a6d1585ef2e2de362ea34d'
ROOT='https://huggingface.co/datasets/clides/M-BEIR-CIRR-Images/resolve/'+SHA+'/'
OFFICIAL='https://raw.githubusercontent.com/Cuberick-Orion/CIRR/cirr_dataset/'
def read(p):return json.loads(p.read_bytes())
def write(p,obj):
    t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=1),encoding='utf8')
    t.replace(p)
def gitsha(b):return hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
def manifest():
    names={}
    for r in read(HERE/'orig.json')['tree']:
        src=r['path']
        if not src.startswith(('captions/','image_splits/')) or not src.endswith(('train.json','val.json')):continue
        p=HERE/Path(src).name
        if not p.exists():
            x=requests.get(OFFICIAL+src,timeout=(10,45));x.raise_for_status()
            assert gitsha(x.content)==r['sha'];p.write_bytes(x.content)
        assert gitsha(p.read_bytes())==r['sha']
        if src.startswith('image_splits/'):names.update(read(p))
    p=HERE/'image_index.json'
    if not p.exists():
        data=read(HERE/'all_images.json')
        assert data['sha']==SHA
        by_path={x['path']:x for x in data['images'] if x['type']=='file'}
        picks={k:by_path['mbeir_images/cirr_images/'+v[2:-3]+'jpg'] for k,v in names.items()}
        write(p,dict(sha=SHA,files=picks))
    data=read(p)
    assert data['sha']==SHA and set(data['files'])==set(names) and len(names)==19236
    return data['files']

local=threading.local()
class Gate:
    def __init__(self,hz):
        self.lock=threading.Lock();self.next=0;self.interval=1/hz;self.last=0
    def wait(self):
        while True:
            with self.lock:
                t=time.monotonic()
                if t>=self.next:
                    self.next=t+self.interval
                    return
                d=self.next-t
            time.sleep(d)
    def pause(self,r):
        remaining=r.headers.get('ratelimit','')
        a=re.search(r'r=(\d+)',remaining);t=re.search(r't=(\d+)',remaining)
        if r.status_code!=429 and (not a or int(a[1])>12):return
        secs=int(t[1])+2 if t else int(r.headers.get('retry-after','60'))+2
        with self.lock:
            self.next=max(self.next,time.monotonic()+secs)
            if time.monotonic()-self.last>10:print('public rate limit, waiting',secs,flush=True)
            self.last=time.monotonic()

def get(k,r,gate):
    p=IMGS/(k+'.jpg')
    if not hasattr(local,'session'):local.session=requests.Session()
    for attempt in range(6):
        try:
            if p.exists() and attempt==0:b=p.read_bytes()
            elif (HERE/p.name).exists() and attempt==0:b=(HERE/p.name).read_bytes()
            else:
                gate.wait()
                response=local.session.get(ROOT+r['path'],timeout=(12,24))
                for h in [*response.history,response]:gate.pause(h)
                response.raise_for_status();b=response.content
            if len(b)!=r['size'] or gitsha(b)!=r['oid']:raise ValueError('mirror checksum failed')
            with Image.open(io.BytesIO(b)) as img:img.load();size=list(img.size)
            if not p.exists() or attempt:
                tmp=p.with_suffix('.part');tmp.write_bytes(b);tmp.replace(p)
            return dict(sha256=hashlib.sha256(b).hexdigest(),size=size,bytes=len(b))
        except (ValueError,requests.RequestException,OSError) as e:
            if attempt==5:return dict(error=str(e)[:150])
            time.sleep(1.5**attempt)

def fetch(rate,workers,splits):
    files=manifest();IMGS.mkdir(exist_ok=True)
    gate=Gate(rate)
    with ThreadPoolExecutor(workers) as pool:
        for split in splits:
            ids=read(HERE/f'split.rc2.{split}.json')
            out=HERE/(split+'_download.json')
            order=list(ids)
            if split=='train':
                # Request all members of a group consecutively to make partial progress useful.
                groups={r['img_set']['id']:r['img_set']['members'] for r in read(HERE/'cap.rc2.train.json')}
                keys=sorted(groups,key=lambda x:hashlib.sha256(f'cirr-groups|{x}'.encode()).hexdigest())
                order=list(dict.fromkeys(k for g in keys for k in groups[g]))
                assert set(ids)==set(order)
            t=time.monotonic();records={}
            jobs={pool.submit(get,k,files[k],gate):k for k in order}
            for j in as_completed(jobs):
                k=jobs[j];records[k]=j.result()
                if len(records)%250==0 or len(records)==len(ids):
                    err=sum('error' in r for r in records.values())
                    print(split,len(records),'/',len(ids),'errors',err,round(time.monotonic()-t,1),flush=True)
                    write(out,dict(source=ROOT,total=len(ids),photos={k:records[k] for k in ids if k in records}))
            if err:print(split,'retry failures by rerunning fetch.py',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--rate',type=float,default=9.4)
    p.add_argument('--workers',type=int,default=14)
    p.add_argument('--splits',nargs='+',default=['val','train'])
    opt=p.parse_args()
    fetch(opt.rate,opt.workers,opt.splits)
