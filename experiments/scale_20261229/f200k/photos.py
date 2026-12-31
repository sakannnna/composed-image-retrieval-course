"""Exact and conservative visual duplicates on CPU. Cache only derived fingerprints."""
from collections import defaultdict
import hashlib, io, json, sqlite3
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from fetch import HERE

DATA=HERE.parents[1]/'cir_pilot/data'
OLD=DATA/'fashion200k_pants'
def read(p):return json.loads(p.read_bytes().decode('utf-8-sig'))
def digest(b):return hashlib.sha256(b).hexdigest()

class Photos:
    def __init__(self):
        self.con=sqlite3.connect(HERE/'fingerprints.sqlite',timeout=120)
        self.con.execute('create table if not exists fp(sha text primary key,pixel text,dh text,thumb blob)')
        self.n=0
        self.bytes={}
        self.pixels={}
        self.buckets=defaultdict(list)

    def fp(self,b):
        sha=digest(b)
        row=self.con.execute('select pixel,dh,thumb from fp where sha=?',(sha,)).fetchone()
        if not row:
            with Image.open(io.BytesIO(b)) as im:
                im=ImageOps.exif_transpose(im).convert('RGB')
                pixel=digest(str(im.size).encode()+im.tobytes())
                thumb=im.resize((32,32),Image.Resampling.LANCZOS).tobytes()
                a=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS))
                dh=np.packbits(a[:,1:]>a[:,:-1]).tobytes().hex()
            row=(pixel,dh,thumb)
            self.con.execute('insert or ignore into fp values(?,?,?,?)',(sha,*row))
            self.n+=1
            if self.n%256==0:self.con.commit()
        pixel,dh,thumb=row
        return (sha,pixel,int(dh,16),np.frombuffer(thumb,np.uint8))

    @staticmethod
    def buckets_of(dh):
        # 5 disjoint blocks, so Hamming <= 4 implies at least one common block.
        for i in range(5):yield i,(dh>>(13*i))&8191

    def add(self,fp,sku):
        sha,pixel,dh,_=fp
        self.bytes[sha]=self.pixels[pixel]=sku
        for bucket in self.buckets_of(dh):self.buckets[bucket].append((sku,fp))

    def match(self,fp):
        sha,pixel,dh,thumb=fp
        if sha in self.bytes:return 'file',self.bytes[sha]
        if pixel in self.pixels:return 'pixel',self.pixels[pixel]
        for bucket in self.buckets_of(dh):
            for sku,(_,_,h,t) in self.buckets[bucket]:
                if (h^dh).bit_count()<=4 and np.abs(thumb.astype('int16')-t).mean()<=3:return 'near',sku

    def load_old(self):
        for d in [OLD,*sorted(DATA.glob('fashioniq_*_val'))]:
            rows=sorted((d/'images').glob('*.jpg'))
            for p in rows:self.add(self.fp(p.read_bytes()),d.name+'/'+p.stem)
            print(d.name,len(rows),flush=True)
            self.con.commit()

if __name__=='__main__': Photos().load_old()
