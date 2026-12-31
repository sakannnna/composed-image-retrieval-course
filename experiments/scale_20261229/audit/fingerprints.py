"""Content-addressed CPU-only image fingerprints and exhaustive pHash<=7 search."""
import hashlib
import io
import os
import sqlite3
from collections import defaultdict
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PILOT = ROOT.parent / 'cir_pilot'
DATA = PILOT / 'data'
RESULTS = PILOT / 'results'

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

_COS = np.cos((np.arange(32) + .5) * np.arange(8)[:, None] * np.pi / 32)
_COS[0] /= np.sqrt(2)
_BANDS = np.random.default_rng(20261229).permutation(64)

def code(x):
    return np.packbits(x).tobytes().hex()

def compute(raw):
    with Image.open(io.BytesIO(raw)) as src:
        im = src.convert('RGB')
    pix = digest(str(im.size).encode()+im.tobytes())
    thumb = im.resize((32,32), Image.Resampling.LANCZOS)
    dct = _COS @ np.asarray(thumb.convert('L')) @ _COS.T
    ph = code((dct.ravel() > np.median(dct))[_BANDS])
    dh = np.asarray(im.convert('L').resize((9,8), Image.Resampling.LANCZOS))
    dh = code(dh[:,1:] > dh[:,:-1])
    return pix, ph, dh, thumb.tobytes()

def scan(paths, *, cache=None, known=None):
    if cache is None:
        first=next(iter(paths),None)
        category=str(first[0]) if isinstance(first,tuple) else ''
        if category.startswith('mit'):
            cache='thumbs_mit.sqlite3'
        elif category.startswith('cirr'):
            cache='thumbs_cirr.sqlite3'
        elif category.startswith('zap'):
            cache='thumbs_zap.sqlite3'
        else:
            cache='thumbs.sqlite3'
    db = sqlite3.connect(HERE / cache, timeout=180)
    db.execute('CREATE TABLE IF NOT EXISTS fp (sha TEXT PRIMARY KEY, pix TEXT, ph TEXT, dh TEXT, thumb BLOB)')
    try:
        for i,(name,p) in enumerate(paths.items()):
            raw = None
            if known is not None and name in known:
                sha=known[name]
            else:
                raw = p.read_bytes()
                sha = digest(raw)
            fp = db.execute('SELECT pix, ph, dh, thumb FROM fp WHERE sha=?', (sha,)).fetchone()
            if fp is None:
                if raw is None:
                    raw=p.read_bytes()
                    assert digest(raw)==sha,name
                fp = compute(raw)
                db.execute('INSERT OR IGNORE INTO fp VALUES (?,?,?,?,?)', (sha, *fp))
            if (i+1)%128 == 0:
                db.commit()
            pix,ph,dh,thumb = fp
            yield name,(sha,pix,int(ph,16),int(dh,16),thumb)
        db.commit()
    finally:
        db.close()

def pairs(fp):
    # For <=7 differing bits, at least one of the four 16-bit bands differs by <=1 bit.
    # Each qualifying pair therefore reaches the exact Hamming verification.
    bands = [defaultdict(list) for _ in range(4)]
    flips = [0]+[1<<k for k in range(16)]
    for b,(_,_,ph,dh,thumb) in fp.items():
        candidates = set()
        for k,band in enumerate(bands):
            key=(ph>>(16*k))&65535
            for flip in flips:
                candidates.update(band.get(key^flip,()))
            band[key].append(b)
        for a in sorted(candidates):
            sh,pix,other,other_dh,other_thumb = fp[a]
            dist = (ph ^ other).bit_count()
            if dist>7:
                continue
            diff = np.frombuffer(thumb, np.uint8).astype(np.float32)-np.frombuffer(other_thumb, np.uint8)
            rmse = float(np.sqrt(np.mean(diff**2)))
            dd = (dh ^ other_dh).bit_count()
            tag = ('file' if sh==fp[b][0] else 'rgb' if pix==fp[b][1] else
                   'near' if rmse<=12 and dd<=10 else 'check')
            yield a,b,tag,dist,dd,round(rmse,3)
