"""Estimate translation from pixels, with rejection, before using the frozen direction score."""
import argparse
import hashlib
import math
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from change_overlay import OVERLAY_SPEC, prepare_overlay
from score_directional_change import COEFFICIENT, DATA, OLD, OUT, RESULTS, read, save
from stress_directional_alignment import LEVELS, offset_signs, scaled
from summarize_validation_statistics import paired_interval


DEST = RESULTS / "对齐补偿_20261123"
COARSE = 128
MAX_FRACTION = 0.09
MIN_PSR = 7.0
CAP = 32
MIN_GAIN = 2.0
MAX_RESIDUAL = 12.0
REQUIRED_RATIO = 0.75
WINDOW = np.outer(np.hanning(COARSE), np.hanning(COARSE))


def estimate(reference, candidate):
    """Return the displacement from a reference point to its corresponding candidate point."""
    assert candidate.size == reference.size
    w,h = reference.size
    def spectrum(im):
        arr = np.asarray(im.resize((COARSE,COARSE), Image.Resampling.BILINEAR), dtype=np.float64)
        return np.fft.rfft2((arr-arr.mean())*WINDOW)
    a, b = reference.convert("L"), candidate.convert("L")
    cross = spectrum(b)*np.conj(spectrum(a))
    corr = np.fft.irfft2(cross / np.maximum(np.abs(cross), 1e-7), s=WINDOW.shape, axes=(0,1))
    iy, ix = np.unravel_index(np.argmax(corr), corr.shape)
    iy, ix = int(iy),int(ix)
    around = np.arange(-3,4)
    keep = np.ones(corr.shape,dtype=bool)
    keep[np.ix_((iy+around)%COARSE,(ix+around)%COARSE)] = False
    sidelobes = corr[keep]
    psr = (corr[iy,ix]-sidelobes.mean())/max(sidelobes.std(),1e-9)
    if psr < MIN_PSR:
        return 0,0,"weak_phase"
    px = ix if ix <= COARSE//2 else ix-COARSE
    py = iy if iy <= COARSE//2 else iy-COARSE
    if abs(px)/COARSE > MAX_FRACTION or abs(py)/COARSE > MAX_FRACTION:
        return 0,0,"large_shift"
    if px == py == 0:
        return 0,0,"zero_phase"
    mx,my = int(w*MAX_FRACTION),int(h*MAX_FRACTION)
    step = max(1,min(w,h)//64)
    ref_gray,cand_gray = np.asarray(a,dtype=np.int16),np.asarray(b,dtype=np.int16)
    sample = ref_gray[my:h-my:step,mx:w-mx:step]
    def residual(dx,dy):
        other = cand_gray[my+dy:h-my+dy:step,mx+dx:w-mx+dx:step]
        return float(np.minimum(np.abs(other-sample), CAP).mean())
    raw = residual(0,0)
    gx, gy = round(px*w/COARSE),round(py*h/COARSE)
    rx,ry = math.ceil(w/COARSE), math.ceil(h/COARSE)
    offsets = ((x,y) for x in range(max(-mx,gx-rx), min(mx,gx+rx)+1)
                      for y in range(max(-my,gy-ry), min(my,gy+ry)+1))
    value,_,dx,dy = min((residual(x,y),abs(x)+abs(y),x,y) for x,y in offsets)
    if (dx,dy)==(0,0) or value>MAX_RESIDUAL or raw-value<MIN_GAIN or value>raw*REQUIRED_RATIO:
        return 0,0,"residual_guard"
    return dx,dy,"accepted"


def crop_views(a,b,dx,dy):
    """Stress convention: a candidate shifted right meets the reference farther right."""
    w,h=a.size
    ax,ay=max(dx,0),max(dy,0)
    bx,by=max(-dx,0),max(-dy,0)
    ww,hh=w-abs(dx),h-abs(dy)
    return a.crop((ax,ay,ax+ww,ay+hh)),b.crop((bx,by,bx+ww,by+hh)),bx,by


def centroid(a,b,origin,canvas):
    mask,_ = prepare_overlay(a,b)
    array=np.asarray(mask,dtype=np.float64)
    mass=array.sum()
    if mass==0:
        return 0.,0.
    cx,cy=origin
    width,height=canvas
    x=(np.arange(a.width)+cx+.5)*2/width-1
    y=(np.arange(a.height)+cy+.5)*2/height-1
    return float(array.sum(axis=0)@x/mass),float(array.sum(axis=1)@y/mass)


def freeze_and_smoke():
    DEST.mkdir(parents=True,exist_ok=True)
    plan={"inputs":"Estimator takes two image tensors of the visible overlap. It has no access to filenames, instructions, targets, shift levels or injected displacement. Only the simulator and diagnostic comparisons know these. Coordinate origin after cropping follows the existing stress protocol identically for both arms.",
          "algorithm":"Hann-windowed whole-view gray phase correlation. Use the maximum wrapped correlation peak, compute peak-to-sidelobe ratio excluding a 7x7 square, validate small nonzero shift by local integer search around its estimate using capped grayscale absolute difference on identical center support. Reject uncertain proposals. No wrap/padding in difference masks; compensate only on the shared visible region, mapped into candidate coordinates.",
          "coarse":COARSE,"maximum_fraction":MAX_FRACTION,"minimum_psr":MIN_PSR,"cap":CAP,
          "required_absolute_MAE_gain":MIN_GAIN,"maximum_accepted_MAE":MAX_RESIDUAL,"required_ratio":REQUIRED_RATIO,
          "evaluation":"Complete existing 96 development and previously observed 413 heldout lexical-direction queries, unchanged top ten and old frozen VLM margins. Evaluate 0%, 2%, 5% regardless of sign; paired 10000-family bootstrap over queries. Report accepted candidate occurrences and distinct image pairs; injected offsets are used only for synthetic accuracy diagnostics.",
          "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    f=DEST/"固定方案.json"
    if f.exists():
        assert plan==read(f)
    else:
        save(f,plan)
    rng=np.random.default_rng(42)
    gray=rng.integers(10,245,size=(270,410),dtype=np.uint8)
    ref=Image.fromarray(gray,"L").convert("RGB")
    altered=ref.copy()
    altered.paste((210,35,30),(124,33,180,96))
    tests=[]
    for dx,dy in ((0,0),(8,-5),(-21,14),(21,14),(-8,-5)):
        a,b,_,_=crop_views(ref,altered,dx,dy)
        x,y,why=estimate(a,b)
        assert (x,y)==(dx,dy),(dx,dy,x,y,why)
        tests.append({"expected":[dx,dy],"estimated":[x,y],"decision":why})
    texture=Image.fromarray(rng.integers(10,245,size=gray.shape,dtype=np.uint8),"L").convert("RGB")
    for name,left,right in (("unrelated_textures",ref,texture),("flat_field",Image.new("RGB",ref.size),Image.new("RGB",ref.size))):
        x,y,why=estimate(left,right)
        assert (x,y)==(0,0),(name,x,y)
        tests.append({"control":name,"estimated":[x,y],"decision":why})
    save(DEST/"合成对照.json",tests)


@lru_cache(maxsize=8192)
def compare_pair(refname,candname):
    with Image.open(DATA/candname) as im:
        w,h=im.size
    scale=min(1.0,math.sqrt(OVERLAY_SPEC["work_pixel_limit"]/(w*h)))
    w,h=max(1,int(w*scale)),max(1,int(h*scale))
    a,b=scaled(refname,(w,h)),scaled(candname,(w,h))
    signs=offset_signs(refname,candname)
    measured=[]
    for level in LEVELS:
        injected=(signs[0]*round(level*w/100),signs[1]*round(level*h/100))
        ref,cand,cx,cy=crop_views(a,b,*injected)
        original=centroid(ref,cand,(cx,cy),(w,h))
        dx,dy,decision=estimate(ref,cand)
        adjusted=original
        if decision=="accepted":
            left,right,x0,y0=crop_views(ref,cand,-dx,-dy)
            adjusted=centroid(left,right,(cx+x0,cy+y0),(w,h))
        measured.append((original,adjusted,(dx,dy),injected,decision))
    return measured


def status_counts(counts,proposed,expected,decision):
    counts["observations"]+=1
    counts[decision]+=1
    if decision=="accepted":
        error=max(abs(a-b) for a,b in zip(proposed,expected))
        counts["accepted_exact"]+=int(error==0)
        counts["accepted_within_one_px"]+=int(error<=1)


def run(split):
    start=time.perf_counter()
    frozen=read(OUT/f"directional_{split}.json")
    ranking=RESULTS/"development/lincir_rankings.json" if split=="dev" else OLD/"baselines/macir_heldout/lincir_rankings.json"
    original={q["query_id"]:q for q in read(ranking)}
    stress=read(OUT/"方位规则_错位压力.json") if split=="holdout" else None
    previous={q["qid"]:q for q in stress["rows"]} if stress else {}
    rows=[]
    counted=set()
    counters={str(k):Counter() for k in LEVELS}
    unique={str(k):Counter() for k in LEVELS}
    for q in (r for r in frozen["rows"] if r["direction"]):
        base=original[q["qid"]]
        head=q["top10_scores_when_active"]
        assert [c["image"] for c in head]==[s["image"] for s in base["top100"][:10]]
        axis,sign={"left":(0,-1),"right":(0,1),"top":(1,-1),"bottom":(1,1)}[q["direction"]]
        scores={str(k):[[],[]] for k in LEVELS}
        applications=Counter()
        for c in head:
            key=(base["reference_image"],c["image"])
            for level,item in zip(LEVELS,compare_pair(*key)):
                before,after,dxy,expected,why=item
                if level==0:
                    assert np.allclose(before,c["centroid_xy"],rtol=0,atol=1e-12)
                for table,centre in zip(scores[str(level)],[before,after]):
                    table.append(c["original"]+COEFFICIENT*sign*centre[axis])
                status_counts(counters[str(level)],dxy,expected,why)
                if key not in counted:
                    status_counts(unique[str(level)],dxy,expected,why)
                applications[str(level)]+=int(why=="accepted")
            counted.add(key)
        target=base["target_image"];names=[c["image"] for c in head]
        ranks={}
        for level,tables in scores.items():
            values=[]
            for table in tables:
                order=sorted(range(10),key=table.__getitem__,reverse=True)
                values.append(1+order.index(names.index(target)) if target in names else q["ranks"]["original"])
            ranks[level]={"untreated":values[0],"corrected":values[1],"applications":applications[level]}
            if previous:
                assert values[0]==previous[q["qid"]]["position_ranks"][level]
        assert ranks["0"]["untreated"]==q["ranks"]["position"]
        rows.append({"qid":q["qid"],"family":q["family"],"ranks":ranks})
    summary={}
    for level in (str(k) for k in LEVELS):
        before=np.asarray([r["ranks"][level]["untreated"] for r in rows])
        after=np.asarray([r["ranks"][level]["corrected"] for r in rows])
        delta=(after==1).astype(int)-(before==1).astype(int)
        summary[level]={"r1":[int(sum(before==1)),int(sum(after==1))],"r5":[int(sum(before<=5)),int(sum(after<=5))],
                        "gains":int(np.sum(delta==1)),"losses":int(np.sum(delta==-1)),
                        "query_coverage":sum(r["ranks"][level]["applications"]>0 for r in rows),
                        "interval":paired_interval(delta,[r["family"] for r in rows]),"candidate_occurrences":dict(counters[level]),
                        "unique_candidate_pairs":dict(unique[level])}
    save(DEST/f"{split}.json",{"n":len(rows),"unique_image_pairs":len(counted),"wall_seconds":time.perf_counter()-start,
                               "levels":summary,"rows":rows})
    print(split,len(rows),{k:v["r1"] for k,v in summary.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["prepare","dev","holdout"])
    stage=parser.parse_args().stage
    if stage=="prepare":
        freeze_and_smoke()
    else:
        assert read(DEST/"固定方案.json")["code_sha256"]==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        assert len(read(DEST/"合成对照.json"))==7
        if stage=="holdout":
            assert read(DEST/"dev.json")["n"]==96
        run(stage)
