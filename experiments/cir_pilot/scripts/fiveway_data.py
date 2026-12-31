"""Build independent five-choice tasks on original COCO photographs and audited contact sheets."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import time

from PIL import Image, ImageOps
import requests

from instance_edit_data import load, write

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data/fiveway_replacement_20261125"
OUT = ROOT/"results/实物替换五选一_20261125"
COCO = ROOT/"data/coco_val_instances_2017"
ANNOT = COCO/"instances_val2017.json"
ANNOT_SHA = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
ANNOT_URL = "https://huggingface.co/datasets/pcuenq/coco2017-instances/resolve/0d2b1478a7c692d6227612841b28512da3def874/instances_val2017.json"
S3 = "https://s3.amazonaws.com/images.cocodataset.org/val2017/"
AXES = {"horizontal":("leftmost","rightmost"),"vertical":("topmost","bottommost")}
CLASSES_TO_SKIP = {"person","knife"}
ROLES = ("replace0","replace1","add","decoy0","decoy1")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def tag(*values):
    return hashlib.sha256("|".join(map(str,values)).encode()).hexdigest()[:18]


def annotations():
    COCO.mkdir(exist_ok=True)
    if not ANNOT.is_file():
        res = requests.get(ANNOT_URL,timeout=(12,65))
        res.raise_for_status()
        assert hashlib.sha256(res.content).hexdigest()==ANNOT_SHA
        tmp = ANNOT.with_suffix(".part")
        tmp.write_bytes(res.content)
        tmp.replace(ANNOT)
    assert digest(ANNOT)==ANNOT_SHA
    return load(ANNOT)


def center(a,axis):
    b=a["bbox"]
    return b[axis]+b[axis+2]/2


def usable(a,im):
    return not a["iscrowd"] and min(a["bbox"][2:])>=22 and a["area"]>=.009*im["width"]*im["height"]


def distinct(a,b):
    x,y,w,h=a["bbox"]
    xx,yy,ww,hh=b["bbox"]
    inter=max(0,min(x+w,xx+ww)-max(x,xx))*max(0,min(y+h,yy+hh)-max(y,yy))
    return inter<=.65*min(w*h,ww*hh)


def separated(a,b,im,j):
    return distinct(a,b) and abs(center(a,j)-center(b,j))>=.16*(im["width"],im["height"])[j]


def area_order(anns):
    a,b=anns
    mask_ratio=a["area"]/b["area"]
    box_ratio=(a["bbox"][2]*a["bbox"][3])/(b["bbox"][2]*b["bbox"][3])
    if min(mask_ratio,box_ratio)>=1.65:
        return 0
    if max(mask_ratio,box_ratio)<=1/1.65:
        return 1
    return None


def collect(axis,groups,images):
    j=list(AXES).index(axis)
    ref,add,pair=defaultdict(list),defaultdict(list),defaultdict(list)
    for i,classes in groups.items():
        im=images[i]
        single={k:v[0] for k,v in classes.items() if len(v)==1 and usable(v[0],im)}
        for old,aa in classes.items():
            if len(aa)==2 and all(usable(v,im) for v in aa) and separated(*aa,im,j):
                large=area_order(sorted(aa,key=lambda v:center(v,j)))
                if large is not None:
                    ref[old,large].append(i)
                for target,bb in single.items():
                    if all(distinct(a,bb) for a in aa):
                        add[old,target].append(i)
        for old,a in single.items():
            for target,b in single.items():
                if old!=target and separated(a,b,im,j):
                    pair[old,target,int(center(b,j)>center(a,j))].append(i)
    return ref,add,pair


def choose_families():
    coco=annotations()
    images={v["id"]:v for v in coco["images"]}
    cats={c["id"]:c for c in coco["categories"] if c["name"] not in CLASSES_TO_SKIP}
    groups=defaultdict(lambda:defaultdict(list))
    for a in coco["annotations"]:
        if a["category_id"] in cats:
            groups[a["image_id"]][a["category_id"]].append(a)
    indices={k:collect(k,groups,images) for k in AXES}
    triples={}
    for axis,(refs,adds,pairs) in indices.items():
        triples[axis]=[(o,t,d) for o,t in adds if refs[o,0] and refs[o,1] and pairs[o,t,0] and pairs[o,t,1]
                       for d in cats if d not in (o,t) and pairs[o,d,0] and pairs[o,d,1]]
    used=set()
    count=Counter()
    plans=[]
    for _ in range(20):
        for axis in AXES:
            refs,adds,pairs=indices[axis]
            choices=sorted(triples[axis],key=lambda z:(count[axis,z[0]],count["target",z[1]],
                           cats[z[1]]["supercategory"]!=cats[z[2]]["supercategory"],tag(axis,*z)))
            for o,t,d in choices:
                if count[axis,o]>=4:
                    continue
                fields=[(refs[o,0],(t,d)),(refs[o,1],(t,d)),(pairs[o,t,0],(d,)),(pairs[o,t,1],(d,)),
                        (adds[o,t],(d,)),(pairs[o,d,0],(t,)),(pairs[o,d,1],(t,))]
                ids=[]
                for ix,(options,absent) in enumerate(fields):
                    pool=[i for i in options if i not in used and i not in ids and not any(k in groups[i] for k in absent)]
                    if not pool:
                        break
                    ids.append(min(pool,key=lambda i:tag(axis,o,t,d,ix,i)))
                if len(ids)!=7:
                    continue
                sid="C"+tag(axis,o,t,d,*ids)[:8]
                plans.append(dict(scene=sid,axis=axis,old=cats[o]["name"],new=cats[t]["name"],decoy=cats[d]["name"],
                                  source="coco",frames=dict(zip(("ref0","ref1",*ROLES),[images[i]["file_name"] for i in ids],strict=True))))
                used.update(ids)
                count[axis,o]+=1
                count["target",t]+=1
                triples[axis].remove((o,t,d))
                break
    assert len(used)==len(plans)*7
    return plans,images


def photo_file(name):
    if name[0].isdigit():
        return COCO/"images"/name
    folder = "composites" if name.startswith("p") else "generated"
    return DATA/folder/name


def article(name):
    return ("an " if name[0].lower() in "aeiou" else "a ")+name


def queries(plans):
    rows,answers=[],{}
    for p in plans:
        f=p["frames"]
        cands=[f[k] for k in ROLES]
        random.Random(tag(p["scene"],"blind order")).shuffle(cands)
        old,new=p["old"],p["new"]
        order="left-to-right" if p["axis"]=="horizontal" else "top-to-bottom"
        for kind in (("explicit","reference") if p["source"]=="coco" else ("explicit",)):
            for side in (0,1):
                pointing=AXES[p["axis"]][side]
                if kind=="explicit":
                    reference=f["ref0"]
                    instruction=f"Replace the {pointing} {old} with {article(new)}. Keep the other {old}."
                else:
                    reference=f["ref"+str(side)]
                    instruction=f"Replace whichever {old} takes up more of the reference photo with {article(new)}. Keep their {order} order."
                qid="q"+tag(p["scene"],kind,side)
                rows.append(dict(qid=qid,scene=p["scene"],source=p["source"],family=kind,instruction=instruction,
                                 reference=reference,candidates=cands))
                answers[qid]=dict(gold=f[f"replace{side}"],wrong_side=f[f"replace{1-side}"],addition=f["add"],
                                  wrong_noun=f[f"decoy{side}"],both_wrong=f[f"decoy{1-side}"],side=side)
    return rows,answers


def download(plans,images,provenance="photo_provenance.json"):
    (COCO/"images").mkdir(exist_ok=True)
    def fetch(name):
        dst=photo_file(name)
        if not dst.exists():
            for attempt in range(4):
                try:
                    r=requests.get(S3+name+"?fiveway=1",timeout=(12,35))
                    r.raise_for_status()
                    tmp=dst.with_suffix(".part")
                    tmp.write_bytes(r.content)
                    with Image.open(tmp) as im:
                        im.verify()
                    tmp.replace(dst)
                    break
                except (requests.RequestException,OSError):
                    if attempt==3:
                        raise
                    time.sleep(attempt+1)
        meta=images[int(dst.stem)]
        with Image.open(dst) as im:
            assert im.size==(meta["width"],meta["height"]) and im.getexif().get(274,1) in (0,1)
        return dict(name=name,sha256=digest(dst),url=S3+name,flickr=meta["flickr_url"],license_id=meta["license"])
    names=sorted({n for p in plans for n in p["frames"].values()})
    with ThreadPoolExecutor(max_workers=8) as pool:
        photos=list(pool.map(fetch,names))
    write(DATA/provenance,dict(annotation_sha256=ANNOT_SHA,licenses=annotations()["licenses"],photos=photos))


def audit_pages(plans,marked=False):
    from PIL import ImageDraw, ImageFont
    font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",17)
    dest=DATA/"audit"
    dest.mkdir(exist_ok=True)
    if marked:
        db=annotations()
        boxes=defaultdict(list)
        cats={c["id"]:c["name"] for c in db["categories"]}
        for ann in db["annotations"]:
            boxes[ann["image_id"]].append((cats[ann["category_id"]],ann["bbox"]))
    for start in range(0,len(plans),4):
        part=plans[start:start+4]
        board=Image.new("RGB",(7*200,254*len(part)),(244,245,243))
        draw=ImageDraw.Draw(board)
        for i,p in enumerate(part):
            y=i*254
            draw.text((4,y),f"{start+i+1}   {p['scene']}   {p['axis']}   {p['old']}  ->  {p['new']}   / foil: {p['decoy']}",fill="black",font=font)
            for j,(key,name) in enumerate(p["frames"].items()):
                with Image.open(photo_file(name)) as im:
                    im=im.convert("RGB")
                if marked:
                    marks=ImageDraw.Draw(im)
                    colors={p["old"]:"#18eed6",p["new"]:"#ffb000",p["decoy"]:"#e136d5"}
                    for noun,(xx,yy,w,h) in boxes[int(Path(name).stem)]:
                        if noun in colors:
                            marks.rectangle((xx,yy,xx+w,yy+h),outline=colors[noun],width=3)
                im=ImageOps.contain(im,(197,201))
                board.paste(im,(j*200+(200-im.width)//2,y+27+(201-im.height)//2))
                draw.text((j*200+6,y+229),key,fill="black",font=font)
        prefix="marked" if marked else "review"
        board.save(dest/f"{prefix}_{1+start//4:02}.jpg",quality=89)


def prepare():
    plans,images=choose_families()
    write(DATA/"natural_pool.json",plans)
    print("Allocated",len(plans),Counter(p["axis"] for p in plans),flush=True)
    download(plans,images)
    audit_pages(plans)


def lock():
    review=load(DATA/"visual_review.json")
    pool=load(DATA/"natural_pool.json")+load(DATA/"generated_pool.json")+load(DATA/"composite_pool.json")
    assert set(review)=={p["scene"] for p in pool}
    plans=[p for p in pool if p["source"]=="coco" or review[p["scene"]]["include"]]
    cohorts={
        "natural_confirmed":[p["scene"] for p in plans if p["source"]=="coco" and review[p["scene"]]["include"]],
        "natural_annotations":[p["scene"] for p in plans if p["source"]=="coco"],
        "generated":[p["scene"] for p in plans if p["source"]=="generated"],
        "composite":[p["scene"] for p in plans if p["source"]=="composite"],
    }
    rows,truth=queries(plans)
    assert len(rows)==len(truth)==len({r["qid"] for r in rows})
    for r in rows:
        a=truth[r["qid"]]
        assert set(r["candidates"])=={a[k] for k in ("gold","wrong_side","addition","wrong_noun","both_wrong")}
        assert all(photo_file(n).is_file() for n in [r["reference"],*r["candidates"]])
    write(DATA/"queries.json",rows)
    write(DATA/"answers.json",truth)
    write(DATA/"evaluation_cohorts.json",cohorts)
    print("Locked",len(plans),"families,",len(rows),"queries")


def verify():
    import numpy as np
    from PIL import ImageChops
    natural=load(DATA/"natural_pool.json")
    composites=load(DATA/"composite_pool.json")
    generated=load(DATA/"generated_pool.json")
    cohorts=load(DATA/"evaluation_cohorts.json")
    rows=load(DATA/"queries.json")
    original_ids={n for p in natural for n in p["frames"].values()}
    assert len(original_ids)==7*len(natural)
    source=load(DATA/"composite_sources.json")
    geometry={r["scene"]:r for r in load(DATA/"composite_geometry.json")}
    pasted_ids={fn for p in geometry.values() for fn in p["coco_image_ids"]}
    assert len(pasted_ids)==4*len(composites)
    assert pasted_ids.isdisjoint({int(Path(n).stem) for n in original_ids})
    assert pasted_ids=={int(Path(x["name"]).stem) for x in source["photos"]}
    original=load(DATA/"photo_provenance.json")
    assert original_ids=={p["name"] for p in original["photos"]}
    for catalog in (source,original):
        assert all(digest(photo_file(r["name"]))==r["sha256"] for r in catalog["photos"])
    for p in composites:
        g=geometry[p["scene"]]
        axis=int(p["axis"]=="vertical")
        rgb={}
        for k,n in p["frames"].items():
            assert digest(photo_file(n))==g["frames"][k]
            with Image.open(photo_file(n)) as im:
                rgb[k]=np.asarray(im.convert("RGB"))
        ref,added=rgb["ref0"],rgb["add"]
        old=(ref!=g["background"]).any(2)
        assert (ref[old]==added[old]).all() and ((ref!=added).any(2)).sum()>100
        for k in ("replace0","replace1","decoy0","decoy1"):
            yy,xx=np.nonzero((ref!=rgb[k]).any(2))
            pos=yy if axis else xx
            assert len(pos)>100 and (pos.max()<256 if k.endswith("0") else pos.min()>=256)
    for p in generated:
        board=DATA/"boards"/p["board"]
        assert digest(board)==p["board_sha256"]
        with Image.open(board) as source_im:
            w,h=source_im.width//3,source_im.height//2
            for k,n in enumerate(p["frames"].values()):
                x,y=k%3*w,k//3*h
                patch=source_im.crop((x+4,y+4,x+w-4,y+h-4)).convert("RGB")
                with Image.open(photo_file(n)) as frame:
                    image=frame.convert("RGB")
                    assert image.size==patch.size and ImageChops.difference(patch,image).getbbox() is None
    key_files=("queries.json","answers.json","evaluation_cohorts.json","visual_review.json","composite_choices.json",
               "photo_provenance.json","composite_sources.json","composite_geometry.json","generated_pool.json")
    report=dict(unique_ranked_images=len({n for r in rows for n in [r["reference"],*r["candidates"]]}),
            unmodified_photos=len(original_ids),public_cutout_source_photos=len(pasted_ids),
            evaluated_cutout_source_photos=4*len(cohorts["composite"]),generated_panels_checked=6*len(generated),
            composite_state_images_checked=6*len(composites),data_file_sha256={f:digest(DATA/f) for f in key_files})
    write(OUT/"asset_checks.json",report)
    print("Verified input assets and exact pixel interventions.",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("prepare","lock","verify"))
    {"prepare":prepare,"lock":lock,"verify":verify}[cli.parse_args().stage]()
