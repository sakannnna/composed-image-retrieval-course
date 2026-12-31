"""Run frozen retrieval, detector grounding, and independent-reference region checks."""
import argparse
from collections import defaultdict
import itertools
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch

from fiveway_data import DATA, OUT, ROOT, annotations, digest, load, photo_file, write

MANIFEST=DATA/"queries.json"
CHECKPOINT=ROOT/"weights/torchvision/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"
METHODS=("lincir","qwen","counts","no_order","no_appearance","no_absence","joint","reversed","local")


def parse(text):
    direct=re.fullmatch(r"Replace the (leftmost|rightmost|topmost|bottommost) (.+) with an? (.+)\. Keep the other (.+)\.",text)
    if direct:
        side,old,new,repeated=direct.groups()
        assert old==repeated
        return old,new,int(side in ("topmost","bottommost")),int(side in ("rightmost","bottommost"))
    relative=re.fullmatch(r"Replace whichever (.+) takes up more of the reference photo with an? (.+)\. Keep their (left-to-right|top-to-bottom) order\.",text)
    if not relative:
        raise ValueError(text)
    old,new,order=relative.groups()
    return old,new,int(order=="top-to-bottom"),None


def terms_by_image(rows):
    terms=defaultdict(set)
    for row in rows:
        old,new,*_=parse(row["instruction"])
        terms[row["reference"]].add(old)
        for name in row["candidates"]:
            terms[name].update((old,new))
    return terms


def qwen():
    from encode_external_change_pairs import score_direct_pairs
    rows=[dict(r,paths=[photo_file(n) for n in [r["reference"],*r["candidates"]]]) for r in load(MANIFEST)]
    score_direct_pairs(rows,MANIFEST,OUT/"qwen_records",OUT/"qwen.json")


def ensure_weights():
    if not CHECKPOINT.exists():
        CHECKPOINT.parent.mkdir(parents=True,exist_ok=True)
        torch.hub.download_url_to_file("https://download.pytorch.org/models/"+CHECKPOINT.name,str(CHECKPOINT),
                                      hash_prefix="dd69338a",progress=False)
    assert digest(CHECKPOINT)=="dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf"


@torch.inference_mode()
def detect():
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
    from torchvision.transforms.functional import pil_to_tensor
    ensure_weights()
    model=fasterrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None)
    model.load_state_dict(torch.load(CHECKPOINT,map_location="cpu",weights_only=True))
    model.eval().cuda()
    categories=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT.meta["categories"]
    terms=terms_by_image(load(MANIFEST))
    assert {x for v in terms.values() for x in v}.issubset(set(categories))
    names=sorted(terms)
    result={}
    for i in range(0,len(names),2):
        part=names[i:i+2]
        batch=[]
        for name in part:
            with Image.open(photo_file(name)) as im:
                batch.append(pil_to_tensor(im.convert("RGB")).cuda().float()/255)
        for name,tensor,pred in zip(part,batch,model(batch),strict=True):
            h,w=tensor.shape[1:]
            dets=[]
            for box,lab,sc in zip(pred["boxes"].tolist(),pred["labels"].tolist(),pred["scores"].tolist(),strict=True):
                noun=categories[lab]
                if noun in terms[name] and sc>=.05:
                    coords=[min(1.,max(0.,v/scale)) for v,scale in zip(box,(w,h,w,h),strict=True)]
                    if coords[0]<coords[2] and coords[1]<coords[3]:
                        dets.append(dict(noun=noun,box=coords,score=sc))
            result[name]=dets
        if (i+2)%50==0:
            print("Detector photos",i+2,"/",len(names),flush=True)
    write(OUT/"detections.json",dict(manifest=digest(MANIFEST),weight=digest(CHECKPOINT),images=result))


def area(box):
    return (box[2]-box[0])*(box[3]-box[1])


def center(box,axis):
    return (box[axis]+box[axis+2])/2


def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/(area(a)+area(b)-inter+1e-12)


def assign(dets,old,axis,explicit):
    usable=[d for d in dets if d["noun"]==old and d["score"]>=.35]
    pairs=[(a,b) for a,b in itertools.combinations(usable,2) if iou(a["box"],b["box"])<=.40
           and abs(center(a["box"],axis)-center(b["box"],axis))>=.08]
    if not pairs:
        return None
    p=max(pairs,key=lambda t:t[0]["score"]*t[1]["score"])
    ordered=sorted(p,key=lambda d:center(d["box"],axis))
    if explicit is None:
        sizes=[area(d["box"]) for d in ordered]
        if max(sizes)/min(sizes)<1.2:
            return None
        side=int(sizes[1]>sizes[0])
    else:
        side=explicit
    return (ordered[side],ordered[1-side],side)


def true_reference_boxes(rows):
    # Only called on the explicitly separate reference-oracle path.
    db=annotations()
    imgs={v["id"]:v for v in db["images"]}
    labels={v["id"]:v["name"] for v in db["categories"]}
    idx=defaultdict(list)
    needed={(int(Path(r["reference"]).stem),parse(r["instruction"])[0]) for r in rows}
    for a in db["annotations"]:
        key=(a["image_id"],labels[a["category_id"]])
        if key in needed:
            v=imgs[a["image_id"]]
            x,y,w,h=a["bbox"]
            box=[max(0,x/v["width"]),max(0,y/v["height"]),min(1,(x+w)/v["width"]),min(1,(y+h)/v["height"])]
            idx[key].append(dict(noun=key[1],score=1.,box=box))
    assert all(len(idx[key])==2 for key in needed)
    return idx


def crop_key(name,det):
    return (photo_file(name),tuple(det["box"]))


def local_scores(row,assigned,detections,features):
    old,new,axis,_=parse(row["instruction"])
    target,keep,side=assigned
    variants=("counts","no_order","no_appearance","no_absence","joint")
    results={k:[] for k in (*variants,"reversed")}
    debug=[]
    def check(name,s,keeper):
        ds=detections[name]
        extras=[d for d in ds if d["noun"]==old]
        pairs=[(a,b) for a in ds if a["noun"]==new for b in extras if iou(a["box"],b["box"])<=.40]
        best={k:(.05,{}) for k in variants}
        for a,b in pairs:
            match=(int(center(a["box"],axis)>center(b["box"],axis))==s and center(a["box"],axis)!=center(b["box"],axis))
            extra=max((d["score"] for d in extras if d is not b and iou(d["box"],b["box"])<=.40),default=0.)
            desc=float(np.dot(features[crop_key(name,b)],features[crop_key(row["reference"],keeper)]))
            factors=[a["score"],b["score"],max(.05,1.-extra),1. if match else .05,max(.05,min(1.,(1+desc)/2))]
            values={"joint":math.prod(factors),"no_absence":math.prod(factors[:2]+factors[3:]),
                    "no_order":math.prod(factors[:3]+factors[4:]),"no_appearance":math.prod(factors[:4]),
                    "counts":math.prod(factors[:3])}
            for k,prod in values.items():
                score=prod**.2
                if score>best[k][0]:
                    best[k]=(score,dict(factors=factors,target_box=a["box"],retained_box=b["box"]))
        return best
    for name in row["candidates"]:
        b=check(name,side,keep)
        for k in b:
            results[k].append(b[k][0])
        results["reversed"].append(check(name,1-side,target)["joint"][0])
        debug.append(b["joint"][1])
    return results,debug


@torch.inference_mode()
def rank(oracle=False):
    from instance_replace_probe import VisualEncoder
    from train_lincir_adapter import Retriever
    from train_synthetic_transfer import encode_photos
    rows=load(MANIFEST)
    det=load(OUT/"detections.json")
    q=load(OUT/"qwen.json")
    assert det["manifest"]==q["manifest_sha256"]==digest(MANIFEST)
    qwen_rows={x["query_id"]:x for x in q["rows"]}
    detections=det["images"]
    if oracle:
        rows=[r for r in rows if r["source"]=="coco"]
        ground=true_reference_boxes(rows)
    names=sorted(terms_by_image(rows))
    raw=encode_photos([photo_file(n) for n in names])
    lookup=dict(zip(names,raw,strict=True))
    model=Retriever()
    X,E=model.prefix(torch.stack([lookup[r["reference"]] for r in rows]),[r["instruction"] for r in rows])
    queries=model.predict(X,E).cpu().numpy()
    del model
    assigned={}
    cache=set()
    for r in rows:
        old,_,axis,exp=parse(r["instruction"])
        source=(ground[int(Path(r["reference"]).stem),old] if oracle else detections[r["reference"]])
        assigned[r["qid"]]=a=assign(source,old,axis,exp)
        if a:
            cache.update(crop_key(r["reference"],d) for d in a[:2])
            cache.update(crop_key(n,d) for n in r["candidates"] for d in detections[n] if d["noun"]==old)
        if oracle:
            assert a is not None
    encoder=VisualEncoder()
    encoder.prepare(cache)
    predictions={}
    for r,u in zip(rows,queries,strict=True):
        qid=r["qid"]
        qrec=qwen_rows[qid]
        assert qrec["reference"]==r["reference"] and qrec["candidates"]==r["candidates"]
        g=torch.nn.functional.normalize(torch.stack([lookup[n] for n in r["candidates"]]),dim=-1).numpy()
        margins=np.asarray(qrec["margins"])
        log_approval=-np.logaddexp(0,-margins)
        scores=dict(lincir=(g@u).tolist(),qwen=margins.tolist())
        a=assigned[qid]
        if a:
            local,debug=local_scores(r,a,detections,encoder.cache)
            source_boxes=[d["box"] for d in a[:2]]
            for k,v in local.items():
                scores[k]=(log_approval+np.log(v)).tolist()
        else:
            local={"joint":[.05]*len(g)}
            debug=[{} for _ in g]
            source_boxes=[]
            for k in ("counts","no_order","no_appearance","no_absence","joint","reversed"):
                scores[k]=log_approval.tolist()
        scores["local"]=local["joint"]
        assert set(scores)==set(METHODS) and np.isfinite(list(scores.values())).all()
        predictions[qid]=dict(candidates=r["candidates"],scores=scores,selected_side=a[2] if a else None,
                              source_boxes=source_boxes,local_evidence=debug)
    write(OUT/("oracle.json" if oracle else "predictions.json"),dict(manifest=digest(MANIFEST),
          protocol=digest(OUT/"protocol.json"),oracle=oracle,rows=predictions))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("qwen","detect","rank","oracle"))
    args=cli.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    {"qwen":qwen,"detect":detect,"rank":rank,"oracle":lambda:rank(True)}[args.stage]()
