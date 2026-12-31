"""Verify which of two instances was replaced, on a frozen retrieval shortlist."""
import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import re

os.environ.setdefault("HF_HUB_OFFLINE","1")
os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

from change_overlay import prepare_overlay
from external_semantic_change import previous_terms
from extract_semantic_change_dev import MODEL, strongest_box
from instance_edit_data import DATA, MANIFEST, OUT, ROOT, load, write
from prepare_semantic_change import LINK, OUT as SEM, parse, prompt
from region_choice import IMAGE_DIR, OUT as PREVIOUS, index_file
from run_pilot import check_ac_power

SIDES = {"left":(0,0,.5,1),"right":(.5,0,1,1),"top":(0,0,1,.5),"bottom":(0,.5,1,1)}
OPPOSITE = {"left":"right","right":"left","top":"bottom","bottom":"top"}
ALIASES = {"leftmost":"left","rightmost":"right","upper":"top","uppermost":"top","topmost":"top",
           "lower":"bottom","lowermost":"bottom","bottommost":"bottom"}
REGIONS = [tuple(round(float(v),5) for v in (x,y,x+s,y+s)) for s in (.28,.48)
           for y in np.linspace(0,1-s,6) for x in np.linspace(0,1-s,6)]


def source_side(caption):
    head, _, rest = " ".join(caption.casefold().strip().split()).partition(" ")
    if head not in LINK:
        return None
    parts = rest.rsplit(" "+LINK[head]+" ",1)
    if len(parts)!=2:
        return None
    old = re.sub(r"\bright (next to|beside|in front of|behind)\b",r"\1",parts[0])
    directions = {ALIASES.get(w,w) for w in re.findall(r"[a-z]+",old) if w in SIDES or w in ALIASES}
    return directions.pop() if len(directions)==1 else None


def read_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")


class VisualEncoder:
    def __init__(self):
        check_ac_power()
        self.model = CLIPModel.from_pretrained(MODEL, torch_dtype=torch.float16, local_files_only=True).eval().cuda()
        self.processor = CLIPImageProcessor.from_pretrained(MODEL,local_files_only=True)
        self.tokenizer = CLIPTokenizer.from_pretrained(MODEL,local_files_only=True)
        self.cache = {}

    @torch.inference_mode()
    def _image_batch(self, keys, images):
        check_ac_power()
        pixels = self.processor(images=images, return_tensors="pt").pixel_values.cuda().half()
        vec = F.normalize(self.model.get_image_features(pixel_values=pixels).float(),dim=-1).cpu().numpy()
        assert np.isfinite(vec).all()
        self.cache.update(zip(keys,vec,strict=True))

    def prepare(self,keys):
        pending = defaultdict(set)
        for path,box in keys:
            if (path,box) not in self.cache:
                pending[path].add(box)
        keys,images=[],[]
        for path in sorted(pending):
            full = read_rgb(path)
            for box in sorted(pending[path],key=lambda b: () if b is None else b):
                if box is None:
                    crop=full
                else:
                    w,h=full.size
                    crop=full.resize((224,224),Image.Resampling.BICUBIC,box=tuple(v*(w if i%2==0 else h) for i,v in enumerate(box)))
                keys.append((path,box))
                images.append(crop)
                if len(images)==24:
                    self._image_batch(keys,images)
                    keys,images=[],[]
        if images:
            self._image_batch(keys,images)

    @torch.inference_mode()
    def text(self,words):
        names=sorted(set(words))
        toks=self.tokenizer(names,padding="max_length",max_length=77,truncation=True,return_tensors="pt").to("cuda")
        features=F.normalize(self.model.get_text_features(**toks).float(),dim=-1).cpu().numpy()
        return dict(zip(names,features,strict=True))


def allowed_pairs(axis):
    # Distinct regions, ordered along the axis mentioned in the instruction.
    idx=0 if axis=="horizontal" else 1
    boxes=np.asarray(REGIONS)
    centres=(boxes[:,:2]+boxes[:,2:])/2
    sides=boxes[:,2:]-boxes[:,:2]
    extent=np.maximum(np.minimum(boxes[:,None,2:],boxes[None,:,2:])-np.maximum(boxes[:,None,:2],boxes[None,:,:2]),0)
    inter=extent.prod(-1)
    area=sides.prod(-1)
    iou=inter/(area[:,None]+area[None,:]-inter)
    gap=centres[None,:,idx]-centres[:,None,idx]
    return (gap>=.36*(sides[None,:,idx]+sides[:,None,idx])) & (iou<=.20)


VALID_PAIRS = {axis:allowed_pairs(axis) for axis in ("horizontal","vertical")}


def role_row(qid,caption,ref,candidates,to_path):
    op,old,new=parse(caption)
    return dict(qid=qid,instruction=caption,reference=ref,candidates=candidates,paths=[to_path(x) for x in [ref,*candidates]],
                old=prompt(old),new=prompt(new),eligible=bool(op=="replace" and old and new),side=source_side(caption))


def input_rows(split):
    if split=="new":
        return [role_row(q["qid"],q["instruction"],q["reference"],q["candidates"],lambda x:DATA/"images"/x) for q in load(MANIFEST)]
    idx=load(index_file(split))
    roles=load(SEM/f"parsed_{split}.json")
    rows=[]
    for q,ref,cs,role in zip(idx["query_ids"],idx["references"],idx["candidates"],roles,strict=True):
        row=role_row(q,role["instruction"],ref,cs,Path if split=="fisd" else lambda x:IMAGE_DIR/x)
        assert (q,row["old"],row["new"])==(role["qid"],role["old"],role["new"])
        rows.append(row)
    return rows


def source_boxes(encoder, rows, texts):
    targeted=[r for r in rows if r["eligible"] and r["side"]]
    encoder.prepare((ref,box) for ref in {r["paths"][0] for r in targeted} for box in REGIONS)
    assignments={}
    for r in targeted:
        ref=r["paths"][0]
        side=r["side"]
        axis="horizontal" if side in ("left","right") else "vertical"
        em=np.stack([encoder.cache[ref,b] for b in REGIONS])
        old_score=em@texts[r["old"]]
        pair_score=np.where(VALID_PAIRS[axis],old_score[:,None]+old_score[None,:],-np.inf)
        i,j=np.unravel_index(pair_score.argmax(),pair_score.shape)
        before,after=REGIONS[i],REGIONS[j]
        if side in ("right","bottom"):
            before,after=after,before
        assignments[r["qid"]] = (before,after)
    return assignments


def location_terms(encoder, rows, texts):
    boxes=source_boxes(encoder,rows,texts)
    work=[]
    for r in rows:
        if r["qid"] in boxes:
            side=r["side"]
            for b in (*boxes[r["qid"]],SIDES[side],SIDES[OPPOSITE[side]]):
                work.extend((path,b) for path in r["paths"])
    encoder.prepare(work)
    shape=(len(rows),len(rows[0]["candidates"]))
    halves, selected = np.zeros(shape),np.zeros(shape)
    for i,r in enumerate(rows):
        if r["qid"] not in boxes:
            continue
        side=r["side"]
        ref,*cands=r["paths"]
        word=texts[r["new"]]-texts[r["old"]]
        for (b1,b2),dest in ((boxes[r["qid"]],selected),((SIDES[side],SIDES[OPPOSITE[side]]),halves)):
            # Difference of signed changes at the requested and other instance.
            rdiff=encoder.cache[ref,b1]-encoder.cache[ref,b2]
            delta=np.stack([encoder.cache[c,b1]-encoder.cache[c,b2] for c in cands])-rdiff
            dest[i]=2.5*(delta@word)
    return boxes,halves,selected


def new_base(encoder,rows,texts,*,qwen_path=OUT/"qwen_new.json",manifest_path=MANIFEST):
    qrecords=load(qwen_path)
    assert qrecords["manifest_sha256"]==hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    qwen=np.array([r["margins"] for r in qrecords["rows"]])
    for r,record in zip(rows,qrecords["rows"],strict=True):
        assert (r["qid"],r["reference"],r["candidates"])==(record["query_id"],record["reference"],record["candidates"])
    pairs={(r["paths"][0],c) for r in rows for c in r["paths"][1:]}
    windows={}
    for ref,c in pairs:
        mask,_=prepare_overlay(read_rgb(ref),read_rgb(c))
        windows[ref,c]=strongest_box(mask)
    encoder.prepare((path,b) for (ref,c),box in windows.items() for path in (ref,c) for b in (None,box))
    wg,wl=load(SEM/"dev_calibration.json")["weights_global_local"]
    base=qwen.copy()
    whole=np.zeros_like(base)
    for i,r in enumerate(rows):
        word=texts[r["new"]]-texts[r["old"]]
        ref,*cands=r["paths"]
        for j,c in enumerate(cands):
            b=windows[ref,c]
            g=5*float((encoder.cache[c,None]-encoder.cache[ref,None])@word)
            local=5*float((encoder.cache[c,b]-encoder.cache[ref,b])@word)
            whole[i,j]=g
            base[i,j]+=previous_terms(r["instruction"],ref,c)+wg*g+wl*local
    return base,whole,qwen


def archive_base(split,rows):
    with np.load(PREVIOUS/f"scores_{split}.npz",allow_pickle=False) as saved:
        assert saved["qids"].tolist()==[r["qid"] for r in rows]
        base=saved["score_pixel"]
        whole=saved["global_delta"]
    if split!="fisd":
        with np.load(ROOT/"results/答辩补充_20261123"/f"原前十各方法分数_{split}.npz",allow_pickle=False) as orig:
            assert orig["candidates"].tolist()==[r["candidates"] for r in rows]
    return base,whole


def calculate(split,encoder):
    rows=input_rows(split)
    if split=="new":
        texts=encoder.text(r[k] for r in rows for k in ("old","new"))
        base,whole,qwen=new_base(encoder,rows,texts)
    else:
        with np.load(SEM/f"text_{split}.npz",allow_pickle=False) as data:
            texts=dict(zip(data["prompts"].tolist(),data["features"],strict=True))
        base,whole=archive_base(split,rows)
    eligible=np.array([r["eligible"] for r in rows])
    active=np.array([bool(r["side"] and r["eligible"]) for r in rows])
    boxes,half,anchor=location_terms(encoder,rows,texts)
    full=np.where(eligible[:,None],whole,0)
    scores={"strong":base,"global":base+full,"halves":base+np.where(active[:,None],half,full),
            "anchored":base+np.where(active[:,None],anchor,full),"named_only":base+anchor,
            "wrong_side":base+np.where(active[:,None],-anchor,full)}
    if split=="new":
        scores.update(qwen=qwen,word_only=full,half_only=half,anchor_only=anchor)
    assert all(np.isfinite(s).all() for s in scores.values())
    for k in ("global","halves","anchored","named_only","wrong_side"):
        assert np.array_equal(scores[k][~eligible],base[~eligible])
    meta=[]
    for r in rows:
        meta.append({**{k:v for k,v in r.items() if k!="paths"},"boxes":boxes.get(r["qid"])})
    write(OUT/f"predictions_{split}.json",{"rows":meta,"scores":{k:v.tolist() for k,v in scores.items()}})
    print(split,len(rows),"parsed replacements",eligible.sum(),"directional",active.sum(),"feature views cached",len(encoder.cache),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("splits",nargs="+",choices=("new","dev","holdout","fisd"))
    splits=cli.parse_args().splits
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    encoder=VisualEncoder()
    for split in splits:
        calculate(split,encoder)
