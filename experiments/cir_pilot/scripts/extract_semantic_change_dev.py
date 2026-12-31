"""Shared CLIP image/text features for fixed-pool local semantic change experiments."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

from change_overlay import OVERLAY_SPEC, prepare_overlay
from run_pilot import ROOT, check_ac_power


DEST = ROOT / "results/语义变化_20261123"
MODEL = ROOT / "weights/clip-vit-large-patch14"
DATA = ROOT / "data/MACIR_dataset/images"
SOURCES = {
    "dev": ROOT/"results/development/lincir_rankings.json",
    "holdout": ROOT/"results/固定验证_20261118/baselines/macir_heldout/lincir_rankings.json",
}
LENGTH = {"dev":292,"holdout":1621}
BATCH_PAIRS = 12


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    temp.replace(path)


def save_npz(path, **kwargs):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez(f, **kwargs)
    temp.replace(path)


def plan():
    DEST.mkdir(parents=True,exist_ok=True)
    spec = {"splits":{name:{"n":LENGTH[name],"sha256":sha(p)} for name,p in SOURCES.items()},
            "run_both_regardless_of_result":True,
            "pool":"Original frozen top ten in original LinCIR order, no injection or labels in feature generation.",
            "mask":OVERLAY_SPEC,
            "box":"Square of max(1, floor(0.45 * min(work width,height)+0.5)) working pixels. Maximize sum of alpha by integral image over every fitting contiguous window. Break ties by smallest squared distance of window center to frame center, then increasing y, x. Includes all-zero center fallback.",
            "crop":"Use the winning normalized box (half-open edges, [x0,y0,x1,y1]) on both original RGB JPEGs. Bicubic resample each same normalized window to a 224x224 square, then same CLIPImageProcessor as the frozen whole-image gallery.",
            "features":"openai/clip-vit-large-patch14 fp16 GPU image projection; convert to float32 and L2 normalize. Global features from original gallery file, normalized the same way. Text uses same CLIP tokenizer, max_length=77, fp16 projection then float32 L2.",
            "cache_key": read(ROOT/"results/development/run.json")["cache_key"],
            "model_sha256":read(ROOT/"results/development/run.json")["config"]["weight_sha256"],
            "overlay_sha256":sha(Path(__file__).with_name("change_overlay.py"))}
    path=DEST/"clip_extraction_plan.json"
    if path.exists():
        assert read(path)==spec,"Existing feature plan differs"
    else:
        save_json(path,spec)
    return spec


def strongest_box(mask):
    alpha=np.asarray(mask,dtype=np.int32)
    h,w=alpha.shape
    side=max(1,int(np.floor(0.45*min(h,w)+0.5)))
    integral=np.pad(alpha,((1,0),(1,0))).cumsum(axis=0,dtype=np.int32).cumsum(axis=1,dtype=np.int32)
    scores=integral[side:,side:]-integral[:-side,side:]-integral[side:,:-side]+integral[:-side,:-side]
    ys,xs=np.nonzero(scores==scores.max())
    winner=int(np.argmin((2*xs+side-w)**2+(2*ys+side-h)**2))
    x,y=int(xs[winner]),int(ys[winner])
    return (x/w,y/h,(x+side)/w,(y+side)/h)


def crop_pair(names):
    with Image.open(DATA/names[0]) as a, Image.open(DATA/names[1]) as b:
        ref,cand=a.convert("RGB"),b.convert("RGB")
    mask,_=prepare_overlay(ref,cand)
    box=strongest_box(mask)
    def thumb(image):
        normalized=[p * image.size[i%2] for i,p in enumerate(box)]
        return image.resize((224,224),Image.Resampling.BICUBIC,box=normalized)
    return box, thumb(ref), thumb(cand)


@torch.inference_mode()
def encode_split(split, model, processor, spec):
    check_ac_power()
    started=time.perf_counter()
    rows=read(SOURCES[split])
    expected=set(read(ROOT/"results/frozen_split.json")["development_ids" if split=="dev" else "heldout_ids"])
    assert len(rows)==LENGTH[split] and {q["query_id"] for q in rows}==expected
    candidates=[[s["image"] for s in q["top100"][:10]] for q in rows]
    refs=[q["reference_image"] for q in rows]
    assert all(len(set(head))==10 for head in candidates)
    suffix="" if split=="dev" else "_holdout"
    dest=DEST/f"embeddings{suffix}.npz"
    index=DEST/f"embeddings{suffix}_index.json"
    plan_sha=sha(DEST/"clip_extraction_plan.json")
    if dest.exists() and index.exists():
        idx=read(index)
        assert idx["plan_sha256"]==plan_sha and idx["features_sha256"]==sha(dest) and idx["candidates"]==candidates
        with np.load(dest) as features:
            assert all(features[k].shape==(len(rows),10,768) for k in ("full_ref","full_candidate","local_ref","local_candidate"))
        print("REUSED",split,len(rows),flush=True)
        return
    pairs=list(dict.fromkeys((ref,n) for ref,head in zip(refs,candidates) for n in head))
    pair_index={p:i for i,p in enumerate(pairs)}
    flat_index=np.array([[pair_index[ref,n] for n in head] for ref,head in zip(refs,candidates)])
    cached=torch.load(ROOT/"cache"/spec["cache_key"]/"features.pt",map_location="cpu",weights_only=True)
    names={name:i for i,name in enumerate(cached["names"])}
    full=F.normalize(cached["features"].float(),dim=-1).numpy()
    full_ref=full[np.array([[names[r]]*10 for r in refs])]
    full_candidate=full[np.array([[names[n] for n in head] for head in candidates])]
    chunks=ROOT/"cache"/f"semantic_crop_{plan_sha[:12]}_{split}"
    chunks.mkdir(parents=True,exist_ok=True)
    packed=np.empty((len(pairs),2,768),dtype=np.float32)
    boxes=np.empty((len(pairs),4), dtype=np.float64)
    tasks=[]
    for start in range(0,len(pairs),BATCH_PAIRS):
        end=min(len(pairs),start+BATCH_PAIRS)
        checkpoint=chunks/f"{start:05d}.npz"
        if checkpoint.exists():
            with np.load(checkpoint) as block:
                assert np.array_equal(block["names"],np.asarray(pairs[start:end]))
                packed[start:end]=block["features"]
                boxes[start:end]=block["boxes"]
        else:
            tasks.append((start,end,checkpoint))
    def read_batch(executor,start,end):
        return [executor.submit(crop_pair,p) for p in pairs[start:end]]
    torch.cuda.reset_peak_memory_stats()
    with ThreadPoolExecutor(max_workers=3) as executor:
        pending=deque()
        for item in tasks[:2]:
            pending.append(read_batch(executor,*item[:2]))
        for ix,(start,end,checkpoint) in enumerate(tasks):
            loaded=[f.result() for f in pending.popleft()]
            if ix+2<len(tasks):
                item=tasks[ix+2]
                pending.append(read_batch(executor,*item[:2]))
            tiles=[im for _,a,b in loaded for im in (a,b)]
            check_ac_power()
            pixels=processor(images=tiles,return_tensors="pt").pixel_values.to("cuda",dtype=torch.float16)
            y=model.get_image_features(pixel_values=pixels)
            features=F.normalize(y.float(),dim=-1).cpu().numpy().reshape(-1,2,768)
            assert np.isfinite(features).all()
            packed[start:end]=features
            boxes[start:end]=np.array([b for b,_,_ in loaded])
            save_npz(checkpoint,names=np.asarray(pairs[start:end]),boxes=boxes[start:end],features=features)
            if (ix+1)%20==0 or ix+1==len(tasks):
                print("PROGRESS",split,end,len(pairs),round(time.perf_counter()-started,1),flush=True)
    arrays={"full_ref":full_ref,"full_candidate":full_candidate,
            "local_ref":packed[flat_index,0],"local_candidate":packed[flat_index,1]}
    for v in arrays.values():
        assert v.shape==(len(rows),10,768) and np.isfinite(v).all() and np.allclose(np.linalg.norm(v,axis=-1),1,atol=1e-5)
    save_npz(dest,**arrays)
    save_json(index,{"split":split,"plan_sha256":plan_sha,"features_sha256":sha(dest),"query_ids":[q["query_id"] for q in rows],
                     "references":refs,"candidates":candidates,"boxes_xyxy_norm":boxes[flat_index].tolist(),
                     "unique_reference_candidate_pairs":len(pairs),"local_image_encodings":2*len(pairs),
                     "wall_seconds":time.perf_counter()-started,"peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20})
    print("DONE",index,len(pairs),flush=True)


@torch.inference_mode()
def encode_text(split,model,tokenizer):
    src=DEST/f"text_prompts_{split}.json"
    prompts=read(src)
    assert isinstance(prompts,list) and prompts and len(prompts)==len(set(prompts)) and all(isinstance(s,str) and s for s in prompts)
    chunks=[]
    for i in range(0,len(prompts),32):
        check_ac_power()
        batch=tokenizer(prompts[i:i+32],padding="max_length",max_length=77,truncation=True,return_tensors="pt")
        z=model.get_text_features(input_ids=batch.input_ids.cuda(), attention_mask=batch.attention_mask.cuda())
        chunks.append(F.normalize(z.float(),dim=-1).cpu().numpy())
    z=np.concatenate(chunks)
    assert z.shape==(len(prompts),768) and np.isfinite(z).all() and np.allclose(np.linalg.norm(z,axis=-1),1,atol=1e-5)
    save_npz(DEST/f"text_{split}.npz",prompts=np.asarray(prompts),features=z)
    print("TEXT",split,len(prompts),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--split",choices=["dev","holdout"],nargs="+",default=["dev","holdout"])
    parser.add_argument("--text-only",action="store_true")
    args=parser.parse_args()
    spec=plan()
    check_ac_power()
    assert torch.cuda.is_available()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=CLIPModel.from_pretrained(MODEL,local_files_only=True,torch_dtype=torch.float16).eval().to("cuda")
    assert model.config.projection_dim==768 and model.config.vision_config.hidden_act=="quick_gelu"
    processor=CLIPImageProcessor.from_pretrained(MODEL,local_files_only=True)
    tokenizer=CLIPTokenizer.from_pretrained(MODEL,local_files_only=True)
    for split in args.split:
        if not args.text_only:
            encode_split(split,model,processor,spec)
        if args.text_only or (DEST/f"text_prompts_{split}.json").exists():
            encode_text(split,model,tokenizer)
