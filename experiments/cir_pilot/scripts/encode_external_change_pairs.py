"""Fixed two-candidate external encoding from a supplied independently ordered manifest."""
import argparse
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

from try_vlm_dev import ROOT, DIRECT_PROMPT, check_ac_power, digest, dump, make_prompt, model_signature


DEST=ROOT/"results/语义变化_20261123"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def load_manifest(path):
    data=read(path)
    rows=data["rows"] if isinstance(data,dict) else data
    assert len(rows)==len({q["query_id"] for q in rows})==200
    result=[]
    for q in rows:
        ref=q["reference_path"];candidates=q["candidate_paths"]
        assert len(candidates)==len(set(candidates))==2
        files=[(path.parent/Path(v)).resolve() for v in [ref,*candidates]]
        assert all(p.is_file() for p in files)
        result.append({"qid":q["query_id"],"instruction":q["relative_caption"],"reference":ref,
                       "candidates":candidates,"paths":files})
    return result


@torch.inference_mode()
def clip(rows, manifest):
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer
    from extract_semantic_change_dev import MODEL, crop_pair, encode_text, save_npz
    from score_directional_change import centroid
    from score_change_operation import edge_change

    start=time.perf_counter()
    model=CLIPModel.from_pretrained(MODEL,local_files_only=True,torch_dtype=torch.float16).eval().to("cuda")
    processor=CLIPImageProcessor.from_pretrained(MODEL,local_files_only=True)
    def encode(tiles):
        check_ac_power()
        pixels=processor(images=tiles,return_tensors="pt").pixel_values.to("cuda",dtype=torch.float16)
        return F.normalize(model.get_image_features(pixel_values=pixels).float(),dim=-1).cpu().numpy()
    names=sorted({p for r in rows for p in r["paths"]})
    full={}
    for i in range(0,len(names),20):
        group=names[i:i+20]
        full.update(zip(group,encode([rgb(n) for n in group])))
    unique_pairs=list(dict.fromkeys((r["paths"][0], c) for r in rows for c in r["paths"][1:]))
    local,boxes,xy,edges={},{},{},{}
    for i in range(0,len(unique_pairs),12):
        group=unique_pairs[i:i+12]
        batch=[crop_pair(names) for names in group]
        features=encode([im for _,a,b in batch for im in (a,b)]).reshape(-1,2,768)
        for names,(_,a,b),vecs in zip(group,batch,features):
            a.close(); b.close()
            xy[names]=centroid(*names)
            edges[names]=edge_change(*names)
            local[names]=vecs
        boxes.update(zip(group,[s[0] for s in batch]))
    arrays={k:[] for k in ("full_ref","full_candidate","local_ref","local_candidate")}
    crop_boxes=[]; coordinates=[]; strengths=[]
    for row in rows:
        ref,*cands=row["paths"]
        pairs=[(ref,c) for c in cands]
        arrays["full_ref"].append([full[ref]]*len(cands))
        arrays["full_candidate"].append([full[c] for c in cands])
        arrays["local_ref"].append([local[p][0] for p in pairs])
        arrays["local_candidate"].append([local[p][1] for p in pairs])
        crop_boxes.append([boxes[p] for p in pairs])
        coordinates.append([xy[p] for p in pairs])
        strengths.append([edges[p] for p in pairs])
    arrays={k:np.array(v) for k,v in arrays.items()}
    for v in arrays.values():
        assert v.shape==(200,2,768) and np.isfinite(v).all() and np.allclose(np.linalg.norm(v,axis=-1),1,atol=1e-5)
    dest=DEST/"embeddings_fisd.npz"
    save_npz(dest,**arrays)
    save_npz(DEST/"fisd_change_signals.npz",centroid_xy=np.array(coordinates),edge=np.array(strengths))
    dump(DEST/"embeddings_fisd_index.json",
         {"split":"fisd","manifest_sha256":sha(manifest),"plan_sha256":sha(DEST/"clip_extraction_plan.json"),
          "features_sha256":sha(dest),"query_ids":[r["qid"] for r in rows],"references":[r["reference"] for r in rows],
          "candidates":[r["candidates"] for r in rows],"boxes_xyxy_norm":crop_boxes,"unique_reference_candidate_pairs":len(unique_pairs),
          "wall_seconds":time.perf_counter()-start})
    encode_text("fisd",model,CLIPTokenizer.from_pretrained(MODEL,local_files_only=True))
    print("COMPLETED external CLIP",len(rows),len(unique_pairs),flush=True)


@torch.inference_mode()
def score_direct_pairs(rows, manifest, folder, output_path):
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    start=time.perf_counter()
    model_path=ROOT/"weights/Qwen3-VL-2B-Instruct"
    prior=read(ROOT/"results/固定验证_20261118/macir-heldout/direct/c423d02baa3cd5a3/config.json")
    assert model_signature(model_path)==prior["model"] and transformers.__version__==prior["transformers"]
    assert prior["dtype"]=="bfloat16" and prior["attention"]=="sdpa" and prior["prompt_sha256"]==digest(DIRECT_PROMPT)
    processor=AutoProcessor.from_pretrained(model_path,local_files_only=True,min_pixels=prior["min_pixels"],max_pixels=prior["max_pixels"])
    processor.image_processor.size={"longest_edge":prior["max_pixels"],"shortest_edge":prior["min_pixels"]}
    encoded=[processor.tokenizer.encode(s,add_special_tokens=False) for s in ("Yes","No")]
    assert encoded==[[prior["direct_choice_tokens"]["Yes"]],[prior["direct_choice_tokens"]["No"]]]
    ids=[v[0] for v in encoded]
    model=Qwen3VLForConditionalGeneration.from_pretrained(model_path,torch_dtype=torch.bfloat16,
                              attn_implementation="sdpa",local_files_only=True).eval().to("cuda")
    sha_manifest=sha(manifest)
    hashes={p:sha(p) for p in {p for r in rows for p in r["paths"]}}
    outputs=[]
    for i,row in enumerate(rows):
        ref,*cands=row["paths"]
        prompt=make_prompt("direct",row["instruction"],None)
        rendered=processor.apply_chat_template([{"role":"user","content":[{"type":"image"},{"type":"image"},{"type":"text","text":prompt}]}],
                                               tokenize=False,add_generation_prompt=True)
        records=[]
        for j,c in enumerate(cands):
            key=digest(["c423d02baa3cd5a3",row["qid"],prompt,hashes[ref],hashes[c]])
            dest=folder/f"{i:03}_{j}.json"
            if dest.exists():
                rec=read(dest)
                assert rec["key"]==key and rec["status"]=="ok"
            else:
                check_ac_power()
                inputs=processor(text=[rendered],images=[rgb(ref),rgb(c)],padding=True,return_tensors="pt").to("cuda")
                logits=model(**inputs,logits_to_keep=1,use_cache=False).logits[0,-1,ids].float()
                assert bool(torch.isfinite(logits).all())
                y,n=logits.tolist()
                rec={"query_id":row["qid"],"reference":row["reference"],"candidate":row["candidates"][j],
                     "key":key,"status":"ok","yes_logit":y,"no_logit":n,"margin":y-n,
                     "conditional_yes_probability":float(logits.softmax(dim=-1)[0]),
                     "image_grid_thw":inputs["image_grid_thw"].cpu().tolist(),"input_tokens":int(inputs["input_ids"].shape[1])}
                dump(dest,rec)
            records.append(rec)
        outputs.append({"query_id":row["qid"],"reference":row["reference"],"candidates":row["candidates"],
                        "margins":[r["margin"] for r in records],"yes_logits":[r["yes_logit"] for r in records],
                        "no_logits":[r["no_logit"] for r in records]})
        if (i+1)%25==0:
            print("PROGRESS external Qwen",i+1,len(rows),round(time.perf_counter()-start,1),flush=True)
    assert len(outputs)==len(rows)
    dump(output_path,{"rows":outputs,"new_or_reused_scores":sum(len(r["margins"]) for r in outputs),"manifest_sha256":sha_manifest,
                                "original_config_hash":"c423d02baa3cd5a3","wall_seconds":time.perf_counter()-start})


def qwen(rows, manifest):
    assert len(rows)==200 and all(len(r["candidates"])==2 for r in rows)
    score_direct_pairs(rows, manifest, DEST/"fisd_qwen_records", DEST/"qwen_fisd.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",required=True,type=Path)
    parser.add_argument("--mode",choices=("clip","qwen"),required=True)
    args=parser.parse_args()
    rows=load_manifest(args.manifest)
    check_ac_power()
    torch.set_num_threads(3)
    torch.manual_seed(20261118)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if args.mode=="clip":
        clip(rows,args.manifest)
    else:
        qwen(rows,args.manifest)
