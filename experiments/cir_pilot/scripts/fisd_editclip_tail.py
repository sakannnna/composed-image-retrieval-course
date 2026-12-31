"""Compute blind FISD paired rows 141--200 on a second four-thread CPU worker."""
import time
from pathlib import Path
from fisd_editclip_control import BLIND, BATCH, OUT, WEIGHTS, PROCESSOR, WEIGHT_SHA, prepare, read, save, sha


def run():
    import torch
    from PIL import Image
    from torch.nn.functional import normalize
    from transformers import CLIPImageProcessor,CLIPModel,CLIPTokenizerFast

    prepare()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assert sha(WEIGHTS/"model.safetensors")==WEIGHT_SHA
    model,info=CLIPModel.from_pretrained(WEIGHTS,local_files_only=True,output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"]
    model=model.cpu().eval()
    assert model.dtype==torch.float32 and model.vision_model.embeddings.patch_embedding.weight.shape[1]==6
    tok=CLIPTokenizerFast.from_pretrained(PROCESSOR,local_files_only=True)
    processor=CLIPImageProcessor.from_pretrained(PROCESSOR,local_files_only=True)
    rows=read(OUT/"fisd_blind_manifest.json")["rows"]
    assert [r["query_id"] for r in rows]==list(range(1,201)) and BATCH==4
    anchor=read(OUT/"editclip_blind_progress.json")["scores"][:BATCH]
    key=sha(OUT/"editclip_plan.json")
    scores=[]
    start=time.perf_counter()
    with torch.inference_mode():
        for offset in (0,*range(140,200,BATCH)):
            block=rows[offset:offset+BATCH]
            images=[]
            for q in block:
                for filename in (q["reference_path"],*q["candidate_paths"]):
                    with Image.open(filename) as image:
                        images.append(image.convert("RGB"))
            rgb=processor(images=images,return_tensors="pt")["pixel_values"].reshape(BATCH,3,3,224,224)
            pairs=torch.cat((rgb[:,0:1].expand(-1,2,-1,-1,-1),rgb[:,1:]),dim=2).reshape(2*BATCH,6,224,224)
            captions=tok([r["relative_caption"] for r in block],padding=True,truncation=False,return_tensors="pt")
            v=normalize(model.get_image_features(pixel_values=pairs),dim=-1).reshape(BATCH,2,-1)
            t=normalize(model.get_text_features(**captions),dim=-1)
            cosine=(v*t[:,None,:]).sum(-1)
            assert torch.isfinite(cosine).all()
            batch_rows=[{"query_id":r["query_id"],"candidate_paths":r["candidate_paths"],"cosine":s} for r,s in zip(block,cosine.tolist())]
            if offset==0:
                assert batch_rows==anchor, "Independent worker's four anchor queries differ"
                print("4 blind anchors match bit-for-bit",flush=True)
                continue
            scores.extend(batch_rows)
            if len(scores)%20==0:
                save(OUT/"editclip_blind_tail.json",{"plan_sha256":key,"weight_sha256":WEIGHT_SHA,
                    "worker_code_sha256":sha(Path(__file__)),"matching_shared_anchor_ids":[r["query_id"] for r in anchor],
                    "inference_seconds":time.perf_counter()-start,"scores":scores})
                print("tail",len(scores),"/ 60",flush=True)


def merge():
    head=read(OUT/"editclip_blind_progress.json");tail=read(OUT/"editclip_blind_tail.json")
    assert head["plan_sha256"]==tail["plan_sha256"]==sha(OUT/"editclip_plan.json")
    assert head["weight_sha256"]==tail["weight_sha256"]==WEIGHT_SHA
    assert tail["matching_shared_anchor_ids"]==[1,2,3,4] and len(tail["scores"])==60
    assert len(head["scores"])>=140
    for a,b in zip(head["scores"][140:],tail["scores"]):
        assert a==b
    combined=head["scores"][:140]+tail["scores"]
    manifest=read(OUT/"fisd_blind_manifest.json")["rows"]
    assert [r["query_id"] for r in combined]==list(range(1,201))==[r["query_id"] for r in manifest]
    assert [r["candidate_paths"] for r in combined]==[r["candidate_paths"] for r in manifest]
    s={"plan_sha256":head["plan_sha256"],"weight_sha256":WEIGHT_SHA,"scores":combined,
       "inference_seconds":head["inference_seconds"]+tail["inference_seconds"],
       "time_scope":"Summed wall time of two concurrent four-thread CPU workers, including overlap for audit. Not end-to-end elapsed time.",
       "head_queries_computed":len(head["scores"]),"tail_queries":60,"independent_anchor_match":True}
    if BLIND.exists():
        assert read(BLIND)["scores"]==combined
    else:
        save(BLIND,s)


if __name__=="__main__":
    import sys
    {"infer":run,"merge":merge}[sys.argv[1]]()
