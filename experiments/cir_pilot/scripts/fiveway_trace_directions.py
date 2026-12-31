"""Swap only Qwen's answer-position state between opposite instructions on identical pixels."""
from collections import defaultdict
import statistics

import torch
import transformers
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from fiveway_data import DATA, OUT, ROOT, digest, load, photo_file, write
from trace_physical_verifier import make_inputs
from try_vlm_dev import DIRECT_PROMPT, check_ac_power, digest as prompt_digest, model_signature

DEPTHS=(8,16,24,28)
CONTRASTS=("wrong_side","addition","wrong_noun","both_wrong")


def margin(pair):
    return float(pair[0]-pair[1])


def picked(records, answers, rows, score):
    pairs=[]
    for row in rows:
        q=row["qid"]
        a=answers[q]
        pairs.append(score(records[q][a["gold"]])-score(records[q][a["wrong_side"]]))
    return pairs


def summarize(records, rows, answers):
    scenes=defaultdict(list)
    for r in rows:
        scenes[r["scene"]].append(r)
    result={}
    for source in ("composite","generated"):
        groups=[v for v in scenes.values() if v[0]["source"]==source]
        assert all(len(v)==2 for v in groups)
        readouts=[]
        for depth in range(1,29):
            wins={role:0 for role in CONTRASTS}
            ties={role:0 for role in CONTRASTS}
            both=0
            for scene in groups:
                fixed=[]
                for row in scene:
                    q=row["qid"]
                    a=answers[q]
                    vals={role:records[q][a[role]]["lens"][depth-1] for role in ("gold",*CONTRASTS)}
                    for role in CONTRASTS:
                        wins[role]+=vals["gold"]>vals[role]
                        ties[role]+=vals["gold"]==vals[role]
                    fixed.append(all(vals["gold"]>vals[role] for role in CONTRASTS))
                both+=all(fixed)
            readouts.append(dict(block=depth,wins=wins,ties=ties,both_fiveway=both))
        interventions={}
        for depth in (0,*DEPTHS):
            contrasts=[]
            closer=farther=equal=unchanged_input=both=0
            for scene in groups:
                def score(rec):
                    return rec["swapped"][str(depth)] if depth else rec["native"]
                margins=picked(records,answers,scene,score)
                both+=min(margins)>0
                contrasts.append(sum(margins)/2)
                for r,other in (scene,scene[::-1]):
                    q=r["qid"]
                    for role in ("gold","wrong_side"):
                        name=answers[q][role]
                        base=records[q][name]
                        donor=records[other["qid"]][name]["native"]
                        if donor==base["native"]:
                            unchanged_input+=1
                            continue
                        p=score(base)
                        old_distance=abs(p-base["native"])
                        new_distance=abs(p-donor)
                        closer+=new_distance<old_distance
                        farther+=new_distance>old_distance
                        equal+=new_distance==old_distance
            interventions[str(depth)]=dict(both_two_candidates=both,median_direction_contrast=statistics.median(contrasts),
                      closer_to_donor=closer,closer_to_recipient=farther,equidistant=equal,equal_native_margins=unchanged_input)
        result[source]=dict(families=len(groups),queries=2*len(groups),readouts=readouts,interventions=interventions)
    return result


def load_verifier():
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    config=load(ROOT/"results/固定验证_20261118/macir-heldout/direct/c423d02baa3cd5a3/config.json")
    path=ROOT/"weights/Qwen3-VL-2B-Instruct"
    assert model_signature(path)==config["model"] and transformers.__version__==config["transformers"]
    assert prompt_digest(DIRECT_PROMPT)==config["prompt_sha256"]
    processor=AutoProcessor.from_pretrained(path,local_files_only=True,min_pixels=config["min_pixels"],max_pixels=config["max_pixels"])
    processor.image_processor.size={"longest_edge":config["max_pixels"],"shortest_edge":config["min_pixels"]}
    ids=[processor.tokenizer.encode(s,add_special_tokens=False) for s in ("Yes","No")]
    assert ids==[[config["direct_choice_tokens"][k]] for k in ("Yes","No")]
    ids=[i[0] for i in ids]
    model=Qwen3VLForConditionalGeneration.from_pretrained(path,torch_dtype=torch.bfloat16,
                        attn_implementation="sdpa",local_files_only=True).eval().cuda()
    lang=model.model.language_model
    assert len(lang.layers)==28
    return processor,model,ids


def native_readout(model,ids,inputs):
    lang=model.model.language_model
    states=[]
    def capture(_mod,_args,output):
        states.append(output[:,-1:].clone())
    handles=[blk.register_forward_hook(capture) for blk in lang.layers]
    try:
        original=model(**inputs,use_cache=False,logits_to_keep=1).logits[0,-1,ids].float().tolist()
    finally:
        for h in handles:
            h.remove()
    assert len(states)==28
    logits=[model.lm_head(lang.norm(state))[0,-1,ids].float().tolist() for state in states]
    assert logits[-1]==original
    return original,[margin(z) for z in logits],{k:states[k-1] for k in DEPTHS}


def swap_margin(model,ids,inputs,depth,donor):
    def replace(_mod,_args,output):
        new=output.clone()
        new[:,-1:]=donor
        return new
    with model.model.language_model.layers[depth-1].register_forward_hook(replace):
        logits=model(**inputs,use_cache=False,logits_to_keep=1).logits[0,-1,ids].float().tolist()
    return margin(logits)


@torch.inference_mode()
def main():
    processor,model,ids=load_verifier()
    manifest=load(DATA/"queries.json")
    rows=[r for r in manifest if r["source"] in ("generated","composite")]
    answers=load(DATA/"answers.json")
    previous=load(OUT/"qwen.json")
    assert previous["manifest_sha256"]==digest(DATA/"queries.json")
    direct={z["query_id"]:z for z in previous["rows"]}
    scenes=defaultdict(list)
    for r in rows:
        scenes[r["scene"]].append(r)
    records={r["qid"]:{} for r in rows}
    token_length_changes=[]
    for i,(sid,group) in enumerate(scenes.items()):
        r0,r1=group
        assert r0["reference"]==r1["reference"] and r0["candidates"]==r1["candidates"]
        spatial=[answers[r0["qid"]][k] for k in ("gold","wrong_side")]
        for j,name in enumerate(r0["candidates"]):
            inputs=[]
            stored=[]
            for row in group:
                check_ac_power()
                q=row["qid"]
                inp=make_inputs(processor,row,photo_file(name).parent,name)
                original,lens,depth_states=native_readout(model,ids,inp)
                assert original==[direct[q]["yes_logits"][j],direct[q]["no_logits"][j]]
                stored.append(depth_states)
                inputs.append(inp)
                records[q][name]=dict(native=margin(original),lens=lens,swapped={})
            assert torch.equal(inputs[0]["image_grid_thw"],inputs[1]["image_grid_thw"])
            assert torch.equal(inputs[0]["pixel_values"],inputs[1]["pixel_values"])
            assert int(inputs[0]["input_ids"][0,-1])==int(inputs[1]["input_ids"][0,-1])
            token_length_changes.append(inputs[1]["input_ids"].shape[-1]-inputs[0]["input_ids"].shape[-1])
            if name not in spatial:
                continue
            for direction,row in enumerate(group):
                q=row["qid"]
                other=group[1-direction]["qid"]
                for depth in DEPTHS:
                    swapped=swap_margin(model,ids,inputs[direction],depth,stored[1-direction][depth])
                    records[q][name]["swapped"][str(depth)]=swapped
                    if depth==28:
                        assert swapped==records[other][name]["native"]
        if (i+1)%4==0:
            print("Traced controlled families",i+1,"/",len(scenes),flush=True)
    write(OUT/"direction_states.json",dict(manifest=previous["manifest_sha256"],
          protocol=digest(OUT/"层间交换设计.json"),identical_pixel_pairs=len(token_length_changes),
          unequal_prompt_length_pairs=sum(n!=0 for n in token_length_changes),raw=records,groups=summarize(records,rows,answers)))


if __name__=="__main__":
    main()
