"""Same pixels, opposite requested operations and an explicit end-state quantity control."""
import statistics

import torch

from fiveway_data import DATA, OUT, article, digest, load, photo_file, write
from fiveway_trace_directions import DEPTHS, load_verifier, margin, native_readout, swap_margin
from trace_physical_verifier import make_inputs
from try_vlm_dev import check_ac_power

DESIGN=OUT/"操作词与数量对照设计.json"
VERBS=("verb_replace","verb_add")
NUMBERS=("number_one","number_two")
STATES=("replace0","replace1","add")


def compare(scenes,forms,read_score):
    replace_wins=add_wins=replace_ties=add_ties=both=0
    crossed=[]
    for scene in scenes:
        scores=scene["scores"]
        first,second=forms
        remove=[read_score(scores[first][s])-read_score(scores[first]["add"]) for s in STATES[:2]]
        add=[read_score(scores[second]["add"])-read_score(scores[second][s]) for s in STATES[:2]]
        replace_wins+=sum(v>0 for v in remove)
        add_wins+=sum(v>0 for v in add)
        replace_ties+=sum(v==0 for v in remove)
        add_ties+=sum(v==0 for v in add)
        both+=min(remove+add)>0
        crossed.append(sum(remove+add)/4)
    return dict(families=len(scenes),comparisons_per_instruction=2*len(scenes),
                replace_wins=replace_wins,addition_wins=add_wins,replace_ties=replace_ties,addition_ties=add_ties,
                both_operations_both_replacements=both,median_crossed_contrast=statistics.median(crossed))


def summarize(records):
    out={}
    for source in ("composite","generated"):
        group=[p for p in records.values() if p["source"]==source]
        vals={k:compare(group,forms,lambda r:r["native"]) for k,forms in (("verb",VERBS),("number",NUMBERS))}
        vals["verb_layers"]=[compare(group,VERBS,lambda r,i=i:r["lens"][i]) for i in range(28)]
        vals["verb_swaps"]={}
        for depth in DEPTHS:
            k=str(depth)
            result=compare(group,VERBS,lambda r:r["swapped"][k])
            nearer=farther=tied=same=0
            for p in group:
                for own,other in (VERBS,VERBS[::-1]):
                    for s in STATES:
                        r=p["scores"][own][s]
                        o=p["scores"][other][s]["native"]
                        if r["native"]==o:
                            same+=1
                            continue
                        a,b=abs(r["swapped"][k]-r["native"]),abs(r["swapped"][k]-o)
                        nearer+=b<a
                        farther+=a<b
                        tied+=a==b
            result.update(closer_to_donor=nearer,closer_to_recipient=farther,equidistant=tied,equal_native_margins=same)
            vals["verb_swaps"][k]=result
        assert vals["verb_layers"][-1]==vals["verb"]
        out[source]=vals
    return out


@torch.inference_mode()
def main():
    templates=load(DESIGN)["language"]
    cohorts=load(DATA/"evaluation_cohorts.json")
    plans=[p for name in ("generated","composite") for p in load(DATA/f"{name}_pool.json") if p["scene"] in cohorts[name]]
    processor,model,ids=load_verifier()
    records={}
    for i,p in enumerate(plans):
        old=p["old"]
        plural={"toothbrush":"toothbrushes","sandwich":"sandwiches"}.get(old,old+"s")
        instructions={k:t.format(old=old,old_plural=plural,new=p["new"],article_new=article(p["new"])) for k,t in templates.items()}
        scores={k:{} for k in templates}
        rec=dict(source=p["source"],instructions=instructions,reference=p["frames"]["ref0"],
                 candidates={s:p["frames"][s] for s in STATES},scores=scores,verb_token_length_difference={})
        for state in STATES:
            check_ac_power()
            name=p["frames"][state]
            inputs={}
            hidden={}
            for k,text in instructions.items():
                inp=make_inputs(processor,dict(instruction=text,reference=rec["reference"]),photo_file(name).parent,name)
                if k in VERBS:
                    original,lens,hidden[k]=native_readout(model,ids,inp)
                    scores[k][state]=dict(native=margin(original),lens=lens,swapped={})
                    inputs[k]=inp
                else:
                    logits=model(**inp,use_cache=False,logits_to_keep=1).logits[0,-1,ids].float().tolist()
                    scores[k][state]=dict(native=margin(logits))
            first,second=[inputs[k] for k in VERBS]
            assert torch.equal(first["pixel_values"],second["pixel_values"]) and torch.equal(first["image_grid_thw"],second["image_grid_thw"])
            assert int(first["input_ids"][0,-1])==int(second["input_ids"][0,-1])
            rec["verb_token_length_difference"][state]=second["input_ids"].shape[-1]-first["input_ids"].shape[-1]
            for own,other in (VERBS,VERBS[::-1]):
                for d in DEPTHS:
                    swapped=swap_margin(model,ids,inputs[own],d,hidden[other][d])
                    scores[own][state]["swapped"][str(d)]=swapped
                    if d==28:
                        assert swapped==scores[other][state]["native"]
        records[p["scene"]]=rec
        if (i+1)%4==0:
            print("Operation / count scenes",i+1,"/",len(plans),flush=True)
    write(OUT/"operation_states.json",dict(protocol=digest(DESIGN),manifest=digest(DATA/"queries.json"),
          native_inputs=12*len(plans),actual_swaps=6*len(DEPTHS)*len(plans),raw=records,groups=summarize(records)))


if __name__=="__main__":
    main()
