"""Attribute text parsing vs visual reasoning in a preselected 32-item FISD diagnostic."""
import argparse
from pathlib import Path
import numpy as np
from prepare_semantic_change import OUT, read, save
from summarize_validation_statistics import paired_interval


# One annotator (Codex), instruction only. None when the old appearance is unspecified.
ROLES = {
    3:("a cake outdoors","people sitting on large flat stone steps outdoors"),
    8:(None,"a pink beverage"), 10:("an outdoor parking spot","an indoor garage"),
    12:(None,"a woman wearing a black shirt"),15:("roast chicken","vegetable stir-fry"),
    17:("a bowling ball","a soccer ball"),38:("copper bowls","silver bowls"),
    41:(None,"a man wearing a red fedora and red suit"),77:(None,"a woman in a traditional library"),
    79:("a man sitting in a rickshaw","a man sitting on a park bench"),
    92:(None,"a man and woman sitting on a garden bench with string lights in the trees"),
    93:(None,"red tree leaves"),94:("a leather bag","a denim bag"),
    97:("a building","a red SUV in a park"),98:("a bee on a red flower","a bee on a purple flower"),
    99:("coffee","juice"),124:("a boy wearing a knit cap","a boy wearing a beret"),
    126:("a flying eagle","a soaring hawk"),131:("Leffe beer","a soft drink"),
    154:("a wooden bench","a picnic table"),156:(None,"a scenic beach at sunset"),
    157:(None,"a man wearing traditional clothing such as a Japanese kimono"),
    158:("a black tiled floor","a white marble tile floor"),159:("green grapes","purple grapes"),
    168:("a male skateboarder","a female skateboarder"),169:("a red panda","a giant panda"),
    171:(None,"a woman wearing a blue shirt"),181:("a towel hanging over a bathroom sink","a bathrobe hanging over a bathroom sink"),
    182:("pizza with ham sausage","pizza with fruit toppings"),183:("a sculpture of a seated lion","a sculpture of a seated tiger"),
    184:(None,"a woman wearing a red top"),195:("a plush cat","a stuffed panda")}


def prepare():
    rows=read(OUT/"parsed_fisd.json")
    idx=np.sort(np.random.default_rng(20261123).choice(200,size=32,replace=False)).tolist()
    assert sorted(ROLES)==[rows[i]["qid"] for i in idx]
    selected=[]
    for i in idx:
        q=rows[i];before,after=ROLES[q["qid"]]
        selected.append({"qid":q["qid"],"instruction":q["instruction"],"before":f"a photo of {before}" if before else None,
                         "after":"a photo of "+after,"parser_before":q["old"],"parser_after":q["new"]})
    p=OUT/"fisd32_text_audit_plan.json"
    plan={"scope":"Uniform 32/200 fixed without viewing benchmark images, scores, positives or negatives. Deliberately normalized by Codex from the instructions alone before running external inference. This is an assisted diagnostic, not the automatic method or a human gold standard.",
          "protocol":"Same crop, model, cosine change, and 10x coefficient, replace only the parsed text roles in these 32. Leave source empty when old appearance is unspecified. No search over prompts.",
          "rows":selected}
    if p.exists():assert read(p)==plan
    else:save(p,plan)
    prompts=sorted({r[k] for r in selected for k in ("before","after","parser_before","parser_after") if r[k]})
    save(OUT/"text_prompts_fisd32.json",prompts)
    return selected


def encode_text():
    import torch
    from transformers import CLIPModel, CLIPTokenizer
    path=OUT.parent.parent/"weights/clip-vit-large-patch14"
    torch.set_num_threads(4)
    model=CLIPModel.from_pretrained(path,local_files_only=True).eval()
    tok=CLIPTokenizer.from_pretrained(path,local_files_only=True)
    prompts=read(OUT/"text_prompts_fisd32.json")
    parts=[]
    with torch.inference_mode():
        for i in range(0,len(prompts),12):
            tokens=tok(prompts[i:i+12],padding=True,truncation=True,max_length=77,return_tensors="pt")
            em=model.text_projection(model.text_model(**tokens).pooler_output)
            parts.append(torch.nn.functional.normalize(em.float(),dim=-1).numpy())
    np.savez(OUT/"text_fisd32.npz",prompts=np.array(prompts),features=np.concatenate(parts))


def compare():
    rows=prepare()
    raw=read(OUT/"score_fisd.json")["margins_target_minus_distractor"]
    targets=read(OUT/"fisd_answers.json")
    with np.load(OUT/"text_fisd32.npz",allow_pickle=False) as a:
        text=dict(zip(a["prompts"].tolist(),a["features"].astype(np.float32)))
    with np.load(OUT/"embeddings_fisd.npz",allow_pickle=False) as v:
        delta=v["local_candidate"].astype(np.float32)-v["local_ref"].astype(np.float32)
    detail=[]
    for row in rows:
        i=row["qid"]-1; ix=targets[i]["positive_index"]
        def score_roles(before,after):
            terms=[sign*text[phrase] for sign,phrase in ((-1,before),(1,after)) if phrase]
            if not terms:return raw["base"][i]
            return raw["base"][i]+10*float((delta[i,ix]-delta[i,1-ix])@np.mean(terms,axis=0))
        detail.append({"qid":i+1,"base":raw["base"][i],"parsed":score_roles(row["parser_before"],row["parser_after"]),
                       "assisted":score_roles(row["before"],row["after"]),"parsed_gpu":raw["local"][i]})
    control=np.array([r["parsed"]>0 for r in detail],int);test=np.array([r["assisted"]>0 for r in detail],int)
    diff=test-control
    result={"n":len(detail),"counts":{m:sum(r[m]>0 for r in detail) for m in ("base","parsed","assisted")},
            "ties":{m:sum(r[m]==0 for r in detail) for m in ("base","parsed","assisted")},
            "gains":int((diff>0).sum()),"losses":int((diff<0).sum()),"paired":paired_interval(diff,[r["qid"] for r in detail]),
            "parser_cpu_gpu_decisions_differ":sum((r["parsed"]>0)!=(r["parsed_gpu"]>0) for r in detail),"details":detail}
    save(OUT/"fisd32_text_audit.json",result);print(result["counts"])


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("mode",choices=("plan","text","score"));mode=ap.parse_args().mode
    if mode=="plan":prepare()
    if mode=="text":prepare();encode_text()
    if mode=="score":compare()
