"""Generate paired questions from inspected sheets, train on the train sheets, and test."""
import argparse
from collections import defaultdict
import hashlib
import random

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

from broad_edit_probe import ROOT, read, write
from summarize_validation_statistics import paired_interval
from train_candidate_ranker import Ranker, encode_captions, make_features, load_tensor, OUT as OLD, SEEDS


DATA = ROOT / "data/paired_preservation_20261126"
OUT = ROOT / "results/成对训练与新场景验收_20261126"


def instruction(split, goal, other, preserve):
    if split == "train":
        return f"Show {goal}. Keep the {other} as in the reference." if preserve else f"Show {goal}. Also show {other}."
    return f"I'd like {goal}, with the {other} kept the same." if preserve else f"I'd like {goal}, together with {other}."


def split_text(text):
    if text.startswith("Show "):
        text = text.removeprefix("Show ").removesuffix(".")
        if ". Keep the " in text:
            a, b = text.split(". Keep the ")
            return a, b.removesuffix(" as in the reference"), True
        a, b = text.split(". Also show ")
    else:
        text = text.removeprefix("I'd like ").removesuffix(".")
        if ", with the " in text:
            a, b = text.split(", with the ")
            return a, b.removesuffix(" kept the same"), True
        a, b = text.split(", together with ")
    return a, b, False


def prepare():
    audit = read(DATA / "visual_audit.json")
    folder = DATA / "images"
    folder.mkdir(exist_ok=True)
    rng = random.Random(261126)
    queries, images, scenes, answers = [], {}, set(), {}
    for board in read(DATA / "design.json"):
        split = board["id"].split("_")[0]
        checked = audit["boards"][board["id"]]
        with Image.open(DATA / "boards" / (board["id"] + ".png")) as sheet:
            w, h = sheet.size
            for row, spec in enumerate(board["rows"]):
                scene = spec["id"]
                assert scene not in scenes
                scenes.add(scene)
                names = {}
                for col, state in enumerate(checked["observed"][row]):
                    y0, y1 = checked["row_edges"][row:row+2]
                    tile = sheet.crop((round(w*col/4)+3, round(h*y0)+3,
                                       round(w*(col+1)/4)-3, round(h*y1)-3)).convert("RGB")
                    name = hashlib.sha256(tile.tobytes()).hexdigest()[:24] + ".png"
                    assert name not in images
                    tile.save(folder / name)
                    images[name] = dict(board=board["id"], scene=scene, state=state, column=col)
                    names[state] = name
                assert set(names) == {0,1,2,3}
                values = [replacement or default for replacement, default in
                          zip(audit["wording"].get(scene,[None,None]),spec["values"])]
                for ref in range(4):
                    def query(axis, both):
                        mask = 2 >> axis
                        desired = ref ^ (3 if both else mask)
                        goal = values[axis][int(bool(desired & mask))]
                        other = values[1-axis][int(bool(desired & (3^mask)))] if both else spec["axes"][1-axis]
                        return instruction(split, goal, other, not both), names[desired]

                    def add_pair(group, q1, q2):
                        pair = f"{scene}-{ref}-{group}"
                        choices = [q1[1],q2[1]]
                        assert len({names[ref],*choices}) == 3
                        rng.shuffle(choices)
                        for i,(text,target) in enumerate((q1,q2)):
                            qid = f"{pair}-{i}"
                            queries.append(dict(qid=qid,split=split,reference=names[ref],
                                                instruction=text,candidates=choices))
                            answers[qid] = dict(scene=scene,pair=pair,group=group,second=bool(i),target=target)

                    for axis in (0,1):
                        add_pair(f"scope{axis}", query(axis,False), query(axis,True))
                    add_pair("which", query(0,False), query(1,False))
    assert len(images)==80 and len(queries)==len(answers)==480
    write(DATA / "manifest.json", images)
    write(DATA / "questions.json",queries)
    write(DATA / "answers.json",answers)


@torch.no_grad()
def extract(rows):
    from train_lincir_adapter import Retriever
    from train_synthetic_transfer import encode_photos
    names = sorted({n for r in rows for n in (r["reference"],*r["candidates"])})
    raw = encode_photos([DATA / "images" / n for n in names])
    index = {n:i for i,n in enumerate(names)}
    refs = raw[[index[r["reference"]] for r in rows]]
    choices = raw[[[index[n] for n in r["candidates"]] for r in rows]]
    texts = [r["instruction"] for r in rows]
    parsed = [split_text(t) for t in texts]
    snippets = sorted(set(texts) | {"a photo of " + s for a,b,k in parsed for s in (a,b)})
    embeds = dict(zip(snippets,encode_captions(snippets)))
    model = Retriever()
    query_vectors = []
    for i in range(0,len(rows),24):
        x, eos = model.prefix(refs[i:i+24], texts[i:i+24])
        query_vectors.append(model.predict(x,eos).cpu())
    vectors = dict(lincir=torch.cat(query_vectors),text_only=torch.stack([embeds[t] for t in texts]))
    whole = make_features(vectors,choices,refs)
    gallery = F.normalize(choices,dim=-1)
    def clause_scores(col):
        vectors = torch.stack([embeds["a photo of " + p[col]] for p in parsed])
        return (vectors[:,None]*gallery).sum(-1)
    keep = torch.tensor([p[2] for p in parsed])[:,None].expand(-1,2)
    semantic = torch.stack([clause_scores(0),torch.where(keep,whole[:,:,2],clause_scores(1))],dim=-1)
    relative = (semantic-semantic.mean(1,keepdim=True)) / semantic.std(1,keepdim=True,unbiased=False).clamp_min(.02)
    extended = torch.cat((whole,semantic,relative,keep.unsqueeze(-1)),dim=-1)
    return whole,extended


class ClauseRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(15,16),nn.Tanh(),nn.Linear(16,1,bias=False))
        nn.init.zeros_(self.net[-1].weight)

    def forward(self,x):
        return x[:,:,12:14].mean(-1) + self.net(x).squeeze(-1)


def signs(scores,labels):
    assert scores.shape == (len(labels),2) and torch.isfinite(scores).all()
    margin = scores.gather(1,labels[:,None]) - scores.gather(1,(1-labels)[:,None])
    return margin[:,0] > 0


def fit(model, x, labels, seed):
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.02)
    for _ in range(40):
        for batch in torch.randperm(len(x),generator=rng).split(32):
            opt.zero_grad()
            F.cross_entropy(model(x[batch]),labels[batch]).backward()
            opt.step()
    return model.eval()


def run_training(rows, answers):
    assert {r["split"] for r in rows} == {"train"}
    x,ext = extract(rows)
    y = torch.tensor([r["candidates"].index(answers[r["qid"]]["target"]) for r in rows])
    logs = {}
    for seed in SEEDS:
        for kind in ("paired","clauses"):
            torch.manual_seed(seed)
            if kind=="paired":
                model = Ranker("mlp")
                model.load_state_dict(load_tensor(OLD / f"mlp_{seed}.pt"))
                inputs = x
            else:
                model, inputs = ClauseRanker(), ext
            before = int(signs(model(inputs),y).sum())
            fit(model,inputs,y,seed)
            name = f"{kind}_{seed}"
            torch.save(model.state_dict(),OUT / (name+".pt"))
            logs[name] = dict(before=before, after=int(signs(model(inputs),y).sum()),
                              n=len(rows),parameters=sum(p.numel() for p in model.parameters()))
    write(OUT / "training.json",logs)


def evaluate(rows, answers):
    assert {r["split"] for r in rows} == {"test"}
    x, ext = extract(rows)
    scores = {"lincir":x[:,:,0],"text_only":x[:,:,1],
              "distance_by_scope":torch.where(ext[:,:,-1].bool(),x[:,:,2],-x[:,:,2]),
              "clauses_fixed":ext[:,:,12:14].mean(-1)}
    for seed in SEEDS:
        for kind in ("old","paired","clauses"):
            model = ClauseRanker() if kind=="clauses" else Ranker("mlp")
            path = OLD / f"mlp_{seed}.pt" if kind=="old" else OUT / f"{kind}_{seed}.pt"
            model.load_state_dict(load_tensor(path))
            with torch.no_grad():
                scores[f"{kind}_{seed}"]=model(ext if kind=="clauses" else x)
    labels = torch.tensor([r["candidates"].index(answers[r["qid"]]["target"]) for r in rows])
    results = {name:signs(value,labels).tolist() for name,value in scores.items()}
    paired, reference_pairs = defaultdict(list),defaultdict(list)
    for i,r in enumerate(rows):
        a = answers[r["qid"]]
        paired[a["pair"]].append(i)
        if a["group"]!="which" and not a["second"]:
            reference_pairs[r["instruction"],tuple(sorted(r["candidates"]))].append(i)
    for p in (paired,reference_pairs):
        for ixs in p.values():
            assert len(ixs)==2
            a,b = [rows[i] for i in ixs]
            assert set(a["candidates"])==set(b["candidates"])
            assert answers[a["qid"]]["target"]!=answers[b["qid"]]["target"]
            assert (a["reference"]!=b["reference"]) == (p is reference_pairs)
    assert len(paired)==96 and len(reference_pairs)==32
    details = [dict(r, **answers[r["qid"]],scores={k:v[i].tolist() for k,v in scores.items()}) for i,r in enumerate(rows)]
    write(OUT / "predictions.json", details)
    stats, comparisons = {},{}
    for name,hits in results.items():
        per_scene = defaultdict(lambda:dict(all=0,questions=0,pairs=0,scope_pairs=0,which_pairs=0,
                                           multiedit_errors=0,omission_errors=0,ref_pairs=0))
        for i,r in enumerate(details):
            s = per_scene[r["scene"]]
            s["questions"]+=1
            s["all"]+=hits[i]
            if r["group"]!="which" and not hits[i]:
                s["omission_errors" if r["second"] else "multiedit_errors"]+=1
        for i,j in paired.values():
            r = details[i]
            if hits[i] and hits[j]:
                per_scene[r["scene"]]["pairs"]+=1
                per_scene[r["scene"]]["which_pairs" if r["group"]=="which" else "scope_pairs"]+=1
        for i,j in reference_pairs.values():
            per_scene[details[i]["scene"]]["ref_pairs"]+=int(hits[i] and hits[j])
        stats[name]=dict(totals={k:sum(s[k] for s in per_scene.values()) for k in next(iter(per_scene.values()))},
                         by_scene=dict(per_scene),ties=int((scores[name][:,0]==scores[name][:,1]).sum()))
    for name,base in (("paired_41","old_41"),("clauses_41","clauses_fixed"),("clauses_41","old_41")):
        delta,groups=[],[]
        for i,j in paired.values():
            delta.append(int(results[name][i] and results[name][j])-int(results[base][i] and results[base][j]))
            groups.append(details[i]["scene"])
        comparisons[name+" minus "+base]=paired_interval(delta,groups)
    write(OUT / "summary.json",dict(methods=stats,paired_differences=comparisons))
    print({name:st["totals"] for name,st in stats.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["prepare","train","test"])
    stage=parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    if stage=="prepare":
        prepare()
        return
    rows=read(DATA / "questions.json")
    answers=read(DATA / "answers.json")
    splits = {s:[r for r in rows if r["split"]==s] for s in ("train","test")}
    def image_ids(group):
        return {n for r in group for n in [r["reference"],*r["candidates"]]}
    assert image_ids(splits["train"]).isdisjoint(image_ids(splits["test"]))
    selected=splits[stage]
    (run_training if stage=="train" else evaluate)(selected,{r["qid"]:answers[r["qid"]] for r in selected})


if __name__=="__main__":
    main()
