"""Trace paired relation changes through the frozen LinCIR query and gallery towers."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from score_directional_change import read, save
from train_lincir_adapter import CLIP, ROOT, Retriever

DATA = ROOT/"data/whatsup_controlled_a"
OUT = ROOT/"results/空间关系逐层诊断_20261125"
CACHE = ROOT/"cache/paired_spatial_trace_20261125.npz"
AXES = {"horizontal":("left_of","right_of"), "support":("on","under")}
LABEL = {"left_of":"to the left of","right_of":"to the right of","on":"on","under":"under"}
TYPES = ("explicit","preserve")
EPS = 1e-9


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def setup():
    photos = read(DATA/"manifest.json")["photos"]
    by_id = {(r["subject"],r["anchor"],r["relation"]):r for r in photos}
    groups = sorted({(r["subject"],r["anchor"]) for r in photos})
    subjects = sorted({s for s,_ in groups}, key=lambda x: hashlib.sha256(x.encode()).hexdigest())
    fold = {s:i%5 for i,s in enumerate(subjects)}
    buckets = defaultdict(list)
    for s,a in groups:
        buckets[fold[s],a].append(s)
    assert min(map(len,buckets.values())) >= 2
    specs = {}
    for axis, rels in AXES.items():
        neutral = "on" if axis=="horizontal" else "left_of"
        rows = []
        for s,a in groups:
            partners = buckets[fold[s],a]
            donor = partners[(partners.index(s)+1)%len(partners)]
            assert donor!=s and fold[donor]==fold[s]
            targets = [by_id[s,a,r] for r in rels]
            plain = s.replace("-"," ")
            row = {"subject":s, "anchor":a, "source_subject":donor, "fold":fold[s],
                   "gallery":[r["file"] for r in targets], "gold_captions":[r["caption"] for r in targets],
                   "explicit_refs":[by_id[s,a,neutral]["file"]]*2,
                   "explicit_texts":[f"shows the {plain} {LABEL[r]} the {a}" for r in rels],
                   "preserve_refs":[by_id[donor,a,r]["file"] for r in rels],
                   "preserve_texts":[f"shows the {plain} in place of the {donor.replace('-',' ')}, keeping its position relative to the {a}"]*2}
            rows.append(row)
        specs[axis] = rows
    return specs


def numpy(x):
    return x.detach().float().cpu().numpy()


def encode_files(names, processor):
    images = []
    for n in names:
        with Image.open(DATA/"images"/n) as im:
            images.append(im.convert("RGB"))
    return processor(images=images,return_tensors="pt").pixel_values.half().cuda()


def paired_update(before, after, token):
    """Remove only the pair-specific part of this block's residual update at one token."""
    ix = torch.arange(len(after),device=after.device)
    old, new = before[ix,token].float(), after[ix,token].float()
    delta = (new-old).reshape(len(after)//2,2,-1)
    common = delta.mean(1,keepdim=True)
    edited = after.clone()
    edited[ix,token] = (new+(common-delta).reshape_as(new)).to(after.dtype)
    return edited


def downstream(patched, layers, mask):
    for layer in layers:
        patched = layer(patched,None,mask)[0]
    return patched


def visual_batch(model, pixels, axis):
    out = model(pixel_values=pixels,output_hidden_states=True)
    states = out.hidden_states
    vision = model.vision_model
    def project(x):
        return model.visual_projection(vision.post_layernorm(x[:,0])).float()
    assert torch.equal(project(states[-1]),out.image_embeds.float())
    data = {"image_vector":numpy(out.image_embeds)}
    for j,h in enumerate(states):
        data[f"cls_{j:02}"] = numpy(h[:,0])
        grid = h[:,1:].float().reshape(len(h),16,16,-1)
        left,right = grid.chunk(2,dim=2 if axis=="horizontal" else 1)
        data[f"patch_{j:02}"] = numpy(left.mean((1,2))-right.mean((1,2)))
        if j:
            changed = paired_update(states[j-1],h,0)
            end = downstream(changed,vision.encoder.layers[j:],None)
            data[f"vis_remove_{j:02}"] = numpy(F.normalize(project(end),dim=-1))
    # Identical-update path, including suffix computation, must reproduce the real output.
    control = downstream(states[12].clone(),vision.encoder.layers[12:],None)
    assert torch.equal(project(control),out.image_embeds.float())
    return data


def text_batch(model, refs, texts, kind):
    tok = model.tokenizer(["a photo of $ that "+s for s in texts],padding="max_length",
                          max_length=77,truncation=True,return_tensors="pt").input_ids.cuda()
    assert ((tok==259).sum(1)==1).all()
    assert ((tok[0::2]!=tok[1::2]).sum(1)==(1 if kind=="explicit" else 0)).all()
    rows = torch.arange(len(tok),device="cuda")
    eos = tok.argmax(1)
    assert torch.equal(eos[0::2],eos[1::2])
    text = model.text.text_model
    pseudo = refs.cuda().half()
    result = {}
    for i,step in enumerate(model.phi.layers):
        pseudo = step(pseudo)
        if i in (1,4,6):
            result[f"phi_{i}"] = numpy(pseudo)
    assert torch.equal(pseudo,model.phi(refs.cuda().half()))
    h = torch.where((tok==259)[:,:,None],pseudo[:,None],text.embeddings.token_embedding(tok))
    h = h+text.embeddings.position_embedding(text.embeddings.position_ids)
    mask = model.mask(tok.shape,h.dtype,h.device)
    states = [h]
    for layer in text.encoder.layers:
        states.append(layer(states[-1],None,mask)[0])
    def project(state):
        return F.normalize(model.text.text_projection(text.final_layer_norm(state)[rows,eos]).float(),dim=-1)
    native = project(states[-1])
    x,e = model.prefix(refs,texts)
    official_path = model.predict(x,e)
    assert torch.allclose(native,official_path,atol=.00035,rtol=.002)
    result["query"] = numpy(native)
    for j,state in enumerate(states):
        result[f"eos_{j:02}"] = numpy(state[rows,eos])
        if j:
            edited = paired_update(states[j-1],state,eos)
            tail = downstream(edited,text.encoder.layers[j:],mask)
            result[f"text_remove_{j:02}"] = numpy(project(tail))
    check = downstream(states[6].clone(),text.encoder.layers[6:],mask)
    assert torch.equal(native,project(check))
    return result


def store_batch(acc, prefix, data):
    for key,x in data.items():
        acc[prefix+key].append(x.reshape(len(x)//2,2,-1))


@torch.inference_mode()
def extract():
    specs = setup()
    save(OUT/"tasks.json",specs)
    processor = CLIPImageProcessor.from_pretrained(CLIP,local_files_only=True)
    vision = CLIPVisionModelWithProjection.from_pretrained(CLIP,local_files_only=True,torch_dtype=torch.float16).eval().cuda()
    model = Retriever()
    acc = defaultdict(list)
    raw = {}
    for axis,rows in specs.items():
        for i in range(0,len(rows),8):
            names = [n for row in rows[i:i+8] for n in row["gallery"]]
            data = visual_batch(vision,encode_files(names,processor),axis)
            raw.update(zip(names,data["image_vector"],strict=True))
            store_batch(acc,axis+"/",data)
        print(axis,"vision",len(rows),flush=True)
    del vision
    for axis,rows in specs.items():
        for i in range(0,len(rows),8):
            part = rows[i:i+8]
            captions = [c for r in part for c in r["gold_captions"]]
            toks = model.tokenizer(captions,padding=True,return_tensors="pt").to("cuda")
            gold = F.normalize(model.text(**toks).text_embeds.float(),dim=-1)
            store_batch(acc,axis+"/",{"gold_text":numpy(gold)})
            for kind in TYPES:
                refs = torch.from_numpy(np.stack([raw[n] for r in part for n in r[kind+"_refs"]]))
                texts = [c for r in part for c in r[kind+"_texts"]]
                store_batch(acc,axis+"/"+kind+"/",text_batch(model,refs,texts,kind))
        print(axis,"query",len(rows),flush=True)
    with CACHE.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream,**{k:np.concatenate(v) for k,v in acc.items()})
    CACHE.with_suffix(".tmp").replace(CACHE)
    save(OUT/"trace_manifest.json",{"cache":CACHE.name,"cache_sha256":digest(CACHE),"tasks":digest(OUT/"tasks.json"),
        "protocol":digest(OUT/"protocol.json"),"data":digest(DATA/"manifest.json"),"vision_layers":24,"text_layers":12,
        "vision_clip_weights":digest(CLIP/"model.safetensors"),"phi":digest(ROOT/"weights/lincir/lincir_large.pt")})


def units(x):
    x = x.astype(np.float64)
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def margins(q,g):
    return np.einsum("nid,nd->ni",q,g[:,0]-g[:,1])


def pair_metrics(d):
    correct = np.column_stack((d[:,0]>EPS,d[:,1]<-EPS))
    both = correct.all(1)
    common = (d[:,0]+d[:,1])/2
    shift = (d[:,0]-d[:,1])/2
    return {"correct":int(correct.sum()), "both":int(both.sum()), "pairs":len(d),
            "right_direction":int((shift>EPS).sum()), "right_but_not_both":int(((shift>EPS)&~both).sum()),
            "mean_shift":float(shift.mean()),"median_abs_common":float(np.median(abs(common))),
            "median_abs_shift":float(np.median(abs(shift)))}


def probe(x,fold,random_labels=None,held_out_anchor=None):
    x = units(x).reshape(len(x)*2,-1)
    y = np.tile([1.,-1.],len(x)//2)
    if random_labels is not None:
        y = y*np.repeat(random_labels,2)
    f = np.repeat(fold,2)
    scores = np.zeros(len(y))
    gram = x@x.T
    if held_out_anchor is None:
        splits = [(f!=k,f==k) for k in np.unique(f)]
    else:
        a = np.repeat(held_out_anchor,2)
        splits = [((f!=k)&(a!=v),(f==k)&(a==v)) for k,v in sorted(set(zip(f.tolist(),a.tolist())))]
    votes = np.zeros(len(y),dtype=int)
    for train_mask,test_mask in splits:
        train, test = np.flatnonzero(train_mask), np.flatnonzero(test_mask)
        assert len(train)>0 and len(test)>0
        votes[test] += 1
        block = gram[np.ix_(train,train)]
        cross = gram[np.ix_(test,train)]
        col_mean = block.mean(axis=0)
        center = col_mean.mean()
        train_kernel = block-col_mean[:,None]-col_mean[None,:]+center
        test_kernel = cross-cross.mean(axis=1)[:,None]-col_mean[None,:]+center
        beta = np.linalg.solve(train_kernel+np.eye(len(train)),y[train])
        scores[test] = test_kernel@beta
    assert np.all(votes==1)
    return scores.reshape(-1,2)


def decoded(s):
    return {"correct":int((s[:,0]>EPS).sum()+(s[:,1]<-EPS).sum()),
            "both":int(((s[:,0]>EPS)&(s[:,1]<-EPS)).sum()),
            "order":int((s[:,0]>s[:,1]+EPS).sum())}


def changes(original,ablated):
    def both(d):
        return (d[:,0]>EPS)&(d[:,1]<-EPS)
    before,after = both(original),both(ablated)
    delta = ablated-original
    return {**pair_metrics(ablated), "gains":int((after&~before).sum()),"losses":int((before&~after).sum()),
            "avg_abs_gap_change":float(np.mean(np.abs(delta))),
            "avg_abs_shift_change":float(np.mean(abs((delta[:,0]-delta[:,1])/2)))}


def analyze():
    specs = setup()
    trace = read(OUT/"trace_manifest.json")
    assert read(OUT/"tasks.json")==specs and trace["cache_sha256"]==digest(CACHE)
    assert trace["protocol"]==digest(OUT/"protocol.json") and trace["data"]==digest(DATA/"manifest.json")
    summary, details = {}, {}
    with np.load(CACHE,allow_pickle=False) as arr:
        for axis,rows in specs.items():
            prefix = axis+"/"
            fold = np.array([r["fold"] for r in rows])
            g = units(arr[prefix+"image_vector"])
            g_read = probe(g,fold)
            visual = {k:decoded(probe(arr[prefix+k],fold)) for k in
                      [f"{t}_{i:02}" for t in ("cls","patch") for i in range(25)]+["image_vector"]}
            metrics = {"visual":visual,"gold_caption":pair_metrics(margins(arr[prefix+"gold_text"],g))}
            logs = {"gallery_readout":g_read.tolist()}
            for kind in TYPES:
                kpref = prefix+kind+"/"
                q = arr[kpref+"query"].astype(np.float64)
                native = margins(q,g)
                q_read = probe(q,fold)
                rdiff = (g_read[:,0]-g_read[:,1])[:,None]
                bridge = q_read*rdiff
                stages = {k:decoded(probe(arr[kpref+k],fold)) for k in
                          ["phi_1","phi_4","phi_6"]+[f"eos_{i:02}" for i in range(13)]+["query"]}
                layer_edits = {}
                for branch,n in (("candidate_cls",24),("query_eos",12)):
                    for j in range(1,n+1):
                        if branch=="candidate_cls":
                            d = margins(q,arr[prefix+f"vis_remove_{j:02}"])
                        else:
                            d = margins(arr[kpref+f"text_remove_{j:02}"],g)
                        layer_edits[f"{branch}_{j:02}"] = changes(native,d)
                        logs[f"{kind}/{branch}_{j:02}"] = d.tolist()
                rng = np.random.default_rng(20261125)
                placebo = []
                for repeat in range(20):
                    rg = probe(g,fold,rng.choice([-1,1],len(fold)))
                    rq = probe(q,fold,rng.choice([-1,1],len(fold)))
                    placebo.append(pair_metrics(rq*(rg[:,0]-rg[:,1])[:,None])["both"])
                metrics[kind] = {"native":pair_metrics(native),"spatial_readout":pair_metrics(bridge),
                    "desired_sign_supplied_gallery_correct":decoded(g_read)["order"],"query_stages":stages,
                    "by_fold":{str(k):{"native":pair_metrics(native[fold==k])["both"],
                        "spatial_readout":pair_metrics(bridge[fold==k])["both"],"n":int((fold==k).sum())} for k in range(5)},
                    "single_block_interventions":layer_edits,"random_labels_bridge_both":placebo,
                    "improvements_over_native":changes(native,bridge)["gains"],
                    "regressions_over_native":changes(native,bridge)["losses"]}
                logs[kind]={"native":native.tolist(),"query_readout":q_read.tolist(),"new_scores":bridge.tolist()}
                print(axis,kind,metrics[kind]["native"],"readout",metrics[kind]["spatial_readout"]["both"],flush=True)
            summary[axis],details[axis] = metrics,logs
    save(OUT/"per_pair.json",details)
    save(OUT/"layer_results.json",summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["extract","analyze"])
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    {"extract":extract,"analyze":analyze}[args.stage]()
