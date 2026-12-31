"""Train and apply a low-rank update inside LinCIR's query encoder."""
import argparse
from collections import defaultdict
import importlib.util
import os
import sys
import time

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import CLIPTextModelWithProjection, CLIPTokenizer

from run_pilot import ROOT, check_ac_power, extract_functions
from score_directional_change import read, save
from summarize_validation_statistics import paired_interval

RESULTS = ROOT / "results"
OUT = RESULTS / "查询编码器微调_20261124"
HOLD = RESULTS / "固定验证_20261118/baselines/macir_heldout"
CLIP = ROOT / "weights/clip-vit-large-patch14"
SEED = 20261124
RANK, EPOCHS, BATCH, LR, TEMPERATURE = 4, 6, 24, 0.0006, 0.04
MODES = ("ordinary", "sibling")


class LowRank(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.down = nn.Linear(original.in_features, RANK, bias=False, device="cuda")
        self.up = nn.Linear(RANK, original.out_features, bias=False, device="cuda")

    def forward(self, x):
        return self.original(x) + self.up(self.down(x.float())).to(x.dtype)


class Retriever:
    def __init__(self, seed=SEED):
        self.seed = seed
        self.tokenizer = CLIPTokenizer.from_pretrained(CLIP, local_files_only=True)
        self.text = CLIPTextModelWithProjection.from_pretrained(CLIP, local_files_only=True, torch_dtype=torch.float16).eval().cuda()
        self.text.requires_grad_(False)
        layers = self.text.text_model.encoder.layers
        self.adapters = nn.ModuleDict()
        for i in (len(layers)-2, len(layers)-1):
            for proj in ("q_proj", "v_proj"):
                attn = layers[i].self_attn
                update = LowRank(getattr(attn, proj))
                setattr(attn, proj, update)
                self.adapters[f"block{i}_{proj}"] = update
        self.reset()
        spec = importlib.util.spec_from_file_location("lincir_phi", ROOT / "vendor/lincir/models.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.phi = mod.Phi(768,3072,768,dropout=0.).eval()
        self.phi.load_state_dict(torch.load(ROOT/"weights/lincir/lincir_large.pt",map_location="cpu",weights_only=True)["Phi"])
        self.phi.requires_grad_(False).half().cuda()
        self.mask = extract_functions(ROOT/"vendor/lincir/encode_with_pseudo_tokens.py", ["_make_causal_mask"])["_make_causal_mask"]

    def reset(self):
        torch.manual_seed(self.seed)
        for block in self.adapters.values():
            block.down.reset_parameters()
            nn.init.zeros_(block.up.weight)

    def trainables(self):
        return {n: p for n, p in self.adapters.named_parameters() if p.requires_grad}

    def checkpoint(self):
        return {n:p.detach().cpu().clone() for n,p in self.trainables().items()}

    def restore(self, weights):
        params = self.trainables()
        assert set(params) == set(weights)
        with torch.no_grad():
            for name, p in params.items():
                p.copy_(weights[name])

    @torch.no_grad()
    def prefix(self, raw_reference, captions):
        chunks, eos = [], []
        for start in range(0,len(captions),16):
            ids = self.tokenizer(["a photo of $ that "+c for c in captions[start:start+16]],padding="max_length",
                                max_length=77,truncation=True,return_tensors="pt").input_ids.cuda()
            assert ((ids == 259).sum(dim=1) == 1).all()
            emb = self.text.text_model.embeddings
            x = torch.where((ids == 259).unsqueeze(-1), self.phi(raw_reference[start:start+16].cuda().half())[:,None],
                            emb.token_embedding(ids)) + emb.position_embedding(emb.position_ids)
            mask = self.mask(ids.shape, x.dtype, x.device)
            for layer in self.text.text_model.encoder.layers[:-2]:
                x = layer(x, None, mask)[0]
            chunks.append(x)
            eos.append(ids.argmax(dim=1))
        return torch.cat(chunks), torch.cat(eos)

    def encode(self, x, eos):
        mask = self.mask(x.shape[:2], x.dtype, x.device)
        for layer in self.text.text_model.encoder.layers[-2:]:
            x = layer(x, None, mask)[0]
        pooled = self.text.text_model.final_layer_norm(x)[torch.arange(len(x),device=x.device), eos]
        return F.normalize(self.text.text_projection(pooled).float(), dim=-1)

    @torch.no_grad()
    def predict(self, x, eos):
        return torch.cat([self.encode(x[i:i+BATCH], eos[i:i+BATCH]) for i in range(0,len(eos),BATCH)])


def gallery_data():
    cache = read(RESULTS/"development/run.json")["cache_key"]
    images = torch.load(ROOT/"cache"/cache/"features.pt",map_location="cpu",weights_only=True)
    return images["names"], images["features"].float()


def ma_inputs(split, model, names, raw):
    loc = RESULTS/"development" if split == "dev" else HOLD
    rows = read(loc/"lincir_rankings.json")
    qids = [r["query_id"] for r in rows]
    edge = read(RESULTS/"变化定位_20261123"/f"edge_{split}.json")["rows"]
    assert qids == [r["qid"] for r in edge]
    lookup = {name:i for i,name in enumerate(names)}
    ref = torch.tensor([lookup[r["reference_image"]] for r in rows],device="cuda")
    target = torch.tensor([lookup[r["target_image"]] for r in rows],device="cuda")
    x,eos = model.prefix(raw[ref.cpu()], [r["relative_caption"] for r in rows])
    cached = torch.load(loc/"query_features.pt",map_location="cpu",weights_only=True)
    assert qids == cached["query_ids"]
    return dict(x=x,eos=eos,ref=ref,target=target,rows=rows,qids=qids,
                family=np.array([r["family"] for r in edge]),baseline=cached["features"]["lincir"].float().cuda())


def fit(model, data, gallery, indices, mode, *, auxiliary=None):
    check_ac_power()
    model.reset()
    optimizer = torch.optim.AdamW(model.trainables().values(), lr=LR, weight_decay=.01)
    ix = torch.as_tensor(indices,device="cuda")
    targets, refs = data["target"][ix], data["ref"][ix]
    candidates = torch.cat((targets,refs)).unique()
    bank = gallery[candidates]
    target_col = torch.searchsorted(candidates,targets.contiguous())
    selected = candidates[None,:] != refs[:,None]
    groups = defaultdict(set)
    positives = defaultdict(set)
    captions = [data["rows"][i]["relative_caption"].strip().casefold() for i in indices]
    for ref, target, caption in zip(refs.tolist(), targets.tolist(), captions):
        groups[ref].add(target)
        positives[ref,caption].add(target)
    sibling_mask = np.zeros((len(ix),len(candidates)),bool)
    which = {v:i for i,v in enumerate(candidates.tolist())}
    for j,(r,t,c) in enumerate(zip(refs.tolist(),targets.tolist(),captions)):
        for k in groups[r] - {r}:
            if k == t or k not in positives[r,c]:
                sibling_mask[j,which[k]]=True
        for k in positives[r,c]-{t}:
            selected[j,which[k]]=False
    sibling = torch.from_numpy(sibling_mask).cuda()
    assert selected[torch.arange(len(ix)),target_col].all() and sibling[torch.arange(len(ix)),target_col].all()
    random = np.random.default_rng(model.seed)
    auxiliary_rng = np.random.default_rng(model.seed + 1)
    losses = []
    step_sizes = []
    for epoch in range(EPOCHS):
        check_ac_power()
        epoch_loss = 0.
        batches = np.array_split(random.permutation(len(ix)), int(np.ceil(len(ix)/BATCH)))
        if auxiliary is not None:
            extra_batches = np.array_split(auxiliary_rng.permutation(len(auxiliary["eos"])), len(batches))
        epoch_count = 0
        for step, batch in enumerate(batches):
            z = torch.as_tensor(batch,device="cuda")
            query = model.encode(data["x"][ix[z]],data["eos"][ix[z]])
            logits = (query @ bank.T) / TEMPERATURE
            loss = F.cross_entropy(logits.masked_fill(~selected[z],-torch.inf),target_col[z])
            has_alt = sibling[z].sum(dim=1)>1
            if mode == "sibling" and has_alt.any():
                local = logits[has_alt].masked_fill(~sibling[z][has_alt],-torch.inf)
                loss = loss + F.cross_entropy(local,target_col[z][has_alt])
            rows = len(batch)
            if auxiliary is not None:
                extra = torch.as_tensor(extra_batches[step], dtype=torch.long, device="cuda")
                if len(extra):
                    extra_query = model.encode(auxiliary["x"][extra], auxiliary["eos"][extra])
                    choices = auxiliary["choices"][extra]
                    pair_logits = (extra_query[:, None, :] * choices).sum(dim=-1) / TEMPERATURE
                    pair_loss = F.cross_entropy(pair_logits, torch.zeros_like(extra))
                    loss = (rows * loss + len(extra) * pair_loss) / (rows + len(extra))
                step_sizes.append([rows, len(extra)])
                rows += len(extra)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.trainables().values(),1.,error_if_nonfinite=True)
            optimizer.step()
            epoch_loss += loss.item()*rows
            epoch_count += rows
        losses.append(epoch_loss/epoch_count)
    result = {"loss":losses,"n_train":len(indices),"n_train_gallery":len(candidates),
              "with_sibling":int((sibling.sum(dim=1)>1).sum())}
    if auxiliary is not None:
        result["step_sizes_main_auxiliary"] = step_sizes
    return result


def ma_evaluate(split, data, gallery, queries, out):
    rank = {}
    n=len(data["qids"])
    family=data["family"]
    index = {q:i for i,q in enumerate(data["qids"])}
    lookup = {name:i for i,name in enumerate(gallery[0])}
    pairs=read(RESULTS/"对象选框与场景保留_20261123"/f"operation_pairs_{split}.json")["pairs"]
    summary={}
    for mode,vectors in queries.items():
        s=(vectors @ gallery[1].T).cpu().numpy()
        s[np.arange(n),data["ref"].tolist()] = -np.inf
        order=np.argsort(-s,axis=1,kind="stable")
        rank[mode]=(order==data["target"].cpu().numpy()[:,None]).argmax(axis=1)+1
        if mode=="original":
            assert np.array_equal(rank[mode],[r["target_rank"] for r in data["rows"]])
        d=(rank[mode]==1).astype(int)-(rank["original"]==1).astype(int)
        double=[]
        for pair in pairs:
            a,b=index[pair["add_id"]],index[pair["replace_id"]]
            x,y=lookup[pair["target_add"]],lookup[pair["target_replace"]]
            double.append(bool(s[a,x]>s[a,y] and s[b,y]>s[b,x]))
        summary[mode]={**{f"r{k}":int((rank[mode]<=k).sum()) for k in (1,5,10,50)},
                       "n":n,"both":sum(double),"pairs":len(double),"gains":int((d>0).sum()),
                       "losses":int((d<0).sum()),"paired_r1":paired_interval(d,family),"both_by_pair":double}
    between=(rank["sibling"]==1).astype(int)-(rank["ordinary"]==1).astype(int)
    summary["sibling_vs_ordinary"]=paired_interval(between,family)
    save(out/f"ma_{split}.json",dict(summary=summary,qids=data["qids"],ranks={k:v.tolist() for k,v in rank.items()}))
    print(split,[(k,v["r1"],v["r5"],v["r10"],v["both"]) for k,v in summary.items() if "r1" in v],flush=True)


@torch.no_grad()
def circo(model, weights, out):
    folder = RESULTS/"circo"
    dataset = ROOT/"data/circo"
    ann=read(dataset/"annotations/val.json")
    meta=read(dataset/"COCO2017_unlabeled/annotations/image_info_unlabeled2017.json")["images"]
    ids=np.asarray([r["id"] for r in meta])
    lookup={v:i for i,v in enumerate(ids)}
    run=read(folder/"run.json")
    raw=np.load(ROOT/"cache"/("circo_"+run["cache_key"])/"features.npy",mmap_mode="r")
    ref=torch.from_numpy(raw[[lookup[r["reference_img_id"]] for r in ann]])
    gallery=F.normalize(torch.from_numpy(np.array(raw)).cuda().float(),dim=-1)
    x,eos=model.prefix(ref,[r["relative_caption"] for r in ann])
    query={"original":torch.load(folder/"query_features.pt",map_location="cpu",weights_only=True)["lincir"].float().cuda()}
    sys.path.insert(0,str(ROOT/"vendor/circo/src"))
    from evaluation import compute_metrics
    for mode,w in weights.items():
        model.restore(w)
        query[mode]=model.predict(x,eos)
    metrics={}
    for mode,vectors in query.items():
        pred={}
        for i,vec in enumerate(vectors):
            score=(vec[None] @ gallery.T)[0].cpu().numpy()
            pred[str(ann[i]["id"])]=ids[np.argsort(-score,kind="stable")[:50]].tolist()
        scores,_,_=compute_metrics(dataset,pred,[5,10,25,50])
        metrics[mode]={str(k):100.*s for k,s in scores.items()}
        if mode=="original":
            assert abs(metrics[mode]["10"]-read(folder/"metrics.json")["lincir"]["mAP@10"])<1e-7
        save(out/f"circo_{mode}_top50.json",pred)
    save(out/"circo.json",metrics)
    print("CIRCO",metrics,flush=True)


def experiment(model, out):
    started=time.perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    config={"rank":RANK,"alpha":RANK,"lr":LR,"epochs":EPOCHS,"batch_max":BATCH,"seed":model.seed,"temperature":TEMPERATURE,
            "insert":"LinCIR shared CLIP text encoder final two attention blocks, Q and V projections. Frozen original weights and Phi.",
            "ordinary":"Cross entropy over images appearing as references or annotated targets within the training fold only; exact reference masked.",
            "sibling":"Ordinary loss plus unit-weight CE on other annotated targets of the same training reference (only for rows with alternatives).",
            "evaluation":"Prespecified same epochs and one seed for both arms, no heldout selection. Five family-fold dev OOF, full supervised development fit for previously observed MA-CIR heldout and CIRCO untouched by this training. No reranker."}
    if (out/"protocol.json").exists():
        assert read(out/"protocol.json")==config
    else:
        save(out/"protocol.json",config)
    names,raw=gallery_data()
    gallery=F.normalize(raw.cuda(),dim=-1)
    dev=ma_inputs("dev",model,names,raw)
    orig=model.predict(dev["x"],dev["eos"])
    mincos=F.cosine_similarity(orig,dev["baseline"]).min().item()
    assert mincos>.99999,mincos
    folds=read(RESULTS/"语义变化_20261123/score_dev.json")["folds"]
    train_log={}
    dev_q={"original":dev["baseline"]}
    full_weights={}
    for mode in MODES:
        oof=torch.empty_like(dev["baseline"])
        seen=np.zeros(len(oof),int)
        train_log[mode]=[]
        for n,fold in enumerate(folds):
            mask=np.isin(dev["family"],fold["families"])
            assert not(set(dev["family"][mask]) & set(dev["family"][~mask]))
            train_log[mode].append(fit(model,dev,gallery,np.flatnonzero(~mask),mode))
            indices=torch.as_tensor(np.flatnonzero(mask),device="cuda")
            oof[indices]=model.predict(dev["x"][indices],dev["eos"][indices])
            seen[mask]+=1
            print("finished",mode,"development fold",n+1,flush=True)
        assert np.all(seen==1)
        dev_q[mode]=oof
        train_log[mode].append(fit(model,dev,gallery,np.arange(len(oof)),mode))
        full_weights[mode]=model.checkpoint()
        assert any(bool(v.abs().max()) for k,v in full_weights[mode].items() if k.endswith("up.weight"))
        torch.save({"config":config,"mode":mode,"weights":full_weights[mode]},out/f"lincir_{mode}.pt")
    ma_evaluate("dev",dev,(names,gallery),dev_q,out)
    torch.save({k:v.cpu() for k,v in dev_q.items()},out/"oof_query_vectors.pt")
    hold=ma_inputs("holdout",model,names,raw)
    assert not(set(dev["family"]) & set(hold["family"]))
    hold_q={"original":hold["baseline"]}
    for mode in MODES:
        saved=torch.load(out/f"lincir_{mode}.pt",map_location="cpu",weights_only=True)
        model.restore(saved["weights"])
        hold_q[mode]=model.predict(hold["x"],hold["eos"])
    ma_evaluate("holdout",hold,(names,gallery),hold_q,out)
    torch.save({k:v.cpu() for k,v in hold_q.items()},out/"holdout_query_vectors.pt")
    circo(model,full_weights,out)
    save(out/"training.json",{"jobs":train_log,"parameters":sum(p.numel() for p in model.trainables().values()),
         "original_min_cosine":mincos,"peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,
         "seconds_including_evaluation":time.perf_counter()-started})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest="command",required=True)
    train=cmd.add_parser("train")
    train.add_argument("--seed",type=int,default=SEED)
    search=cmd.add_parser("search")
    search.add_argument("--reference",required=True,help="Filename in the MA-CIR gallery")
    search.add_argument("--text",required=True)
    search.add_argument("--model",choices=(*MODES,"original"),default="sibling")
    search.add_argument("--seed",type=int,default=SEED)
    args=parser.parse_args()
    check_ac_power()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=Retriever(args.seed)
    out=OUT if args.seed==SEED else OUT/f"seed_{args.seed}"
    if args.command=="train":
        experiment(model,out)
        return
    names,raw=gallery_data()
    i=names.index(args.reference)
    if args.model!="original":
        check=torch.load(out/f"lincir_{args.model}.pt",map_location="cpu",weights_only=True)
        model.restore(check["weights"])
    x,eos=model.prefix(raw[i:i+1],[args.text])
    s=(model.predict(x,eos) @ F.normalize(raw.cuda(),dim=-1).T)[0].cpu().numpy()
    s[i]=-np.inf
    for j in np.argsort(-s,kind="stable")[:10]:
        print(names[j],float(s[j]))


if __name__=="__main__":
    main()
