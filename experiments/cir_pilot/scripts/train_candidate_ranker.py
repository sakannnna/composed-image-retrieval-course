"""Train a small supervised scorer on frozen, real LinCIR shortlists."""
import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from score_directional_change import read, save
from summarize_validation_statistics import components, paired_interval, per_query


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "候选小排序模型_20261126"
DEV = RESULTS / "development"
HOLD = RESULTS / "固定验证_20261118/baselines/macir_heldout"
CIRCO = RESULTS / "circo"
SEEDS = (41, 42, 43)
K = 10
EPOCHS = 40
FEATURES = ["query_candidate", "text_candidate", "reference_candidate",
            "text_change_direction", "query_change_direction"]


def load_tensor(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@torch.no_grad()
def encode_captions(captions):
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer

    directory = ROOT / "weights/clip-vit-large-patch14"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = CLIPTokenizer.from_pretrained(directory, local_files_only=True)
    model = CLIPTextModelWithProjection.from_pretrained(directory, local_files_only=True,
                                                       torch_dtype=dtype).eval().to(device)
    batches = []
    for i in range(0, len(captions), 16):
        ids = tokenizer(captions[i:i+16], padding="max_length", max_length=77,
                        truncation=True, return_tensors="pt").input_ids.to(device)
        batches.append(F.normalize(model(input_ids=ids).text_embeds.float(), dim=-1).cpu())
    return torch.cat(batches)


def make_features(queries, candidates, reference):
    ref = F.normalize(reference.float(), dim=-1)
    if "image_only" in queries:
        assert torch.allclose(ref, queries["image_only"], atol=3e-5)
    cand = F.normalize(candidates.float(), dim=-1)
    change = F.normalize(cand - ref[:, None], dim=-1, eps=1e-4)
    query = queries["lincir"][:, None]
    text = queries["text_only"][:, None]
    raw = torch.stack([(query*cand).sum(-1), (text*cand).sum(-1),
                       (ref[:, None]*cand).sum(-1), (text*change).sum(-1),
                       (query*change).sum(-1)], dim=-1)
    relative = (raw-raw.mean(dim=1, keepdim=True)) / raw.std(dim=1, keepdim=True, unbiased=False).clamp_min(.02)
    return torch.cat([raw, relative], dim=-1)


def ma_data(path, gallery, training=False):
    rows = read(path / "lincir_rankings.json")
    cached = load_tensor(path / "query_features.pt")
    assert cached["query_ids"] == [row["query_id"] for row in rows]
    names = gallery["names"]
    lookup = {n:i for i,n in enumerate(names)}
    refs = torch.tensor([lookup[r["reference_image"]] for r in rows])
    query = cached["features"]
    if "text_only" not in query:
        # The historical holdout cache stores only LinCIR. Verify the text encoder
        # against frozen development rows before using the missing holdout feature.
        calibration = read(DEV / "lincir_rankings.json")[:16]
        all_text = encode_captions([r["relative_caption"] for r in calibration + rows])
        frozen_text = load_tensor(DEV / "query_features.pt")["features"]["text_only"][:len(calibration)]
        assert (all_text[:len(calibration)]*frozen_text).sum(-1).min() > .9999
        query["text_only"] = all_text[len(calibration):]
    if training:
        # Build the training shortlists using only images named by training annotations.
        pool = sorted({r[key] for r in rows for key in ("target_image", "reference_image")})
        ids = torch.tensor([lookup[name] for name in pool])
        scores = query["lincir"] @ F.normalize(gallery["features"][ids].float(), dim=-1).T
        scores.masked_fill_(refs[:, None] == ids[None, :], -torch.inf)
        choices = ids[scores.argsort(descending=True, stable=True)[:, :K]]
    else:
        choices = torch.tensor([[lookup[x["image"]] for x in r["top100"][:K]] for r in rows])
    assert not torch.any(choices == refs[:, None])
    labels = choices == torch.tensor([lookup[r["target_image"]] for r in rows])[:, None]
    x = make_features(query, gallery["features"][choices], gallery["features"][refs])
    if not training:
        assert [next((j+1 for j,v in enumerate(row) if v), K+1) for row in labels.tolist()] == [
            min(K+1, r["target_rank"]) for r in rows]
    return rows, x, labels, [[names[j] for j in row] for row in choices.tolist()]


def circo_data():
    rows = read(CIRCO / "lincir_rankings.json")
    data = ROOT / "data/circo"
    annotations = read(data / "annotations/val.json")
    assert [(r["id"],r["reference_img_id"],r["relative_caption"]) for r in rows] == [
        (r["id"],r["reference_img_id"],r["relative_caption"]) for r in annotations]
    images = read(data / "COCO2017_unlabeled/annotations/image_info_unlabeled2017.json")["images"]
    lookup = {r["id"]:i for i, r in enumerate(images)}
    cache_key = read(CIRCO / "run.json")["cache_key"]
    gallery = np.load(ROOT / "cache" / ("circo_" + cache_key) / "features.npy", mmap_mode="r")
    refs = [lookup[r["reference_img_id"]] for r in rows]
    choices = [r["top100"][:K] for r in rows]
    indices = [[lookup[n] for n in row] for row in choices]
    x = make_features(load_tensor(CIRCO / "query_features.pt"), torch.from_numpy(gallery[indices]),
                      torch.from_numpy(gallery[refs]))
    labels = torch.tensor([[n in r["gt_img_ids"] for n in choice] for r,choice in zip(rows, choices)])
    return rows, x, labels, choices


class Ranker(nn.Module):
    def __init__(self, kind):
        super().__init__()
        width = len(FEATURES)*2
        layers = [nn.Linear(width, 16), nn.Tanh(), nn.Linear(16, 1, bias=False)] if kind == "mlp" else [
            nn.Linear(width, 1, bias=False)]
        nn.init.zeros_(layers[-1].weight)
        self.adjustment = nn.Sequential(*layers)

    def forward(self, x):
        # Start from the original ordering and learn a shared adjustment per candidate.
        return x[:, :, len(FEATURES)] + self.adjustment(x).squeeze(-1)


def fit(kind, seed, x, labels):
    torch.manual_seed(seed)
    model = Ranker(kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.02)
    found = labels.any(dim=1)
    x, targets = x[found], labels[found].long().argmax(dim=1)
    losses = []
    for _ in range(EPOCHS):
        total = 0.
        for batch in torch.randperm(len(x)).split(32):
            loss = F.cross_entropy(model(x[batch]), targets[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()*len(batch)
        losses.append(total/len(x))
    return model, losses


def summarize(dataset, data, models):
    rows, x, labels, choices = data
    groups = components(rows, dataset)
    labels = labels.numpy()
    values = {}
    orders = {"original": np.tile(np.arange(K), (len(rows),1))}
    for name, model in models.items():
        with torch.no_grad():
            orders[name] = np.argsort(-model(x).numpy(), axis=1, kind="stable")
    if dataset == "circo":
        positives = np.asarray([min(K,len(set(r["gt_img_ids"]))) for r in rows])
    for name, order in orders.items():
        hits = np.take_along_axis(labels, order, axis=1)
        if dataset == "circo":
            values[name] = (hits * hits.cumsum(1) / np.arange(1,K+1)).sum(1) / positives
        else:
            values[name] = hits[:,0].astype(float)
    metric = "mAP@10" if dataset == "circo" else "R@1"
    expected = [per_query(r, "circo")[metric] for r in rows] if dataset == "circo" else [
        int(r["target_rank"]==1) for r in rows]
    assert np.allclose(values["original"], expected)
    stats = {}
    for name, v in values.items():
        delta = v-values["original"]
        stats[name] = {"percent": 100 * float(v.mean()), "improved": int((delta>1e-10).sum()),
                       "worsened": int((delta < -1e-10).sum()), "comparison": paired_interval(delta, groups)}
    records = [{"query_id":r.get("id",r.get("query_id")), "candidates":c, "order_zero_based":{
        name:order[i].tolist() for name,order in orders.items()}, "metric":{n:float(v[i]) for n,v in values.items()}}
        for i,(r,c) in enumerate(zip(rows,choices))]
    save(OUT / f"{dataset}_rankings.json", records)
    return {"n": len(rows), "positive_in_ten":int(labels.any(1).sum()), "metric":metric,"methods":stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    cache = read(DEV / "run.json")["cache_key"]
    gallery = load_tensor(ROOT / "cache" / cache / "features.pt")
    dev, train_x, train_labels, train_choices = ma_data(DEV, gallery, training=True)
    split = read(RESULTS / "frozen_split.json")
    assert {r["query_id"] for r in dev} == set(split["development_ids"])
    meta = {"training_queries":len(dev), "training_families":len(set(components(dev,"macir-heldout"))),
            "training_queries_with_target":int(train_labels.any(1).sum()),
            "training_pool_images":len({r[k] for r in dev for k in ("reference_image","target_image")}),
            "k":K, "absolute_features":FEATURES,"additional_inputs":"per-shortlist centered/scaled copies",
            "seeds":list(SEEDS),"default_seed":SEEDS[0],"epochs":EPOCHS,"device":"CPU"}
    models = {}
    training = {}
    for kind in ("linear","mlp"):
        for seed in SEEDS:
            name = f"{kind}_{seed}"
            path = OUT / (name + ".pt")
            if not args.evaluate_only:
                start = time.perf_counter()
                model, losses = fit(kind, seed, train_x, train_labels)
                training[name] = {"parameters":sum(p.numel() for p in model.parameters()),
                                  "fit_seconds":time.perf_counter()-start,"loss_by_epoch":losses}
                torch.save(model.state_dict(),path)
            restored = Ranker(kind)
            restored.load_state_dict(load_tensor(path))
            models[name] = restored.eval()
    if not args.evaluate_only:
        save(OUT / "training.json", {"protocol":meta,"runs":training})
    hold = ma_data(HOLD, gallery)
    train_images = {r[k] for r in dev for k in ("reference_image","target_image")}
    hold_images = {r[k] for r in hold[0] for k in ("reference_image","target_image")}
    assert all(set(c).issubset(train_images) for c in train_choices)
    assert train_images.isdisjoint(hold_images)
    def family(n):
        return n.split("_edit_")[0] if "_edit_" in n else Path(n).stem
    assert {family(n) for n in train_images}.isdisjoint({family(n) for n in hold_images})
    def digests(images):
        return {hashlib.sha256((ROOT / "data/MACIR_dataset/images" / n).read_bytes()).digest() for n in images}
    assert digests(train_images).isdisjoint(digests(hold_images))
    summary = {k:summarize(k,v,models) for k,v in [("macir-heldout",hold),("circo",circo_data())]}
    save(OUT / "summary.json",summary)
    print(meta)
    for dataset, result in summary.items():
        print(dataset, {k:round(v["percent"],3) for k,v in result["methods"].items()})


if __name__ == "__main__":
    main()
