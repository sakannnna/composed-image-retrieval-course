"""Matched-step test of training with built-in ImageGen edits from new real references."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from score_directional_change import read, save
from summarize_validation_statistics import components, paired_interval
from train_lincir_adapter import (BATCH, CLIP, EPOCHS, LR, RANK, ROOT, TEMPERATURE,
                                  Retriever, circo, fit, gallery_data, ma_inputs)

DATA = ROOT / "data/natural_synthetic_20261125"
FASHION = ROOT / "data/fashioniq_dress_val"
OUT = ROOT / "results/合成训练对照_20261125"
PLAN = read(OUT / "protocol.json")
SEEDS = PLAN["training"]["seeds"]
ARMS = ("A", "B")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature():
    files = [OUT / "protocol.json", DATA / "design.json", DATA / "visual_review.json",
             DATA / "queries.json", DATA / "board_hashes.json"]
    return {path.name: sha(path) for path in files}


@torch.inference_mode()
def encode_photos(paths):
    model = CLIPVisionModelWithProjection.from_pretrained(
        CLIP, local_files_only=True, torch_dtype=torch.float16).eval().cuda()
    processor = CLIPImageProcessor.from_pretrained(CLIP, local_files_only=True)
    output = []
    for start in range(0, len(paths), 32):
        images = []
        for p in paths[start:start + 32]:
            with Image.open(p) as image:
                images.append(image.convert("RGB"))
        pixels = processor(images=images, return_tensors="pt").pixel_values.cuda().half()
        vectors = model(pixel_values=pixels).image_embeds.float().cpu()
        if not torch.isfinite(vectors).all():
            raise RuntimeError("Nonfinite image features")
        output.append(vectors)
        if (start + 32) % 1024 == 0:
            print("Encoded", start + 32, "/", len(paths), flush=True)
    return torch.cat(output)


def fashion_features():
    manifest_bytes = (FASHION / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    ids = manifest["ids"]
    paths = [FASHION / "images" / (n + ".jpg") for n in ids]
    hashes = [manifest["photos"][n]["sha256"] for n in ids]
    assert hashes == [sha(p) for p in paths]
    path = ROOT / "cache/fashioniq_dress_val_vitl14.pt"
    frozen_model = {n: sha(CLIP / n) for n in ("config.json", "preprocessor_config.json")}
    frozen_model["weights"] = sha(CLIP / "model.safetensors") if (CLIP / "model.safetensors").exists() else sha(CLIP / "pytorch_model.bin")
    known = {}
    if path.exists():
        previous = torch.load(path, map_location="cpu", weights_only=True)
        if previous.get("model") == frozen_model:
            known = dict(zip(previous["hashes"], previous["raw"]))
    missing = [i for i, h in enumerate(hashes) if h not in known]
    if missing:
        print("New product photos to encode", len(missing), flush=True)
        fresh = encode_photos([paths[i] for i in missing])
        known.update(zip([hashes[i] for i in missing], fresh))
    vectors = torch.stack([known[h] for h in hashes])
    assert vectors.shape == (len(ids), 768) and torch.isfinite(vectors).all()
    temp = path.with_suffix(".tmp")
    torch.save({"manifest": hashlib.sha256(manifest_bytes).hexdigest(), "ids": ids, "hashes": hashes,
                "model": frozen_model, "raw": vectors}, temp)
    temp.replace(path)
    print("FashionIQ features ready", len(ids), flush=True)


def natural_auxiliary(model, rows):
    names = sorted({r["target"] for r in rows})
    hashes = {r["target"]: r["sha256"] for r in rows}
    assert all(sha(DATA / n) == hashes[n] for n in names)
    raw = encode_photos([DATA / n for n in names])
    edits = dict(zip(names, F.normalize(raw.cuda(), dim=-1)))
    q_data = ROOT / "data/circo"
    info = read(q_data / "COCO2017_unlabeled/annotations/image_info_unlabeled2017.json")["images"]
    loc = {im["id"]: i for i,im in enumerate(info)}
    cache = read(ROOT / "results/circo/run.json")["cache_key"]
    photos = np.load(ROOT / "cache" / ("circo_" + cache) / "features.npy", mmap_mode="r")
    reference = torch.from_numpy(photos[[loc[r["family"]] for r in rows]])
    x, eos = model.prefix(reference, [r["text"] for r in rows])
    choices = torch.stack([torch.stack((edits[r["target"]], edits[r["foil"]])) for r in rows])
    return {"x": x, "eos": eos, "choices": choices}


def training_pairs(dev, count):
    # Deterministic, one reciprocal pair per distinct original source family.
    # Each instruction's alternative must be a different annotated edit.
    by_reference = defaultdict(list)
    for i, row in enumerate(dev["rows"]):
        by_reference[row["reference_image"]].append(i)
    rng = random.Random(20261125)
    references = sorted(by_reference)
    rng.shuffle(references)
    used_families, selections = set(), []
    for ref in references:
        indices = by_reference[ref]
        family = str(dev["family"][indices[0]])
        if family in used_families:
            continue
        text = {i: dev["rows"][i]["relative_caption"].strip().casefold() for i in indices}
        targets = {i: dev["rows"][i]["target_image"] for i in indices}
        positives = defaultdict(set)
        for i in indices:
            positives[text[i]].add(targets[i])
        pairs = [(i, j) for pos,i in enumerate(indices) for j in indices[pos + 1:]
                 if text[i] != text[j] and targets[j] not in positives[text[i]] and targets[i] not in positives[text[j]]]
        if pairs:
            i, j = rng.choice(pairs)
            selections.extend([(i, j), (j, i)])
            used_families.add(family)
        if len(selections) == count:
            return selections
    raise RuntimeError("Too few distinct MA-CIR training families with reciprocal annotated edits")


def model_digest(weights):
    h = hashlib.sha256()
    for key in sorted(weights):
        h.update(key.encode())
        h.update(weights[key].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def training_pair_hits(model, auxiliary):
    query = model.predict(auxiliary["x"], auxiliary["eos"])
    scores = (query[:,None] * auxiliary["choices"]).sum(dim=-1)
    return int((scores[:,0] > scores[:,1]).sum())


@torch.inference_mode()
def text_only_diagnostic():
    """Check whether the generated two-way training questions require the reference."""
    rows = read(DATA / "queries.json")
    model = Retriever()
    aux = natural_auxiliary(model, rows)
    tokens = model.tokenizer([r["text"] for r in rows], padding=True, truncation=True,
                             max_length=77, return_tensors="pt").to("cuda")
    text_only = F.normalize(model.text(**tokens).text_embeds.float(), dim=-1)
    frozen = model.predict(aux["x"], aux["eos"])
    margins = {}
    for name, query in (("text_only", text_only), ("frozen_lincir", frozen)):
        scores = (query[:, None] * aux["choices"]).sum(dim=-1)
        margins[name] = (scores[:, 0] - scores[:, 1]).tolist()
    cases = [{**{k: r[k] for k in ("family","text","target","foil")},
              **{name: v[i] for name,v in margins.items()}} for i,r in enumerate(rows)]
    summary = {}
    for name, v in margins.items():
        missed_families = {r["family"] for r in cases if r[name] <= 0}
        summary[name] = {"strict_hits": sum(x > 0 for x in v), "both_correct_families":
                         len({r["family"] for r in rows}) - len(missed_families)}
    save(OUT / "training_questions_diagnostic.json", {"summary": summary, "rows": cases})
    print("Generated training questions, strict pair choices", summary, flush=True)


def train():
    start = time.perf_counter()
    setup = PLAN["training"]
    assert (RANK, LR, BATCH, EPOCHS, TEMPERATURE) == (setup["rank"], setup["lr"], setup["batch_max"],
                                                      setup["epochs"], setup["temperature"])
    rows = read(DATA / "queries.json")
    assert len(rows) >= 2 and len(rows) == 2 * len({r["family"] for r in rows})
    model = Retriever()
    names, raw = gallery_data()
    gallery = F.normalize(raw.cuda(), dim=-1)
    dev = ma_inputs("dev", model, names, raw)
    original = model.predict(dev["x"], dev["eos"])
    assert len(dev["qids"]) == 292 and F.cosine_similarity(original, dev["baseline"]).min() > .99999
    pairs = training_pairs(dev, len(rows))
    left = torch.tensor([i for i,_ in pairs], device="cuda")
    right = torch.tensor([j for _,j in pairs], device="cuda")
    real_choices = torch.stack((gallery[dev["target"][left]], gallery[dev["target"][right]]), dim=1)
    auxiliary = {"A": {"x": dev["x"][left], "eos": dev["eos"][left], "choices": real_choices},
                 "B": natural_auxiliary(model, rows)}
    save(OUT / "control_pairs.json", [{"qid": dev["qids"][i], "foil_qid": dev["qids"][j],
        "source": dev["rows"][i]["reference_image"], "family": str(dev["family"][i]),
        "text": dev["rows"][i]["relative_caption"], "target": dev["rows"][i]["target_image"],
        "foil": dev["rows"][j]["target_image"]} for i,j in pairs])
    sig = signature()
    records = {}
    for seed in SEEDS:
        folder = OUT / str(seed)
        folder.mkdir(exist_ok=True)
        model.seed = seed
        log = {}
        for arm in ARMS:
            model.reset()
            init = model_digest(model.checkpoint())
            before = training_pair_hits(model, auxiliary["B"])
            record = fit(model, dev, gallery, np.arange(len(dev["qids"])), "ordinary", auxiliary=auxiliary[arm])
            steps = record["step_sizes_main_auxiliary"]
            assert len(steps) == 78 and np.sum(steps, axis=0).tolist() == [292 * EPOCHS, len(rows) * EPOCHS]
            weights = model.checkpoint()
            path = folder / f"{arm}.pt"
            torch.save({"weights": weights, "seed": seed, "arm": arm, "signature": sig}, path)
            log[arm] = {**record, "initial_weights_sha256": init, "final_weights_sha256": model_digest(weights),
                        "checkpoint_sha256": sha(path), "generated_pairs_correct_before": before,
                        "generated_pairs_correct_after": training_pair_hits(model, auxiliary["B"])}
            print("Trained", seed, arm, "steps", len(steps), "last loss", round(record["loss"][-1],4), flush=True)
        assert log["A"]["step_sizes_main_auxiliary"] == log["B"]["step_sizes_main_auxiliary"]
        assert log["A"]["initial_weights_sha256"] == log["B"]["initial_weights_sha256"]
        records[str(seed)] = log
    save(OUT / "training.json", {"signature": sig, "changed_parameters": sum(p.numel() for p in model.trainables().values()),
         "main_queries": 292, "auxiliary_queries": len(rows), "fit_seconds": time.perf_counter()-start,
         "runs": records})


@torch.inference_mode()
def rank_single(query, gallery, ref, target):
    ranks, winners = [], []
    for start in range(0, len(query), 64):
        scores = (query[start:start+64] @ gallery.T).cpu().numpy()
        assert np.isfinite(scores).all()
        row = np.arange(len(scores))
        scores[row, ref[start:start+len(row)]] = -np.inf
        order = np.argsort(-scores, axis=1, kind="stable")
        target_mask = order == target[start:start+len(row), None]
        ranks.extend((target_mask.argmax(axis=1)+1).tolist())
        winners.extend(order[:,0].tolist())
    return {"ranks": ranks, "top1_columns": winners,
            "hits": {str(k): int((np.asarray(ranks) <= k).sum()) for k in (1,10,50)}}


def load_fashion(model):
    manifest = read(FASHION / "manifest.json")
    cache = torch.load(ROOT / "cache/fashioniq_dress_val_vitl14.pt", map_location="cpu", weights_only=True)
    assert cache["ids"] == manifest["ids"] and cache["manifest"] == sha(FASHION / "manifest.json")
    raw = cache["raw"]
    loc = {v: i for i,v in enumerate(cache["ids"])}
    all_queries = read(FASHION / "cap.dress.val.json")
    rows = [all_queries[i] for i in manifest["query_indices"]]
    refs = np.array([loc[r["candidate"]] for r in rows])
    tgts = np.array([loc[r["target"]] for r in rows])
    texts = [" and ".join(c.strip().rstrip(" .,!?:;").strip() for c in row["captions"]) for row in rows]
    assert not (refs == tgts).any() and all(texts)
    x, eos = model.prefix(raw[refs], texts)
    return {"x": x, "eos": eos, "query_ids": manifest["query_indices"], "ref": refs, "target": tgts,
            "rows": rows, "gallery": F.normalize(raw.cuda(), dim=-1), "gallery_ids": cache["ids"]}


def check_split(dev, hold, fashion):
    assert not set(dev["family"]) & set(hold["family"])
    ma_names = {r[k] for r in dev["rows"] for k in ("reference_image","target_image")}
    natural = read(DATA / "queries.json")
    synth_names = {r[k] for r in natural for k in ("reference","target")}
    train_paths = [ROOT/"data/MACIR_dataset/images"/n for n in sorted(ma_names)] + [DATA/n for n in sorted(synth_names)]
    train_hashes = {sha(p) for p in train_paths}
    f_manifest = read(FASHION / "manifest.json")
    delivery_hashes = {v["sha256"] for v in f_manifest["photos"].values()}
    assert not train_hashes & delivery_hashes
    anns = read(ROOT / "data/circo/annotations/val.json")
    label_ids = {v for r in anns for v in [r["reference_img_id"], r["target_img_id"], *r["gt_img_ids"]]}
    source_ids = {r["family"] for r in natural}
    assert not label_ids & source_ids
    old_examples = read(ROOT / "results/自然图库新题/queries.json")
    old_image_ids = {r[k] for r in old_examples for k in ("reference","positive")}
    assert not old_image_ids & source_ids
    summary = {"MA_dev_families": len(set(dev["family"])), "MA_heldout_families": len(set(hold["family"])),
               "MA_family_overlap": 0, "CIRCO_annotated_reference_or_positive_overlap_with_synthetic_sources": 0,
               "CIRCO_full_gallery_includes_training_source_distractors": len(source_ids),
               "prior_five_natural_examples_image_overlap": 0,
               "FashionIQ_train_image_byte_overlap": 0, "training_image_unique_hashes": len(train_hashes),
               "fashion_gallery_ids": len(fashion["gallery_ids"]), "fashion_image_unique_hashes": len(delivery_hashes)}
    save(OUT / "split_audit.json", summary)


@torch.no_grad()
def evaluate():
    training = read(OUT / "training.json")
    assert training["signature"] == signature() and set(training["runs"]) == {str(s) for s in SEEDS}
    model = Retriever()
    fashion = load_fashion(model)
    ma_names, ma_raw = gallery_data()
    ma_gallery = F.normalize(ma_raw.cuda(), dim=-1)
    dev = ma_inputs("dev", model, ma_names, ma_raw)
    hold = ma_inputs("holdout", model, ma_names, ma_raw)
    check_split(dev, hold, fashion)
    del dev
    ma_ref, ma_target = hold["ref"].cpu().numpy(), hold["target"].cpu().numpy()
    original = rank_single(model.predict(fashion["x"],fashion["eos"]),fashion["gallery"],fashion["ref"],fashion["target"])
    save(OUT / "fashion_original.json", original)
    original_ma = rank_single(hold["baseline"],ma_gallery,ma_ref,ma_target)
    assert original_ma["ranks"] == [r["target_rank"] for r in hold["rows"]]
    save(OUT / "ma_original.json",original_ma)
    save(OUT / "query_order.json", {"fashion": fashion["query_ids"], "ma": hold["qids"], "ma_gallery": ma_names})
    summary = {}
    primary_deltas = []
    for seed in SEEDS:
        folder = OUT / str(seed)
        weights, output = {}, {}
        for arm in ARMS:
            path = folder / f"{arm}.pt"
            assert sha(path) == training["runs"][str(seed)][arm]["checkpoint_sha256"]
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            assert checkpoint["arm"] == arm and checkpoint["seed"] == seed and checkpoint["signature"] == signature()
            weights[arm] = checkpoint["weights"]
            model.restore(weights[arm])
            ranks = rank_single(model.predict(fashion["x"],fashion["eos"]),fashion["gallery"],fashion["ref"],fashion["target"])
            ma = rank_single(model.predict(hold["x"],hold["eos"]),ma_gallery,ma_ref,ma_target)
            save(folder / f"fashion_{arm}.json", ranks)
            save(folder / f"ma_{arm}.json", ma)
            output[arm] = {"fashion_hits": ranks["hits"], "ma_hits": ma["hits"]}
        circo(model, weights, folder)
        cm = read(folder / "circo.json")
        a,b = [np.array(read(folder / f"fashion_{arm}.json")["ranks"]) <= 10 for arm in ARMS]
        for arm in ARMS:
            output[arm]["circo_map10"] = cm[arm]["10"]
        output["gains_at_10"] = int((b & ~a).sum())
        output["losses_at_10"] = int((a & ~b).sum())
        primary_deltas.append(b.astype(float)-a)
        summary[str(seed)] = output
        print("Evaluated", seed, output, flush=True)
    groups = components([{"reference_img_id":r["candidate"],"gt_img_ids":[r["target"]]} for r in fashion["rows"]], "fashion")
    interval = paired_interval(np.mean(primary_deltas,axis=0), groups, seed=20261125)
    save(OUT / "summary.json", {"runs": summary, "original": {"fashion_hits":original["hits"],
         "ma_hits":original_ma["hits"], "circo_map10":cm["original"]["10"]}, "paired_primary":interval,
         "fashion_gallery_size":len(fashion["gallery"]),"fashion_queries":len(groups),
         "ma_queries":len(hold["qids"]),"circo_queries":220,"fashion_manifest_sha256":sha(FASHION/"manifest.json")})
    print("Primary R@10 change", interval, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("features", "train", "evaluate", "diagnose"))
    stage = cli.parse_args().stage
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    {"features":fashion_features, "train":train, "evaluate":evaluate, "diagnose":text_only_diagnostic}[stage]()
