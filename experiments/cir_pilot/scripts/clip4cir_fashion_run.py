"""Evaluate the released FashionIQ RN50x4_fullft CLIP and Combiner checkpoints."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor/clip4cir"
sys.path[:0] = [str(VENDOR / "src"), str(VENDOR / "openai_clip")]
from clip import tokenize
from clip.model import build_model
from combiner import Combiner
from data_utils import targetpad_transform
from utils import element_wise_sum

OUT = ROOT / "results/开源模型实测_20261126/clip4cir"
WEIGHTS = ROOT / "weights/clip4cir"
FASHION = ROOT / "data/fashioniq_dress_val"
BROAD = ROOT / "data/broad_edits_replication_20261125"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def read(path):
    return json.loads(path.read_bytes())


def write(name, value):
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_models():
    cp = WEIGHTS / "fiq_clip_RN50x4_fullft.pt"
    cb = WEIGHTS / "fiq_comb_RN50x4_fullft.pt"
    clip_state = torch.load(cp, map_location="cpu", weights_only=True)
    model = build_model(clip_state["CLIP"]).float().to(DEVICE).eval()
    del clip_state
    state = torch.load(cb, map_location="cpu", weights_only=True)["Combiner"]
    proj, dim = state["image_projection_layer.weight"].shape
    hidden = state["combiner_layer.weight"].shape[0]
    combiner = Combiner(dim, proj, hidden).eval()
    combiner.load_state_dict(state)
    combiner.to(DEVICE)
    assert model.visual.output_dim == dim
    return model, combiner, {p.name: sha(p) for p in (cp, cb)}


def image_features(model, paths):
    preprocess = targetpad_transform(1.25, model.visual.input_resolution)
    features = []
    for start in range(0, len(paths), 12):
        batch = []
        for path in paths[start:start+12]:
            with Image.open(path) as image:
                batch.append(preprocess(image))
        features.append(model.encode_image(torch.stack(batch).to(DEVICE)).cpu())
        if start and start % 600 == 0:
            print("Indexed images", start, "/", len(paths), flush=True)
    result = torch.cat(features)
    assert torch.isfinite(result).all()
    return result


def queries(model, combiner, images, refs, captions):
    features = []
    sums = []
    upstream_sums = []
    for start in range(0, len(refs), 32):
        texts = tokenize(captions[start:start+32]).to(DEVICE)
        visual = images[refs[start:start+32]].to(DEVICE)
        text_features = model.encode_text(texts)
        query = combiner.combine_features(visual, text_features)
        sums.append(F.normalize(F.normalize(visual) + F.normalize(text_features)).cpu())
        upstream_sums.append(element_wise_sum(visual, text_features).cpu())
        features.append(F.normalize(query).cpu())
    result = torch.cat(features)
    assert torch.isfinite(result).all()
    return result, torch.cat(sums), torch.cat(upstream_sums)


def score_fashion(model, combiner):
    manifest = read(FASHION / "manifest.json")
    names = manifest["ids"]
    positions = {v: i for i, v in enumerate(names)}
    assert len(positions) == len(names) == 3817
    original = read(FASHION / "cap.dress.val.json")
    indices = manifest["query_indices"]
    assert len(indices) == len(set(indices)) == 2017
    rows = [original[i] for i in indices]
    gallery = image_features(model, [FASHION / "images" / (n+".jpg") for n in names])
    refs = [positions[q["candidate"]] for q in rows]
    text = [" and ".join(cap.strip().rstrip(" .,!?:;").strip() for cap in q["captions"]) for q in rows]
    vectors, sums, upstream_sums = queries(model, combiner, gallery, refs, text)
    index = F.normalize(gallery)
    sim = (vectors @ index.T).numpy()
    targets = np.array([positions[q["target"]] for q in rows])
    author_text = [" and ".join((c1.strip(".?, ").capitalize(), c2.strip(".?, ")))
                   for c1, c2 in (q["captions"] for q in rows)]
    different = (tokenize(text) != tokenize(author_text)).any(dim=1).nonzero().flatten().tolist()
    author_scores = sim.copy()
    if different:
        author_vec, _, _ = queries(model, combiner, gallery, [refs[i] for i in different],
                                   [author_text[i] for i in different])
        author_scores[different] = (author_vec @ index.T).numpy()
    author_order = np.argsort(-author_scores, axis=1, kind="stable")
    ref_included = np.argmax(author_order == targets[:, None], axis=1) + 1
    ranks = save_ranks("ranks.json", sim, refs, targets, indices, rows, names)
    sum_ranks = save_ranks("sum_ranks.json", (sums @ index.T).numpy(), refs, targets, indices, rows, names)
    raw_ranks = save_ranks("native_sum_ranks.json", (upstream_sums @ index.T).numpy(), refs, targets, indices, rows, names)
    return {name: {str(k): int(np.sum(r <= k)) for k in (1, 10, 50)}
            for name, r in (("exclude_reference", ranks), ("include_reference_author_text", ref_included),
                            ("equal_sum_exclude_reference", sum_ranks), ("native_sum_exclude_reference", raw_ranks))}


def save_ranks(filename, sim, refs, targets, indices, rows, names):
    sim[np.arange(len(refs)), refs] = -np.inf
    order = np.argsort(-sim, axis=1, kind="stable")
    ranks = np.argmax(order == targets[:, None], axis=1) + 1
    result = []
    for j, (i, row) in enumerate(zip(indices, rows, strict=True)):
        top = [names[k] for k in order[j, :10]]
        assert row["candidate"] not in top and ((row["target"] in top) == (ranks[j] <= 10))
        result.append(dict(query_index=i, reference=row["candidate"], target=row["target"],
                           rank=int(ranks[j]), top10=top))
    write(filename, result)
    return ranks


def score_broad(model, combiner):
    rows = read(BROAD / "queries.json")
    names = sorted({r["reference"] for r in rows})
    assert len(names) == 48 and len(rows) == 144
    cols = {n:i for i,n in enumerate(names)}
    gallery = image_features(model, [BROAD/"images"/n for n in names])
    combined, sums, upstream_sums = queries(model, combiner, gallery, [cols[r["reference"]] for r in rows], [r["instruction"] for r in rows])
    for filename, vectors in (("broad_scores.json", combined), ("sum_broad_scores.json", sums),
                              ("native_sum_broad_scores.json", upstream_sums)):
        sim = vectors @ F.normalize(gallery).T
        write(filename, [dict(qid=r["qid"], candidates=r["candidates"],
              scores=[float(sim[i, cols[n]]) for n in r["candidates"]]) for i,r in enumerate(rows)])


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    start = time.perf_counter()
    model, combiner, hashes = load_models()
    score_broad(model, combiner)
    print("Verified 144 three-choice forward passes", flush=True)
    metrics = score_fashion(model, combiner)
    write("summary.json", dict(model="CLIP4Cir FashionIQ supervised RN50x4_fullft",
          gallery_count=3817, query_count=2017, metrics=metrics, sha256=hashes,
          input_resolution=model.visual.input_resolution, precision="upstream build_model then FP32 eval",
          feature_dim=model.visual.output_dim, code_license="MIT", source="https://github.com/ABaldrati/CLIP4Cir",
          fashioniq_training=True, code_commit="56bb547909d57bd8b5d2ef7ba55149962f77d482",
          clip_commit="d05afc436d78f1c48dc0dbf8e5980a9d471f35f6",
          combining_functions={"combiner": "released FashionIQ Combiner",
                               "sum": "normalize(normalize(image) + normalize(text))",
                               "native_sum": "upstream element_wise_sum, normalize(image + text)"},
          historical_weights_readme="https://github.com/ABaldrati/CLIP4Cir/tree/6969561",
          source_weights_folder="https://drive.google.com/drive/folders/1BPE33_XSm33Min0OaGW2Sl9rcddZ-WF-",
          elapsed_seconds=time.perf_counter()-start))
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
