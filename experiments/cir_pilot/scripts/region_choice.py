"""Blind object-guided region selection on the original candidates."""
import hashlib
import json
from pathlib import Path

import numpy as np

from prepare_semantic_change import OUT as PREVIOUS
from score_directional_change import read, save


OUT = PREVIOUS.parent / "对象选框与场景保留_20261123"
SPLITS = ("fisd", "dev", "holdout")
GRID = [(x, y, x + .5, y + .5) for y in (0., .25, .5) for x in (0., .25, .5)]
CONTEXT_WEIGHT = 2.
IMAGE_DIR = PREVIOUS.parents[1] / "data/MACIR_dataset/images"


def prior_feature_file(split):
    return PREVIOUS / ("embeddings.npz" if split == "dev" else f"embeddings_{split}.npz")


def index_file(split):
    return prior_feature_file(split).with_stem(prior_feature_file(split).stem + "_index").with_suffix(".json")


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def freeze():
    OUT.mkdir(exist_ok=True)
    sources = [index_file(s) for s in SPLITS]
    sources += [PREVIOUS / f"{prefix}_{s}.{ext}" for s in SPLITS
                for prefix, ext in (("text", "npz"), ("parsed", "json"))]
    sources += [PREVIOUS / "dev_calibration.json", PREVIOUS / "clip_extraction_plan.json"]
    plan = {
        "scope": "All 292 MA-CIR development queries, 1621 previously observed MA-CIR held-out queries, and all 200 previously observed FISD change pairs, including ties. The FISD bowling example motivated this follow-up. No new test set.",
        "proposals": ["the previously frozen pairwise maximum pixel-difference box", *GRID],
        "selector": "Maximize the mean of reference crop / old word similarity and candidate crop / new word similarity over the available roles. Ties prefer the original box, then grid row and column. Apply the same normalized box before and after.",
        "local_score": "At the selected box use the previous signed CLIP change: 10 * mean(candidate minus reference for the new word, reference minus candidate for the old word). Keep global score and previous family-out-of-fold or transfer coefficients.",
        "preservation": "For each image, paste CLIP mean RGB (123,117,104) over the entire chosen box, flooring left/top and ceiling right/bottom. Resize the remaining full frame to 224x224 with bicubic interpolation, then use the same pretrained CLIP. Add 2 * (cos(masked reference, masked candidate) - 1) only for queries with parsed roles. No new parameter fitting.",
        "controls": ["use fixed center grid cell for the signed local term", "select windows using cyclically displaced object prompts inside the same operation and role-availability group, then score with the real prompts", "same preservation weight and full-frame resize, with no occlusion"],
        "scoring": "Fixed previous candidate sets, Qwen, global embeddings, geometry and score weights. MA R@1/5/10, FISD strict wins and ties. Report pairwise correct-to-incorrect / incorrect-to-correct and per-source-family paired bootstrap intervals. Pair identities/labels are read by evaluation only. Report the bowling example regardless of outcome.",
        "inputs_sha256": {p.name: digest(p) for p in sources},
        "previous_model_sha256": read(PREVIOUS / "clip_extraction_plan.json")["model_sha256"],
    }
    path = OUT / "protocol.json"
    if path.exists():
        assert read(path) == json.loads(json.dumps(plan)), "Method or inputs changed"
    else:
        save(path, plan)
    return digest(path)


def save_arrays(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)


def load_blind(split):
    index = read(index_file(split))
    lookup = {str(r["qid"]): r for r in read(PREVIOUS / f"parsed_{split}.json")}
    roles = [lookup[str(q)] for q in index["query_ids"]]
    with np.load(PREVIOUS / f"text_{split}.npz") as data:
        prompts = dict(zip(data["prompts"].tolist(), data["features"]))
    assert all(len(row) == (2 if split == "fisd" else 10) for row in index["candidates"])
    return index, roles, prompts


def rotated_roles(roles):
    control = list(roles)
    groups = {}
    for i, r in enumerate(roles):
        groups.setdefault((r["operation"], bool(r["old"]), bool(r["new"])), []).append(i)
    for group in groups.values():
        for i, j in zip(group, group[1:] + group[:1]):
            control[i] = roles[j]
    return control


def choose(ref, candidate, role, prompts):
    match = np.zeros(ref.shape[:2], np.float32)
    if role["old"]:
        match += np.einsum("kvd,d->kv", ref, prompts[role["old"]])
    if role["new"]:
        match += np.einsum("kvd,d->kv", candidate, prompts[role["new"]])
    return match.argmax(axis=1)


def select_regions(split, index, roles, prompts, gallery):
    k = len(index["candidates"][0])
    shape = (len(roles), k)
    rotated = rotated_roles(roles)
    names = ("noun", "rotated", "center")
    local = {name: np.zeros(shape, np.float64) for name in names}
    choices = {name: np.zeros(shape, np.int8) for name in names}
    full = np.zeros(shape, np.float64)
    boxes = np.array(index["boxes_xyxy_norm"])
    arrays = np.load(prior_feature_file(split))
    try:
        anchors_ref, anchors_cand = arrays["local_ref"], arrays["local_candidate"]
    finally:
        arrays.close()
    for i, role in enumerate(roles):
        available = int(bool(role["old"])) + int(bool(role["new"]))
        if not available:
            continue
        reference = gallery[index["references"][i]]
        candidates = np.stack([gallery[name] for name in index["candidates"][i]])
        ref = np.concatenate((anchors_ref[i, :, None], np.broadcast_to(reference[:9], (k, 9, 768))), axis=1)
        cand = np.concatenate((anchors_cand[i, :, None], candidates[:, :9]), axis=1)
        choices["noun"][i] = choose(ref, cand, role, prompts)
        choices["rotated"][i] = choose(ref, cand, rotated[i], prompts)
        choices["center"][i] = 5
        term = (prompts.get(role["new"], 0.) - prompts.get(role["old"], 0.)) / np.float32(available)
        delta = 10. * (np.einsum("kvd,d->kv", cand, term).astype(float) -
                       np.einsum("kvd,d->kv", ref, term).astype(float))
        for name in names:
            local[name][i] = delta[np.arange(k), choices[name][i]]
        full[i] = np.einsum("kd,d->k", candidates[:, 9], reference[9])
        selected = choices["noun"][i]
        switches = selected > 0
        boxes[i, switches] = np.asarray(GRID)[selected[switches] - 1]
    return {**{f"local_{n}": v for n, v in local.items()}, **{f"choice_{n}": v for n, v in choices.items()},
            "boxes": boxes, "full_cos": full}
