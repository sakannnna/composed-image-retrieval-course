"""Measure retrieval with known edit regions using frozen LinCIR and fixed candidates."""
from collections import defaultdict
import hashlib

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from broad_edit_probe import ROOT, read, write
from fiveway_model import parse
from train_lincir_adapter import CLIP, Retriever
from summarize_validation_statistics import paired_interval

OUT = ROOT / "results/局部区域上限对照_20261126"
FIVE = ROOT / "data/fiveway_replacement_20261125"
BROAD = ROOT / "data/broad_edits_replication_20261125"
BOXES = {
    "helmet": [(0.12,0.08,0.86,0.74), (0.12,0.08,0.86,0.74)],
    "cushion": [(0.23,0.13,0.84,0.70), (0.23,0.13,0.84,0.70)],
    "bakery": [(0.02,0.30,0.70,0.89), (0.69,0.32,0.98,0.91)],
    "music": [(0.15,0.20,0.74,0.80), (0.75,0.15,0.96,0.83)],
    "mirror": [(0.08,0.06,0.92,0.90), (0.00,0.00,0.20,0.94)],
    "clock": [(0.36,0.13,0.65,0.73), (0.22,0.10,0.39,0.71)],
    "toolbox": [(0.21,0.54,0.84,0.80), (0.18,0.015,0.86,0.70)],
    "fan": [(0.13,0.18,0.87,0.78), (0.06,0.015,0.95,0.93)],
}
VIEWS = ("whole", "crop", "control_crop", "mask", "control_mask")
SCORE_MODES = (*VIEWS, "candidate_crop_only", "reference_crop_only")
MEAN_RGB = (123, 117, 104)


def tasks():
    rows = []
    geometry = {r["scene"]: r for r in read(FIVE / "composite_geometry.json")}
    answers = read(FIVE / "answers.json")
    for r in read(FIVE / "queries.json"):
        if r["source"] != "composite" or r["family"] != "explicit":
            continue
        _, _, axis, side = parse(r["instruction"])
        centers = sorted(geometry[r["scene"]]["centers"][:2], key=lambda p: p[axis])
        boxes = [[x-88,y-88,x+88,y+88] for x,y in centers]
        names = [r["reference"], *r["candidates"]]
        rows.append(dict(r, cohort="composite", paths=[FIVE/"composites"/n for n in names],
                         region=boxes[side], control=boxes[1-side], target=answers[r["qid"]]["gold"]))
    assert len(rows) == 28 and len({r["scene"] for r in rows}) == 14
    answers = read(BROAD / "answers.json")
    canonical = {s["id"]:s for s in read(BROAD / "design.json")}
    image_scene = {n:s for s,d in read(BROAD / "provenance.json").items() for n in d["images"]}
    for r in read(BROAD / "queries.json"):
        scene = image_scene[r["reference"]]
        if scene not in BOXES:
            continue
        edit = r["instruction"].removesuffix(". Keep everything else the same.")
        matches = [i for i, phrases in enumerate(canonical[scene]["instructions"]) if edit in phrases]
        if not matches:
            continue
        axis, = matches
        names = [r["reference"], *r["candidates"]]
        paths = [BROAD/"images"/n for n in names]
        # Some generated boards have odd dimensions; apply relative coordinates to each tile.
        x0,y0,x1,y1 = BOXES[scene][axis]
        bw,bh = x1-x0,y1-y0
        rows.append(dict(r, cohort="multiedit", scene=scene, paths=paths, region=[x0,y0,x1,y1],
                         control=[(1-bw)/2,(1-bh)/2,(1+bw)/2,(1+bh)/2], attribute=canonical[scene]["types"][axis],
                         target=answers[r["qid"]]["target"]))
    assert len(rows) == 92 and len({r["qid"] for r in rows}) == len(rows)
    return rows


def view(path, row, mode):
    with Image.open(path) as source:
        im = source.convert("RGB")
    if mode != "whole":
        box = row["control" if mode.startswith("control") else "region"]
        if row["cohort"] == "multiedit":
            box = [round(x * im.size[i % 2]) for i,x in enumerate(box)]
        left, top, right, bottom = box
        assert 0 <= left < right <= im.width and 0 <= top < bottom <= im.height
        patch = im.crop(box)
        if mode.endswith("mask"):
            im = Image.new("RGB", im.size, MEAN_RGB)
            im.paste(patch, (left,top))
        else:
            im = patch
    side = max(im.size)
    return ImageOps.pad(im, (side,side), color=MEAN_RGB)


@torch.inference_mode()
def score(rows):
    imgs, indices = [], {}
    for row in rows:
        row["view_indices"] = {}
        for mode in VIEWS:
            ix = []
            for path in row["paths"]:
                img = view(path,row,mode)
                key = (img.size, hashlib.sha256(img.tobytes()).digest())
                if key not in indices:
                    indices[key] = len(imgs)
                    imgs.append(img.resize((224,224), Image.Resampling.BICUBIC))
                ix.append(indices[key])
            row["view_indices"][mode] = ix
    model = CLIPVisionModelWithProjection.from_pretrained(CLIP, local_files_only=True, torch_dtype=torch.float16).eval().cuda()
    proc = CLIPImageProcessor.from_pretrained(CLIP, local_files_only=True)
    features = []
    for start in range(0, len(imgs), 16):
        pixels = proc(images=imgs[start:start+16], return_tensors="pt").pixel_values.cuda().half()
        features.append(model(pixel_values=pixels).image_embeds.float().cpu())
    del model, imgs
    raw = torch.cat(features)
    model = Retriever()
    # Score each view separately with identical batching and unchanged instructions.
    queries = {}
    for mode in VIEWS:
        groups = [r["view_indices"][mode] for r in rows]
        x,e = model.prefix(raw[[g[0] for g in groups]], [r["instruction"] for r in rows])
        queries[mode] = model.predict(x,e).cpu()
    for mode in SCORE_MODES:
        ref_mode, candidate_mode = {
            "candidate_crop_only": ("whole", "crop"),
            "reference_crop_only": ("crop", "whole"),
        }.get(mode, (mode, mode))
        for r,q in zip(rows, queries[ref_mode], strict=True):
            g = r["view_indices"][candidate_mode]
            values = (F.normalize(raw[g[1:]], dim=-1) @ q).tolist()
            assert len(values) == len(r["candidates"]) and np.isfinite(values).all()
            r.setdefault("scores", {})[mode] = values
    for r in rows:
        r.pop("view_indices")
        r.pop("paths")


def report(rows):
    summary = {}
    for r in rows:
        pos = r["candidates"].index(r["target"])
        r["correct"], r["ties"] = {}, {}
        for view_name,v in r["scores"].items():
            r["ties"][view_name] = v.count(max(v)) > 1
            r["correct"][view_name] = v[pos] == max(v) and not r["ties"][view_name]
        if r["cohort"] == "composite":
            names = [r["reference"], *r["candidates"]]
            pixels = [view(FIVE/"composites"/n, r, "crop").tobytes() for n in names]
            r["local_pixel_audit"] = {
                "gold_has_unique_local_pixels": pixels[1:].count(pixels[pos + 1]) == 1,
                "all_top_local_pixels_identical_to_reference": {
                    mode: all(patch == pixels[0] for patch,s in zip(pixels[1:],v) if s == max(v))
                    for mode,v in r["scores"].items()
                },
            }
    for cohort in ("composite","multiedit"):
        subset = [r for r in rows if r["cohort"] == cohort]
        groups = [r["scene"] for r in subset]
        stats = {}
        for mode in SCORE_MODES:
            delta = [int(r["correct"][mode])-int(r["correct"]["whole"]) for r in subset]
            stats[mode] = dict(hits=sum(r["correct"][mode] for r in subset), ties=sum(r["ties"][mode] for r in subset),
                               wins=delta.count(1), losses=delta.count(-1), interval=paired_interval(delta,groups))
        by_scene = defaultdict(dict)
        for scene in sorted(set(groups)):
            for mode in SCORE_MODES:
                by_scene[scene][mode] = sum(r["correct"][mode] for r in subset if r["scene"] == scene)
        summary[cohort] = dict(n=len(subset), scenes=len(set(groups)), views=stats, by_scene=by_scene)
        if cohort == "composite":
            audits = [r["local_pixel_audit"] for r in subset]
            summary[cohort]["local_pixel_audit"] = {
                "gold_has_unique_local_pixels": sum(a["gold_has_unique_local_pixels"] for a in audits),
                "all_top_local_pixels_identical_to_reference": {
                    mode: sum(a["all_top_local_pixels_identical_to_reference"][mode] for a in audits)
                    for mode in SCORE_MODES
                },
            }
    write(OUT/"逐题分数.json",rows)
    write(OUT/"summary.json",summary)
    return summary


if __name__ == "__main__":
    tt = tasks()
    score(tt)
    for name,s in report(tt).items():
        print(name,s["n"],{k:v["hits"] for k,v in s["views"].items()})
