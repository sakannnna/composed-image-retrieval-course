"""Evaluate the new, visually checked add/replace pilot with the local LinCIR models."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPImageProcessor, CLIPModel

from train_lincir_adapter import (CLIP, OUT as WEIGHTS, ROOT, SEED, Retriever,
                                  check_ac_power, fit, gallery_data, ma_inputs, read, save)

DATA = ROOT / "data/new_edit_pilot_12"
OUT = ROOT / "results/新场景12组_20261124"
STATES = ("ref", "add", "replace_a", "replace_b")


def model_inputs(scene):
    a, b, c = scene["short_en"]
    new = scene["objects_en"][2]
    standard = [f"Add {new} and keep both the {a} and the {b}.",
                f"Replace the {a} with {new}.", f"Replace the {b} with {new}."]
    alternate = [f"Put {new} in the scene as an additional object.",
                 f"Take away the {a} and put {new} in its place.",
                 f"Take away the {b} and put {new} in its place."]
    return standard, alternate


def split_boards(folder):
    scenes = read(DATA / "scenes.json")
    image_dir = DATA / "images"
    image_dir.mkdir(exist_ok=True)
    source_meta = {}
    for scene in scenes:
        sid = scene["id"]
        board = folder / f"cirimg_nov24_{sid[1:]}.png"
        with Image.open(board) as im:
            w, h = im.size
            source_meta[sid] = {"width": w, "height": h, "source_sha256": hashlib.sha256(board.read_bytes()).hexdigest()}
            for k, state in enumerate(STATES):
                left, right = (k % 2) * w // 2, (k % 2 + 1) * w // 2
                top, bottom = (k // 2) * h // 2, (k // 2 + 1) * h // 2
                margin = max(4, round(min(right-left, bottom-top) * .012))
                crop = im.crop((left+margin, top+margin, right-margin, bottom-margin)).convert("RGB")
                crop.save(image_dir / f"{sid}_{state}.jpg", quality=94)
    save(DATA / "source_boards.json", source_meta)


def photo_features(scenes):
    model = CLIPModel.from_pretrained(CLIP, torch_dtype=torch.float16, local_files_only=True).eval().cuda()
    proc = CLIPImageProcessor.from_pretrained(CLIP, local_files_only=True)
    paths = [DATA / "images" / f"{s['id']}_{k}.jpg" for s in scenes for k in STATES]
    raw = []
    with torch.inference_mode():
        for start in range(0, len(paths), 8):
            check_ac_power()
            photos = []
            for path in paths[start:start+8]:
                with Image.open(path) as im:
                    photos.append(im.convert("RGB"))
            batch = proc(images=photos, return_tensors="pt").pixel_values
            raw.append(model.get_image_features(batch.cuda().half()).float().cpu())
    return torch.cat(raw)


def extra_checks(model, scenes, raw_new, exp, gallery, old_names, old_raw, old):
    pairs = read(ROOT / "results/对象选框与场景保留_20261123/operation_pairs_holdout.json")["pairs"]
    loc = {name: i for i, name in enumerate(old_names)}
    held = ma_inputs("holdout", model, old_names, old_raw)
    qi = {q:i for i,q in enumerate(held["qids"])}
    count, extra = len(old["rows"]), len(scenes)*3
    base = np.arange(count)
    rng = np.random.default_rng(SEED+3)
    groups = {op:[i for i,r in enumerate(old["rows"]) if r["condition_type"]==op] for op in ("add","replace")}
    replay = [rng.choice(groups["add" if i%3==0 else "replace"]) for i in range(extra)]
    transfer = {}
    for mode, extra_ix in (("replay", replay),("synthetic",count+np.arange(extra))):
        fit(model, exp, gallery, np.r_[base,extra_ix].astype(int), "sibling")
        q = model.predict(held["x"], held["eos"])
        scores = (q @ gallery[:len(old_names)].T).cpu().numpy()
        scores[np.arange(len(q)), held["ref"].tolist()] = -np.inf
        ranks = (np.argsort(-scores,axis=1,kind="stable")==held["target"].cpu().numpy()[:,None]).argmax(1)+1
        found = []
        for p in pairs:
            a,b = qi[p["add_id"]],qi[p["replace_id"]]
            x,y = loc[p["target_add"]],loc[p["target_replace"]]
            found.append(bool(scores[a,x]>scores[a,y] and scores[b,y]>scores[b,x]))
        transfer[mode] = dict(r1=int((ranks<=1).sum()),r10=int((ranks<=10).sum()),n=len(q),both=sum(found),
                              pairs=len(found),both_by_pair=found)
    # Ground object words with the original frozen CLIP. Only use information in
    # the current instruction, and the reference image for add operations.
    model.reset()
    def score_roles(ref, options, operation, new, removed):
        noun = options @ new
        if operation == "add":
            ordinary = noun + options @ ref
            return ordinary, ordinary
        return noun, noun if removed is None else noun-options @ removed
    def parse_standard(instruction):
        added = re.fullmatch(r"Add (.+?) and keep both .+\.", instruction)
        if added:
            return "add", added[1], None
        replaced = re.fullmatch(r"Replace the (.+?) with (.+?)\.", instruction)
        assert replaced, instruction
        return "replace", replaced[2], replaced[1]
    roles = [parse_standard(phrase) for s in scenes for phrase in model_inputs(s)[0]]
    terms = sorted({p for _,n,o in roles for p in (n,o) if p})
    tokens = model.tokenizer(["a photo of "+t for t in terms], padding=True, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        em = F.normalize(model.text(**tokens).text_embeds.float(),dim=-1)
    text_lookup = dict(zip(terms,em))
    new_gallery = F.normalize(raw_new.cuda(),dim=-1).reshape(len(scenes),4,-1)
    rule_rows = []
    for i,(op,added,removed) in enumerate(roles):
        scene = i//3
        ref, options = new_gallery[scene,0], new_gallery[scene,1:]
        plain, signed = score_roles(ref,options,op,text_lookup[added],text_lookup.get(removed))
        rule_rows.append({"scene":scenes[scene]["id"],"target":i%3,"presence":plain.tolist(),"disappearance":signed.tolist()})
    parsed_dir = ROOT / "results/语义变化_20261123"
    parsed = {r["qid"]:r for r in read(parsed_dir / "parsed_holdout.json")}
    with np.load(parsed_dir / "text_holdout.npz",allow_pickle=False) as cache:
        vec = F.normalize(torch.from_numpy(cache["features"].astype(np.float32)).cuda(),dim=-1)
        ma_text = dict(zip(cache["prompts"].tolist(),vec))
    rule_ma = []
    for p in pairs:
        ref = gallery[loc[p["reference"]]]
        choices = gallery[[loc[p["target_add"]],loc[p["target_replace"]]]]
        item = {"family":p["family"],"add_id":p["add_id"],"replace_id":p["replace_id"]}
        for key in ("add","replace"):
            row = parsed[p[key+"_id"]]
            assert row["operation"] == key and row["new"] in ma_text
            plain,signed = score_roles(ref,choices,key,ma_text[row["new"]],ma_text.get(row["old"]))
            item[key] = {"presence":plain.tolist(),"disappearance":signed.tolist(),"parsed_old":row["old"]}
        rule_ma.append(item)
    save(OUT / "原图库迁移与对象核验.json", {"transfer":transfer,"new_object_rule":rule_rows,"macir_object_rule":rule_ma})


def evaluate():
    check_ac_power()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(exist_ok=True)
    qc = read(DATA / "visual_review.json")
    scenes = [s for s in read(DATA / "scenes.json") if qc[s["id"]]["include"]]
    n = len(scenes)
    assert n >= 6
    raw_new = photo_features(scenes)
    model = Retriever(SEED)
    old_names, old_raw = gallery_data()
    old = ma_inputs("dev", model, old_names, old_raw)
    gallery = F.normalize(torch.cat((old_raw, raw_new)).cuda(), dim=-1)
    sids = [s["id"] for s in scenes]
    positions = np.repeat(np.arange(n), 3)
    batch_ref = raw_new[4*positions]
    texts = [[q for s in scenes for q in model_inputs(s)[i]] for i in (0, 1)]
    pools = [model.prefix(batch_ref, phrases) for phrases in texts]
    count = len(old["rows"])
    base = np.arange(count)
    indices = np.arange(n*3)
    exp = {"rows": old["rows"] + [{"relative_caption": phrase} for phrase in texts[0]],
           "ref": torch.cat((old["ref"], torch.tensor(len(old_names)+4*positions, device="cuda"))),
           "target": torch.cat((old["target"], torch.tensor(len(old_names)+4*positions+np.tile([1,2,3],n), device="cuda"))),
           "x": torch.cat((old["x"],pools[0][0])), "eos": torch.cat((old["eos"],pools[0][1]))}
    local_bank = gallery[len(old_names):].reshape(n, 4, -1)[:, 1:, :]
    records = []
    def record(mode, select):
        for phrasing, (x, eos) in enumerate(pools):
            vectors = model.predict(x[select], eos[select])
            bank = local_bank[positions[select]]
            score = torch.einsum("bd,bkd->bk", vectors, bank).cpu().numpy()
            for ix, scores in zip(select, score):
                records.append(dict(mode=mode, phrasing=phrasing, scene=sids[positions[ix]],
                                    target=int(ix % 3), scores=scores.tolist()))
    record("original", indices)
    for mode in ("ordinary", "sibling"):
        state = torch.load(WEIGHTS / f"lincir_{mode}.pt", map_location="cpu", weights_only=True)
        model.restore(state["weights"])
        record(mode, indices)
    # Same initialisation, original queries, training steps and number of auxiliary
    # rows in both arms. Each auxiliary synthetic query has an operation-matched
    # replay counterpart. Fold assignment was fixed before scoring.
    folds = np.array_split(np.random.default_rng(SEED).permutation(n), 3)
    fold_log = []
    for j, held in enumerate(folds):
        val = indices[np.isin(positions, held)]
        train = indices[~np.isin(positions, held)]
        rng = np.random.default_rng(SEED + j)
        choices = {op: [i for i,r in enumerate(old["rows"]) if r["condition_type"] == op]
                   for op in ("add", "replace")}
        replay = [rng.choice(choices["add" if k % 3 == 0 else "replace"]) for k in train]
        assert not set(positions[train]) & set(positions[val])
        for mode, extra in (("replay", replay), ("synthetic", count + train)):
            fit(model, exp, gallery, np.r_[base, extra].astype(int), "sibling")
            record(mode, val)
        fold_log.append({"eval_scenes": [sids[h] for h in held], "train_scenes": sorted(set(sids)-{sids[h] for h in held}),
                         "original_queries": count, "auxiliary_queries_per_arm": len(train)})
    summary = {}
    for mode in ("original", "ordinary", "sibling", "replay", "synthetic"):
        summary[mode] = {}
        for phrasing in (0, 1):
            rows = [r for r in records if (r["mode"],r["phrasing"]) == (mode,phrasing)]
            assert len(rows) == n*3 and len({(r["scene"],r["target"]) for r in rows}) == n*3
            # Strict ranking treats score ties as failures.
            table = {r["scene"]: {} for r in rows}
            for r in rows:
                table[r["scene"]][r["target"]] = np.array(r["scores"])
            successes = [sum(v[i][i] > np.delete(v[i],i).max() for v in table.values()) for i in range(3)]
            both = sum(v[0][0] > v[0][k] and v[k][k] > v[k][0] for v in table.values() for k in (1,2))
            all_three = sum(all(v[i][i] > np.delete(v[i], i).max() for i in range(3)) for v in table.values())
            changed = sum(len({np.argmax(v[i]) for i in range(3)}) > 1 for v in table.values())
            summary[mode][str(phrasing)] = {"correct_by_instruction": list(map(int,successes)), "single": int(sum(successes)),
                                            "both_add_replace": int(both), "all_three": int(all_three), "changes_top1": int(changed)}
    save(OUT / "模型逐题结果.json", {"scene_ids":sids, "seed":SEED,"folds":fold_log,
         "candidate_order":STATES[1:], "standard_phrases":texts[0], "alternate_phrases":texts[1],
         "summary":summary, "rows":records})
    extra_checks(model, scenes, raw_new, exp, gallery, old_names, old_raw, old)
    print(json.dumps(summary, ensure_ascii=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--split-boards", type=Path)
    options = cli.parse_args()
    if options.split_boards:
        split_boards(options.split_boards)
    else:
        evaluate()
