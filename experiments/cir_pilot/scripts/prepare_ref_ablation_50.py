"""Freeze 50 same-reference MA-CIR query pairs before the no-reference probe."""
import hashlib
import base64
import io
import json
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from functools import lru_cache

from PIL import Image, ImageOps

from summarize_validation_statistics import components

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "results/固定验证_20261118"
OUT = ROOT / "results/去参考图50对_20261118"
IMAGES = ROOT / "data/MACIR_dataset/images"
SEED = 2026111801
PREVIEW_PAIRS = [(0, 1728), (289, 906), (269, 989), (489, 811),
                 (514, 1776), (291, 1896), (103, 702), (572, 766)]


def write_frozen_json(path, data):
    encoded = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if path.is_file() and path.read_bytes() != encoded:
        raise ValueError(f"Existing file differs from regenerated {path.name}")
    if not path.is_file():
        path.write_bytes(encoded)


def freeze_manifest():
    source = FROZEN / "baselines/macir_heldout/lincir_rankings.json"
    raw = source.read_bytes()
    rows = json.loads(raw)
    by_q = {row["query_id"]: row for row in rows}
    families = dict(zip(by_q, components(rows, "macir-heldout")))
    references = defaultdict(list)
    top10 = {}
    for q, row in sorted(by_q.items()):
        references[row["reference_image"]].append(q)
        top10[q] = {item["image"] for item in row["top100"][:10]}
    pool = defaultdict(list)
    for ref, ids in references.items():
        for a, b in combinations(ids, 2):
            ta, tb = (by_q[q]["target_image"] for q in (a, b))
            ca, cb = (by_q[q]["relative_caption"].strip().casefold() for q in (a, b))
            if ta != tb and ca != cb and {ta, tb} <= (top10[a] & top10[b]):
                pool[ref].append((a, b))
    assert len(pool) == 318 and sum(map(len, pool.values())) == 1879
    rng = random.Random(SEED)
    selected = []
    for index, ref in enumerate(rng.sample(sorted(pool), 50), 1):
        a, b = rng.choice(pool[ref])
        assert families[a] == families[b]
        selected.append({"pair_id": f"P{index:03d}", "reference_image": ref, "query_ids": [a, b],
                         "instructions": [by_q[q]["relative_caption"] for q in (a, b)],
                         "targets": [by_q[q]["target_image"] for q in (a, b)],
                         "eligible_pairs_for_reference": len(pool[ref]), "source_family": families[a]})
    old_pairs = {tuple(sorted(pair)) for pair in PREVIEW_PAIRS}
    old_refs = {by_q[a]["reference_image"] for a, b in PREVIEW_PAIRS}
    assert len(old_refs) == 8
    manifest = {"version": 1, "sample_seed": SEED,
                "source": str(source.relative_to(ROOT).as_posix()),
                "source_sha256": hashlib.sha256(raw).hexdigest(),
                "design": "Uniformly sample 50 of 318 eligible reference filenames without replacement from sorted references using Python random.Random(seed). For each in draw order, choose one pair uniformly from eligible qid-ordered combinations. Same reference, different casefold/stripped instructions, distinct targets, both targets in both original top tens. Score values and retrieval outcomes are not used for sampling.",
                "eligible_references": len(pool), "eligible_pairs": sum(map(len, pool.values())),
                "n_pairs": len(selected), "source_families": len({p["source_family"] for p in selected}),
                "reviewed_eight_overlap": {
                    "exact_pairs": [p["pair_id"] for p in selected if tuple(p["query_ids"]) in old_pairs],
                    "references": [p["pair_id"] for p in selected if p["reference_image"] in old_refs]},
                "pairs": selected}
    OUT.mkdir(parents=True, exist_ok=True)
    write_frozen_json(OUT / "manifest.json", manifest)
    return manifest


@lru_cache(maxsize=180)
def image_uri(filename):
    with Image.open(IMAGES / filename) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        image.thumbnail((880, 880), Image.Resampling.LANCZOS)
        stream = io.BytesIO()
        image.save(stream, format="JPEG", quality=77, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def make_packets(manifest):
    template = Path(__file__).with_name("ref_review_form.html").read_text(encoding="utf-8")
    study_id = hashlib.sha256((OUT / "manifest.json").read_bytes()).hexdigest()[:16]
    key = {"version": 1, "study_id": study_id, "reviewers": {}}
    for role, rng_seed in (("A", 2026111802), ("B", 2026111803)):
        rng = random.Random(rng_seed)
        pairs = list(manifest["pairs"])
        rng.shuffle(pairs)
        items = []
        blind_rows = []
        for pair in pairs:
            q_order, c_order = [0, 1], [0, 1]
            rng.shuffle(q_order)
            rng.shuffle(c_order)
            candidates = [pair["targets"][i] for i in c_order]
            items.append({"pair_id": pair["pair_id"], "query_ids": [pair["query_ids"][i] for i in q_order],
                          "candidate_images": candidates})
            blind_rows.append({"id": pair["pair_id"], "instructions": [pair["instructions"][i] for i in q_order],
                               "images": [image_uri(n) for n in (pair["reference_image"], *candidates)]})
        key["reviewers"][role] = {"items": items}
        payload = {"version": 1, "reviewer": role, "study_id": study_id, "items": blind_rows}
        json_text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
        packet = template.replace("__ROLE__", role).replace("__PAYLOAD__", json_text)
        dest = OUT / f"组员{role}_独立看图.html"
        dest.write_text(packet, encoding="utf-8")
        print(dest.name, dest.stat().st_size)
    write_frozen_json(OUT / "blind_key.json", key)


if __name__ == "__main__":
    manifest = freeze_manifest()
    print(OUT / "manifest.json", manifest["source_families"], manifest["reviewed_eight_overlap"])
    make_packets(manifest)
