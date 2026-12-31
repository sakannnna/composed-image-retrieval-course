"""Recover the complete FashionIQ shirt gallery locally and compare two frozen scoring paths."""
import argparse
import importlib
import json
from pathlib import Path

from fetch_fashioniq_dress import ARCHIVE, DEST, OFFICIAL, PARQUET_SHA, REVISION
from paired_edits_model_scores import atomic_json, file_digest, score_clip4cir, score_magiclens


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/fashioniq_shirt_val"
OUT = ROOT / "results/按指令选择融合方式_20261126/shirt"


def prepare():
    import requests
    from pyarrow import parquet

    DATA.mkdir(exist_ok=True)
    assets = {
        "cap.shirt.val.json": "captions/cap.shirt.val.json",
        "split.shirt.val.json": "image_splits/split.shirt.val.json",
    }
    for name, resource in assets.items():
        path = DATA / name
        if not path.exists():
            response = requests.get(OFFICIAL + resource, timeout=(10, 30))
            response.raise_for_status()
            assert isinstance(response.json(), list)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(response.content)
            tmp.replace(path)
    names = json.loads((DATA / "split.shirt.val.json").read_bytes())
    original = json.loads((DATA / "cap.shirt.val.json").read_bytes())
    assert len(names) == len(set(names)) == 6346 and len(original) == 2038
    texts = [dict(qid=str(i), instruction=" and ".join(c.strip().rstrip(" .,!?:;").strip()
                  for c in r["captions"])) for i, r in enumerate(original)]
    atomic_json(DATA / "instructions.json", texts)
    images = DATA / "images"
    images.mkdir(exist_ok=True)
    archive = DEST / "archive_val.parquet"
    assert file_digest(archive) == PARQUET_SHA
    retrieved = {}
    for batch in parquet.ParquetFile(archive).iter_batches(batch_size=96):
        for row in batch.to_pylist():
            if row["category"] != "shirt":
                continue
            n = row["id"]
            assert row["split"] == "val" and n not in retrieved and n.isalnum()
            path = images / f"{n}.jpg"
            data = row["img"]["bytes"]
            if not path.is_file() or path.read_bytes() != data:
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(path)
            retrieved[n] = file_digest(path)
    assert set(retrieved) == set(names) and len(list(images.glob("*.jpg"))) == len(names)
    assert all(r["candidate"] in retrieved and r["target"] in retrieved and
               r["candidate"] != r["target"] for r in original)
    atomic_json(DATA / "manifest.json", dict(ids=names, gallery_source=ARCHIVE, revision=REVISION,
                parquet_sha256=PARQUET_SHA, image_sha256=retrieved,
                annotations={n: {"source": OFFICIAL + url, "sha256": file_digest(DATA / n)}
                             for n, url in assets.items()}, text_sha256=file_digest(DATA / "instructions.json")))
    dress = json.loads((DEST / "manifest.json").read_bytes())
    dress_queries = json.loads((DEST / "cap.dress.val.json").read_bytes())
    shirt_pairs = {(r["candidate"], r["target"]) for r in original}
    dress_pairs = {(r["candidate"], r["target"]) for r in dress_queries}
    shirt_hashes = set(retrieved.values())
    dress_hashes = {p["sha256"] for p in dress["photos"].values()}
    atomic_json(DATA / "overlap_with_dress.json", dict(
        shirt_gallery_ids=len(names), unique_shirt_photo_hashes=len(shirt_hashes),
        shared_gallery_ids=len(set(names) & set(dress["ids"])),
        shared_image_files=len(shirt_hashes & dress_hashes),
        shared_ordered_query_product_pairs=len(shirt_pairs & dress_pairs)))
    print(f"Prepared {len(names)} images and {len(texts)} text-only queries", flush=True)


def run(model):
    runner = importlib.import_module(f"{model}_fashion_run")
    import numpy as np
    import torch

    torch.set_num_threads(3)
    manifest = json.loads((DATA / "manifest.json").read_bytes())
    names = manifest["ids"]
    loc = {n: i for i, n in enumerate(names)}
    rows = json.loads((DATA / "cap.shirt.val.json").read_bytes())
    texts = json.loads((DATA / "instructions.json").read_bytes())
    assert len(rows) == len(texts) == 2038 and all(r["qid"] == str(i) for i,r in enumerate(texts))
    refs = [loc[r["candidate"]] for r in rows]
    targets = [loc[r["target"]] for r in rows]
    load = score_clip4cir if model == "clip4cir" else score_magiclens
    paths = [DATA / "images" / f"{n}.jpg" for n in names]
    with torch.inference_mode():
        official, simple, summary = load(runner, paths, refs, [q["instruction"] for q in texts])
    out = OUT / model
    out.mkdir(exist_ok=True, parents=True)
    for filename, vectors in (("ranks.json", official), ("sum_ranks.json", simple)):
        scores = vectors.numpy()
        assert scores.shape == (len(rows), len(names)) and np.isfinite(scores).all()
        scores[np.arange(len(refs)), refs] = -np.inf
        result = []
        for i, row in enumerate(rows):
            order = np.argsort(-scores[i], kind="stable")
            rank = int(np.flatnonzero(order == targets[i])[0] + 1)
            top = [names[k] for k in order[:10]]
            assert order[-1] == refs[i] and (row["target"] in top) == (rank <= 10)
            result.append(dict(query_index=i, reference=row["candidate"], target=row["target"],
                               rank=rank, top10=top))
        atomic_json(out / filename, result)
    atomic_json(out / "run.json", dict(**summary, queries=len(rows), gallery=len(names),
                manifest_sha256=file_digest(DATA / "manifest.json"),
                text_sha256=file_digest(DATA / "instructions.json"), exclusion="reference only",
                tie_handling="stable in official gallery order"))
    print(f"Verified {model}: {len(rows)} queries, {len(names)} candidates", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare","clip4cir","magiclens"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        run(stage)
