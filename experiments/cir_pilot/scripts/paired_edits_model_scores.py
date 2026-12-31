"""Score a frozen three-choice edit set with the released CIR models and their sum controls."""
import argparse
import hashlib
import importlib
import json
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/paired_edits_fresh_20261126"
OUTPUT = ROOT / "results/新场景多改与漏改_20261126"


def atomic_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def score_clip4cir(clip, paths, refs, texts):
    from torch.nn.functional import normalize

    model, combiner, hashes = clip.load_models()
    expected = json.loads((clip.OUT / "summary.json").read_bytes())["sha256"]
    if hashes != expected:
        raise ValueError("CLIP4Cir checkpoint changed since the verified comparison")
    start = time.perf_counter()
    gallery = clip.image_features(model, paths)
    official, _, direct = clip.queries(model, combiner, gallery, refs, texts)
    index = normalize(gallery)
    return official @ index.T, direct @ index.T, dict(
        model="FashionIQ RN50x4_fullft", checkpoint_sha256=hashes, device=clip.DEVICE,
        control="Official element_wise_sum: normalize(image + text); same image gallery.",
        scoring_seconds=time.perf_counter() - start)


def score_magiclens(magic, paths, refs, texts):
    import torch
    from torch.nn.functional import normalize

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model = magic.load_model(device)
    start = time.perf_counter()
    gallery, fused = magic.gallery_features(model, paths, batch_size=12)
    official, direct = magic.query_features(model, gallery, refs, texts)
    return official @ fused.T, direct @ normalize(gallery).T, dict(
        model="MagicLens CLIP-Large", official_checkpoint_md5=magic.EXPECTED_MD5, device=device,
        control="normalize(normalize(image) + normalize(text)); image-only gallery.",
        scoring_seconds=time.perf_counter() - start)


def evaluate(args, runner):
    import torch

    torch.set_num_threads(3)
    start = time.perf_counter()
    query_path = args.data / "queries.json"
    rows = json.loads(query_path.read_bytes())
    if not rows or len({r["qid"] for r in rows}) != len(rows):
        raise ValueError("Queries must be nonempty with unique IDs")
    for row in rows:
        if len(row["candidates"]) != 3 or len({row["reference"], *row["candidates"]}) != 4:
            raise ValueError(f"Expected three distinct candidates excluding the reference in {row['qid']}")
    names = sorted({name for r in rows for name in (r["reference"], *r["candidates"])})
    positions = {name: i for i, name in enumerate(names)}
    paths = [args.data / "images" / name for name in names]
    refs = [positions[r["reference"]] for r in rows]
    texts = [r["instruction"] for r in rows]
    submit = score_clip4cir if args.model == "clip4cir" else score_magiclens
    with torch.inference_mode():
        official, direct, summary = submit(runner, paths, refs, texts)
    out = args.output / args.model
    out.mkdir(exist_ok=True, parents=True)
    for filename, scores in [("broad_scores.json", official), ("sum_broad_scores.json", direct)]:
        if scores.shape != (len(rows), len(names)) or not torch.isfinite(scores).all():
            raise ValueError(f"{filename} returned invalid scores")
        scored = [dict(qid=row["qid"], candidates=row["candidates"],
                       scores=[float(scores[i, positions[name]]) for name in row["candidates"]])
                  for i, row in enumerate(rows)]
        atomic_json(out / filename, scored)
    summary.update(questions=len(rows), images=len(names), query_sha256=file_digest(query_path),
                   image_sha256={name: file_digest(path) for name, path in zip(names, paths)},
                   elapsed_seconds=time.perf_counter() - start)
    atomic_json(out / "run.json", summary)
    print(f"{args.model}: {len(rows)} questions, {len(names)} images, {summary['elapsed_seconds']:.2f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["clip4cir", "magiclens"])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    # Each existing runner selects a compatible dependency stack before importing torch.
    evaluate(args, importlib.import_module(f"{args.model}_fashion_run"))


if __name__ == "__main__":
    main()
