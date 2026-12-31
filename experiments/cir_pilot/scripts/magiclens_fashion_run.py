"""Evaluate the released MagicLens CLIP-Large checkpoint on two local galleries."""
import argparse
import gc
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor"
sys.path[:0] = [str(VENDOR / "magiclens-runtime"), str(VENDOR / "magiclens-pytorch"),
                str(VENDOR / "magiclens-jax")]
import numpy as np
import torch
from PIL import Image
from magiclens import MagicLens

OUT = ROOT / "results/开源模型实测_20261126/magiclens"
CACHE = ROOT / "weights/magiclens"
OFFICIAL = CACHE / "magic_lens_clip_large.pkl"
CONVERTED = CACHE / "magic_lens_clip_large.pt"
EXPECTED_MD5 = "7d945f84acee4b28af3cdf7484bd66e4"
BROAD = ROOT / "data/broad_edits_replication_20261125"
FASHION = ROOT / "data/fashioniq_dress_val"


def read(path):
    return json.loads(path.read_bytes())


def write(name, value):
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_model(device):
    with OFFICIAL.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != EXPECTED_MD5:
            raise ValueError("The checkpoint differs from the published Google Storage MD5")
    if not CONVERTED.exists():
        from convert_weights import _flatten, convert
        from flax import serialization
        with OFFICIAL.open("rb") as f:
            raw = pickle.load(f)
        flat = _flatten(serialization.msgpack_restore(raw)["params"])
        del raw
        converted, tracker = convert(flat, embed_dim=768, vision_width=1024)
        assert not tracker.unused()
        print(f"All {len(flat)} Flax tensors consumed", flush=True)
        del flat, tracker
        gc.collect()
        model = MagicLens("large")
        model.load_state_dict(converted, strict=True, assign=True)
        print(f"Strictly loaded {len(converted)} PyTorch tensors", flush=True)
        tmp = CONVERTED.with_suffix(".tmp")
        torch.save(converted, tmp)
        tmp.replace(CONVERTED)
        del converted
    else:
        model = MagicLens("large")
        model.load_state_dict(torch.load(CONVERTED, map_location="cpu", weights_only=True,
                                         mmap=True), strict=True, assign=True)
    return model.eval().to(device)


def pixels(model, paths):
    samples = []
    for path in paths:
        with Image.open(path) as image:
            samples.append(model.preprocess_val(image))
    return torch.stack(samples).to(model.device)


def gallery_features(model, paths, batch_size):
    raw, fused = [], []
    empty_text = model.clip.encode_text(model._null_text_tokens)
    for start in range(0, len(paths), batch_size):
        batch = pixels(model, paths[start:start + batch_size])
        image = model.clip.encode_image(batch)
        raw.append(image.cpu())
        fused.append(model._fuse(image, empty_text.expand(image.shape[0], -1)).cpu())
        if start and start % (batch_size * 32) == 0:
            print(f"Gallery {start}/{len(paths)}", flush=True)
    raw, fused = torch.cat(raw), torch.cat(fused)
    assert torch.isfinite(raw).all() and torch.isfinite(fused).all()
    return raw, fused


def query_features(model, raw, refs, text):
    output, additive = [], []
    for start in range(0, len(refs), 32):
        ids = model.tokenizer(text[start:start + 32])["input_ids"].to(model.device)
        image = raw[refs[start:start + 32]].to(model.device)
        words = model.clip.encode_text(ids)
        output.append(model._fuse(image, words).cpu())
        norm = torch.nn.functional.normalize
        additive.append(norm(norm(image) + norm(words)).cpu())
    output, additive = torch.cat(output), torch.cat(additive)
    assert torch.isfinite(output).all() and torch.isfinite(additive).all()
    return output, additive


def run_broad(model, batch_size):
    rows = read(BROAD / "queries.json")
    names = sorted({n for row in rows for n in [row["reference"], *row["candidates"]]})
    assert len(rows) == 144 and len(names) == 48
    positions = {n: i for i, n in enumerate(names)}
    paths = [BROAD / "images" / n for n in names]
    raw, index = gallery_features(model, paths, batch_size)
    refs = [positions[r["reference"]] for r in rows]
    text = [r["instruction"] for r in rows]
    vectors, additive = query_features(model, raw, refs, text)
    for filename, q, g in [("broad_scores.json", vectors, index),
                           ("additive_broad_scores.json", additive, torch.nn.functional.normalize(raw))]:
        scores = (q @ g.T).numpy()
        results = [dict(qid=r["qid"], candidates=r["candidates"],
                        scores=[float(scores[i, positions[n]]) for n in r["candidates"]])
                   for i, r in enumerate(rows)]
        write(filename, results)
    ids = model.tokenizer([text[0], text[1], ""])["input_ids"]
    first_candidate = positions[rows[0]["candidates"][0]]
    image_batch = pixels(model, [paths[refs[0]], paths[refs[1]], paths[first_candidate]])
    direct = model.encode_mm(image_batch, ids).cpu()
    cached = torch.stack([vectors[0], vectors[1], index[first_candidate]])
    max_diff = (cached - direct).abs().max().item()
    assert max_diff < 0.001, max_diff
    np.savez(OUT / "torch_parity.npz", embeddings=direct.numpy(), token_ids=ids.numpy(),
             ids=np.array([rows[0]["qid"], rows[1]["qid"], rows[0]["candidates"][0]]))
    print(f"Broad 144 scores complete; cached/direct max difference {max_diff:.3g}", flush=True)
    return max_diff


def run_fashion(model, batch_size):
    manifest = read(FASHION / "manifest.json")
    names, indices = manifest["ids"], manifest["query_indices"]
    original = read(FASHION / "cap.dress.val.json")
    rows = [original[i] for i in indices]
    positions = {name: j for j, name in enumerate(names)}
    assert len(names) == len(positions) == 3817 and len(indices) == len(set(indices)) == 2017
    refs = [positions[r["candidate"]] for r in rows]
    targets = np.array([positions[r["target"]] for r in rows])
    assert (np.array(refs) != targets).all()
    raw, index = gallery_features(model, [FASHION / "images" / (n + ".jpg") for n in names], batch_size)
    text = [" and ".join(c.strip().rstrip(" .,!?:;").strip() for c in r["captions"]) for r in rows]
    vectors, additive = query_features(model, raw, refs, text)
    scores = (vectors @ index.T).numpy()
    additive_scores = (additive @ torch.nn.functional.normalize(raw).T).numpy()
    native_text = [" and ".join(r["captions"]) for r in rows]
    native_different = [j for j, (a, b) in enumerate(zip(text, native_text)) if a != b]
    native_scores = scores.copy()
    if native_different:
        q, _ = query_features(model, raw, [refs[j] for j in native_different],
                              [native_text[j] for j in native_different])
        native_scores[native_different] = (q @ index.T).numpy()
    native_order = np.argsort(-native_scores, axis=1, kind="stable")
    native_ranks = np.argmax(native_order == targets[:, None], axis=1) + 1
    counts = {"include_reference_author_text": {str(k): int((native_ranks <= k).sum()) for k in (1, 10, 50)}}
    for name, filename, s in [("exclude_reference", "ranks.json", scores),
                              ("additive_exclude_reference", "additive_ranks.json", additive_scores)]:
        s[np.arange(len(refs)), refs] = -np.inf
        order = np.argsort(-s, axis=1, kind="stable")
        ranks = np.argmax(order == targets[:, None], axis=1) + 1
        result = []
        for j, r in enumerate(rows):
            top = [names[c] for c in order[j, :10]]
            assert r["candidate"] not in top and (r["target"] in top) == (ranks[j] <= 10)
            result.append(dict(query_index=indices[j], reference=r["candidate"], target=r["target"],
                               rank=int(ranks[j]), top10=top))
        write(filename, result)
        counts[name] = {str(k): int((ranks <= k).sum()) for k in (1, 10, 50)}
    return counts, len(native_different)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    model = load_model(args.device)
    cache_delta = run_broad(model, args.batch_size)
    counts, num_diff = run_fashion(model, args.batch_size)
    write("summary.json", dict(model="MagicLens CLIP-Large", metrics=counts, query_count=2017,
                               gallery_count=3817, broad_question_count=144, broad_image_count=48,
                               strict_load=True, source="https://github.com/google-deepmind/magiclens",
                               code_commit="5135f58be020614010104c3542d26b9e269d5e9f",
                               port="https://github.com/mat0k/magiclens-pytorch",
                               port_commit="fa22aba9d841e254cbb3642bae6e828557c3523c",
                               weight_url="https://storage.googleapis.com/gresearch/magiclens/models/magic_lens_clip_large.pkl",
                               published_md5=EXPECTED_MD5, checkpoint_bytes=OFFICIAL.stat().st_size,
                               fashioniq_training=False, precision="FP32; TF32 disabled", device=args.device,
                               additive_control="Same MagicLens-trained CLIP towers, cosine-normalized image + text, "
                                                "each normalized before addition; image-only index.",
                               feature_dim=model.hidden_dim, input_resolution=model.image_resolution,
                               changed_caption_count_native=num_diff, cached_vs_direct_broad_max_abs=cache_delta,
                               elapsed_seconds=time.perf_counter() - start))
    print(counts, flush=True)


if __name__ == "__main__":
    main()
