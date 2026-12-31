"""Compare the Windows PyTorch port with the authors' unmodified Flax forward on CPU."""
import argparse
import gc
import hashlib
import json
import os
import pickle
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/开源模型实测_20261126/magiclens"
DATA = ROOT / "data/broad_edits_replication_20261125"
VENDOR = ROOT / "vendor"
CHECKPOINT = ROOT / "weights/magiclens/magic_lens_clip_large.pkl"
OFFICIAL_MD5 = "7d945f84acee4b28af3cdf7484bd66e4"


def write_reference(inputs_only):
    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path[:0] = [str(VENDOR / name) for name in ("magiclens-jax", "magiclens-scenic", "magiclens")]
    # Scenic imports gfile for optional remote downloads. All assets here are local.
    # This shim and CLIP's package namespace live only in this process.
    tf_io = ModuleType("tensorflow.io")
    tf_io.gfile = SimpleNamespace(GFile=open, exists=os.path.exists)
    sys.modules["tensorflow.io"] = tf_io
    clip_dir = VENDOR / "clip4cir/openai_clip/clip"
    clip_package = ModuleType("clip")
    clip_package.__path__ = [str(clip_dir)]
    sys.modules["clip"] = clip_package
    import jax
    import numpy as np
    from data_utils import process_img
    from flax import serialization
    from model import MagicLens
    from scenic.projects.baselines.clip.tokenizer import build_tokenizer

    questions = {q["qid"]: q for q in json.loads((DATA / "queries.json").read_text(encoding="utf-8"))}
    q1, q2 = questions["q001"], questions["q002"]
    candidate = q1["candidates"][0]
    assert candidate == "d9440f2c7d5461ed17e5.png" and q1["reference"] == q2["reference"]
    samples = [(q["qid"], q["reference"], q["instruction"]) for q in (q1, q2)]
    samples.append((candidate, candidate, ""))
    tokenizer = build_tokenizer(bpe_path=str(clip_dir / "bpe_simple_vocab_16e6.txt.gz"))
    images = np.concatenate([process_img(str(DATA / "images" / name), 224) for _,name,_ in samples])
    tokens = np.concatenate([tokenizer(text) for _,_,text in samples])
    assert images.shape == (3,224,224,3) and tokens.shape == (3,77) and jax.default_backend() == "cpu"
    ids = np.asarray([key for key,_,_ in samples])
    print("official inputs ready", ids.tolist(), jax.devices(), flush=True)
    if inputs_only:
        return
    with CHECKPOINT.open("rb") as stream:
        assert hashlib.file_digest(stream, "md5").hexdigest() == OFFICIAL_MD5
        stream.seek(0)
        payload = pickle.load(stream)
    # The checkpoint's Flax msgpack already contains its full parameter tree.
    # No duplicate model of randomly initialized large weights is necessary.
    assert isinstance(payload, bytes)
    params = serialization.msgpack_restore(payload)
    del payload
    gc.collect()
    print("official parameters restored", list(params), flush=True)
    model = MagicLens(model_size="large")
    output = model.apply(params, {"ids": tokens, "image": images})["multimodal_embed_norm"]
    embeddings = np.asarray(output)
    assert embeddings.shape == (3,768) and np.isfinite(embeddings).all()
    assert np.allclose(np.linalg.norm(embeddings,axis=1), 1, atol=1e-5)
    OUT.mkdir(parents=True,exist_ok=True)
    np.savez(OUT / "jax_parity.npz", ids=ids, embeddings=embeddings, token_ids=tokens)
    print("wrote three official JAX embeddings", flush=True)


def compare():
    import numpy as np
    with np.load(OUT / "jax_parity.npz") as official, np.load(OUT / "torch_parity.npz") as port:
        names = official["ids"].tolist()
        assert names == port["ids"].tolist()
        same_tokens = np.array_equal(official["token_ids"], port["token_ids"])
        reference = official["embeddings"].astype(np.float64)
        candidate = port["embeddings"].astype(np.float64)
    assert reference.shape == candidate.shape == (3, 768)
    assert np.isfinite(candidate).all() and np.allclose(np.linalg.norm(candidate,axis=1), 1, atol=1e-3)
    cosine = np.sum(reference*candidate, axis=1) / (np.linalg.norm(reference,axis=1) * np.linalg.norm(candidate,axis=1))
    absolute = np.max(np.abs(reference - candidate), axis=1)
    records = [dict(id=key, cosine=float(c), max_abs=float(a)) for key,c,a in zip(names,cosine,absolute)]
    passed = bool(same_tokens and (cosine >= .999).all() and (absolute <= .005).all())
    result = {"checkpoint_md5": OFFICIAL_MD5, "reference": "official MagicLens large / JAX CPU",
              "per_example": records, "token_ids_match": same_tokens,
              "criteria": {"cosine_min": .999, "max_abs_max": .005}, "passed": passed}
    (OUT / "parity.json").write_text(json.dumps(result,ensure_ascii=False,indent=2), encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if not passed:
        raise SystemExit("port differs from official Flax forward")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["inputs","reference","compare"])
    mode = parser.parse_args().mode
    if mode == "compare":
        compare()
    else:
        write_reference(mode == "inputs")
