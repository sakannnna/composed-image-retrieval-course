"""Search the local photographic gallery using relative instructions or predicted captions."""
import argparse
import io
import json
import zipfile
from pathlib import Path

import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/自然图库新题"
DATA = ROOT / "data/circo"
PROMPT = ("A user wants a different photograph. Use the reference image and the requested change "
          "to write one short English caption describing the desired photograph as if it already exists. "
          "Keep the relevant subject, include all requested visible changes, omit details contradicted "
          "by the request, and do not mention the reference or the request. Return only the caption.")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@torch.inference_mode()
def describe(queries):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    path = ROOT / "weights/Qwen3-VL-2B-Instruct"
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    processor.image_processor.size = {"shortest_edge": 4096, "longest_edge": 200704}
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).eval().cuda()
    captions = {}
    with zipfile.ZipFile(DATA / "unlabeled2017.zip") as gallery:
        for q in queries:
            content = gallery.read(f"unlabeled2017/{q['reference']:012d}.jpg")
            with Image.open(io.BytesIO(content)) as im:
                image = im.convert("RGB")
            chat = [{"role": "user", "content": [{"type": "image"},
                    {"type": "text", "text": PROMPT + "\nRequested change: " + q["edit"]}]}]
            prompt = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            inputs = processor(images=[image], text=[prompt], return_tensors="pt").to("cuda")
            generated = model.generate(**inputs, max_new_tokens=64, do_sample=False)
            caption = processor.decode(generated[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
            assert caption
            captions[q["id"]] = caption
    write("captions.json", {"prompt": PROMPT, "captions": captions})


@torch.inference_mode()
def rank(queries):
    import numpy as np
    import torch.nn.functional as F
    from train_lincir_adapter import Retriever

    ids = np.array([im["id"] for im in read(DATA / "COCO2017_unlabeled/annotations/image_info_unlabeled2017.json")["images"]])
    index = {int(im): i for i, im in enumerate(ids)}
    cache_key = read(ROOT / "results/circo/run.json")["cache_key"]
    raw = torch.from_numpy(np.load(ROOT / "cache" / ("circo_" + cache_key) / "features.npy")).cuda()
    assert len(index) == len(raw) == len(ids)
    gallery = F.normalize(raw.float(), dim=-1)
    model = Retriever()
    refs = raw[[index[q["reference"]] for q in queries]]
    original = model.predict(*model.prefix(refs, [q["edit"] for q in queries]))
    captions = read(OUT / "captions.json")["captions"]
    methods = {"LinCIR": original}
    texts = {"目标描述": [captions[q["id"]] for q in queries], "仅指令": [q["edit"] for q in queries]}
    for label, sentences in texts.items():
        tokens = model.tokenizer(sentences, padding=True, truncation=True, max_length=77,
                                 return_tensors="pt").to("cuda")
        methods[label] = F.normalize(model.text(**tokens).text_embeds.float(), dim=-1)
    rows = []
    for j, q in enumerate(queries):
        results = {}
        for name, vectors in methods.items():
            scores = (vectors[j] @ gallery.T).cpu().numpy()
            assert np.isfinite(scores).all()
            order = np.argsort(-scores, kind="stable")
            ranked = ids[order]
            results[name] = {"rank": int(np.flatnonzero(ranked == q["positive"])[0] + 1),
                             "top10": ranked[:10].tolist()}
        rows.append({"id": q["id"], "methods": results})
    write("rankings.json", {"gallery": len(ids), "keep_reference": True, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("describe", "rank"))
    args = parser.parse_args()
    torch.manual_seed(20261124)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    queries = read(OUT / "queries.json")
    if args.stage == "describe":
        describe(queries)
    else:
        rank(queries)
