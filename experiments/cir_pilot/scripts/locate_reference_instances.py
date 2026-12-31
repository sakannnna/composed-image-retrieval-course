"""Locate two same-category objects using only their reference photograph."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image
from instance_edit_data import ROOT, load, write

DEST = ROOT.parents[1] / "实拍验证/自动收紧物体框"
SPLITS = ("dev", "02", "01", "new", "holdout")
PROMPT = (
    "Locate the two separate instances of this object in the image: {name}. "
    "Give a tight bounding box around the full visible extent of each individual object. "
    "Use normalized integer coordinates from 0 to 1000 for x and y. "
    "Return only a JSON array [[xmin,ymin,xmax,ymax],[xmin,ymin,xmax,ymax]]. "
    "If you cannot identify exactly two instances, return []."
)


def key_for(reference, old):
    return hashlib.sha256((str(reference.resolve()) + "\n" + old).encode()).hexdigest()[:20]


def prepare():
    from conditional_instance_review import inputs
    entries = {}
    for split in SPLITS:
        for row, folder, *_ in inputs(split):
            path = folder / row["reference"]
            key = key_for(path, row["old"])
            if key not in entries:
                entries[key] = dict(key=key, image=str(path.resolve()), old=row["old"], split=split,
                                    image_sha=hashlib.sha256(path.read_bytes()).hexdigest())
    write(DEST / "references.json", list(entries.values()))
    print("Reference images and nouns:", len(entries))


def parse_reply(raw):
    body = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        items = json.loads(body)
    except ValueError:
        return []
    if not isinstance(items, list) or len(items) != 2:
        return []
    boxes = []
    for item in items:
        box = item.get("bbox_2d") if isinstance(item, dict) else item
        if not isinstance(box, list) or len(box) != 4 or not all(type(v) in (int, float) and 0 <= v <= 1000 for v in box):
            return []
        x, y, xx, yy = box
        if x >= xx or y >= yy:
            return []
        boxes.append([v / 1000 for v in box])
    return boxes


def locate():
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from try_vlm_dev import check_ac_power, model_signature
    check_ac_power()
    torch.set_num_threads(3)
    torch.manual_seed(20261118)
    path = ROOT / "weights/Qwen3-VL-2B-Instruct"
    config = dict(model=model_signature(path), transformers=transformers.__version__, prompt=PROMPT,
                  pixels=200704, max_new_tokens=80, batch=3, dtype="bfloat16", attention="sdpa")
    stamp = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    write(DEST / "locator_config.json", config)
    records = DEST / "locations"
    pending = []
    for entry in load(DEST / "references.json"):
        out = records / (entry["key"] + ".json")
        if out.exists():
            cached = load(out)
            assert cached["config"] == stamp and cached["image_sha"] == entry["image_sha"]
        else:
            pending.append(entry)
    if not pending:
        return
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    processor.image_processor.size = {"shortest_edge":4096, "longest_edge":config["pixels"]}
    processor.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16,
                    attn_implementation="sdpa", local_files_only=True).eval().to("cuda")
    for i in range(0, len(pending), config["batch"]):
        check_ac_power()
        batch = pending[i:i + config["batch"]]
        images, prompts = [], []
        for entry in batch:
            assert hashlib.sha256(Path(entry["image"]).read_bytes()).hexdigest() == entry["image_sha"]
            with Image.open(entry["image"]) as img:
                images.append(img.convert("RGB"))
            prompt = PROMPT.format(name=entry["old"].removeprefix("a photo of "))
            msg = [{"role":"user", "content":[{"type":"image"},{"type":"text","text":prompt}]}]
            prompts.append(processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
        data = processor(text=prompts, images=images, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**data, max_new_tokens=config["max_new_tokens"], do_sample=False)
        replies = processor.batch_decode(output[:, data.input_ids.shape[1]:], skip_special_tokens=True)
        for entry, raw in zip(batch, replies, strict=True):
            write(records / (entry["key"] + ".json"), dict(config=stamp, image_sha=entry["image_sha"],
                  key=entry["key"], old=entry["old"], raw=raw, boxes=parse_reply(raw)))
        print(f"{i+len(batch)}/{len(pending)} references", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("prepare","locate"))
    if cli.parse_args().action == "prepare":
        prepare()
    else:
        locate()
