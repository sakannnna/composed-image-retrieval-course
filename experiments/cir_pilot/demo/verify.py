"""Score the ten retrieved candidates in the project's Qwen environment."""
import json
import os
from pathlib import Path
import sys

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from try_vlm_dev import make_prompt


@torch.inference_mode()
def main(directory):
    job = json.loads((directory / "input.json").read_bytes())
    torch.set_num_threads(4)
    path = ROOT / "weights/Qwen3-VL-2B-Instruct"
    proc = AutoProcessor.from_pretrained(path, local_files_only=True, min_pixels=4096, max_pixels=200704)
    proc.image_processor.size = {"longest_edge": 200704, "shortest_edge": 4096}
    choices = [proc.tokenizer.encode(s, add_special_tokens=False) for s in ("Yes", "No")]
    if any(len(choice) != 1 for choice in choices) or choices[0] == choices[1]:
        raise RuntimeError("Unexpected Yes/No tokenization")
    tokens = [choice[0] for choice in choices]
    model = Qwen3VLForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True).eval().cuda()
    content = [{"type": "image"}, {"type": "image"},
               {"type": "text", "text": make_prompt("direct", job["instruction"], None)}]
    prompt = proc.apply_chat_template([{"role": "user", "content": content}],
        tokenize=False, add_generation_prompt=True)
    with Image.open(directory / job["reference"]) as image:
        reference = image.convert("RGB")
    scores = {}
    for image_id in job["candidates"]:
        with Image.open(directory / f"{image_id}.jpg") as image:
            inputs = proc(images=[reference, image.convert("RGB")], text=[prompt],
                          padding=True, return_tensors="pt").to("cuda")
        logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1, tokens].float()
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("Invalid verifier logits")
        scores[image_id] = float(logits.softmax(dim=-1)[0])
    # Stable sort keeps the original order for tied Yes probabilities.
    order = sorted(job["candidates"], key=scores.__getitem__, reverse=True)
    (directory / "order.json").write_text(json.dumps(order), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
