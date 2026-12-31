"""Route raw edit requests with frozen Qwen text-only next-token classification."""
import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from time import perf_counter

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results/按指令选择融合方式_20261126"
WEIGHTS = ROOT / "weights/Qwen3-VL-2B-Instruct"
BATCH = 20
LABELS = {"A": "single", "B": "multi", "C": "unclear"}
SYSTEM = """Classify a user's requested changes to a reference image. Answer with one letter.
A = Exactly one independently changeable visual property or edit is requested.
B = Two or more independently changeable visual properties or edits are requested.
C = The number of edits cannot reasonably be determined from the words.
Count independent requested changes, not sentences or occurrences of 'and'. Ignore anything the user asks to keep unchanged. Restatements and synonyms count once. Replacing one object with another is one edit. A compound instruction to change a color and a pattern is two edits. Different colors within one color description can describe just one property. Use C for genuinely unclear requests."""


def read(path):
    return json.loads(path.read_bytes())


def write(name, value):
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def input_sets(selected):
    sets = {}
    for name, folder in (("broad_replication", "broad_edits_replication_20261125"),
                         ("broad_fresh", "paired_edits_fresh_20261126"),
                         ("whatsup", "whatsup_paired_transfer_20261126")):
        if name in selected:
            sets[name] = [(str(q["qid"]), q["instruction"]) for q in read(DATA / folder / "queries.json")]
    if "shirt" in selected:
        fashion = DATA / "fashioniq_shirt_val"
        sets["shirt"] = [(str(q["qid"]), q["instruction"]) for q in read(fashion / "instructions.json")]
    return sets


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=("broad_replication", "broad_fresh", "whatsup", "shirt"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = input_sets(args.groups)
    texts = list(dict.fromkeys(text for entries in inputs.values() for _, text in entries))
    protocol = dict(model=WEIGHTS.name, prompt=SYSTEM, labels=LABELS, batch_size=BATCH,
                    selection="argmax of first-token logits restricted to A, B, C; single chooses addition; otherwise official",
                    consulted_inputs="raw English instruction only")
    if (OUT / "route_protocol.json").exists():
        if read(OUT / "route_protocol.json") != protocol:
            raise RuntimeError("Classifier protocol changed since earlier groups")
    else:
        write("route_protocol.json", protocol)
    start = perf_counter()
    processor = AutoProcessor.from_pretrained(WEIGHTS, local_files_only=True)
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    labels = list(LABELS)
    tokenized_labels = [tokenizer.encode(x, add_special_tokens=False) for x in labels]
    assert all(len(v) == 1 for v in tokenized_labels)
    codes = torch.tensor([v[0] for v in tokenized_labels], device="cuda")
    def messages(text):
        return [{"role":"system", "content":SYSTEM}, {"role":"user", "content":text}]

    prompts = {text: processor.apply_chat_template(messages(text), tokenize=False, add_generation_prompt=True)
               for text in texts}
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        WEIGHTS, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).eval().cuda()
    model_loaded = perf_counter()
    ordered = sorted(texts, key=lambda text: len(prompts[text]))
    decisions = {}
    print(f"{len(ordered)} distinct raw instructions, batch {BATCH}; {torch.cuda.get_device_name()}", flush=True)
    for i in range(0, len(ordered), BATCH):
        chunk = ordered[i:i+BATCH]
        batch = tokenizer([prompts[text] for text in chunk], padding=True, return_tensors="pt").to("cuda")
        logits = model(**batch, logits_to_keep=1, use_cache=False).logits[:, -1, codes].float()
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite next-token logits")
        for text, j in zip(chunk, logits.argmax(dim=-1).tolist(), strict=True):
            decisions[text] = LABELS[labels[j]]
        if i % (BATCH*10) == 0:
            print(f"classified {i+len(chunk)}/{len(ordered)}", flush=True)
    routes = read(OUT / "routes.json") if (OUT / "routes.json").exists() else {}
    for key, entries in inputs.items():
        routes[key] = [dict(qid=qid, instruction=text, route=decisions[text]) for qid, text in entries]
    write("routes.json", routes)
    write("route_run_" + "_".join(args.groups) + ".json", dict(unique_texts=len(decisions), total_inputs=sum(map(len, inputs.values())),
                                counts={key: dict(Counter(x["route"] for x in entries)) for key, entries in routes.items()},
                                model_load_seconds=model_loaded-start, elapsed_seconds=perf_counter()-start,
                                peak_memory_bytes=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(),
                                token_ids={c:v[0] for c,v in zip(labels, tokenized_labels)},
                                routes_sha256=hashlib.sha256((OUT/"routes.json").read_bytes()).hexdigest()))


if __name__ == "__main__":
    main()
