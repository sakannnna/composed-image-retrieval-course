"""Run the single-candidate, no-reference arm of the 50-pair MA-CIR audit."""
import ctypes
import hashlib
import io
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from try_vlm_dev import DIRECT_PROMPT, check_ac_power, digest, dump, model_signature, read

MODEL_PATH = ROOT / "weights/Qwen3-VL-2B-Instruct"
IMAGE_DIR = ROOT / "data/MACIR_dataset/images"
ORIGINAL_CONFIG = ROOT / "results/固定验证_20261118/macir-heldout/direct/c423d02baa3cd5a3/config.json"
TEMPLATE = """The image is a CANDIDATE retrieved from an existing gallery.
User modification: {instruction}
Judge whether the candidate satisfies the user's change. Unspecified background, pose and lighting may vary. Do not require an attribute that the user wants changed to remain unchanged.
Does the candidate satisfy the modified retrieval request? Answer Yes or No only."""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def freeze(path, payload):
    if path.exists():
        assert read(path) == payload, f"Frozen configuration or manifest differs: {path}"
    else:
        dump(path, payload)
    return sha(path.read_bytes())


def tasks_from(manifest):
    tasks = []
    pairs = manifest["pairs"]
    assert len(pairs) == len({p["pair_id"] for p in pairs}) == 50
    for pair in pairs:
        labels_for_reporting = list(zip(pair["query_ids"], pair["instructions"], strict=True))
        # Canonical image order removes the pairing of candidates with their labels.
        candidates = sorted(set(pair["targets"]))
        assert len(labels_for_reporting) == 2 and len(candidates) == 2
        for qid, instruction in labels_for_reporting:
            assert isinstance(qid, int) and isinstance(instruction, str) and instruction.strip()
            for candidate in candidates:
                assert Path(candidate).name == candidate and (IMAGE_DIR / candidate).is_file()
                tasks.append((pair["pair_id"], qid, instruction, candidate))
    assert len(tasks) == len({(p, q, c) for p, q, _, c in tasks}) == 200
    return tasks


def measure_candidate(model, processor, choices, prompt, data, torch, Image):
    with Image.open(io.BytesIO(data)) as original:
        candidate_image = original.convert("RGB")
    content = [{"type": "image"}, {"type": "text", "text": prompt}]
    rendered = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[rendered], images=[candidate_image], padding=True, return_tensors="pt").to("cuda")
    grid = inputs["image_grid_thw"].cpu().tolist()
    assert len(grid) == 1
    tokens = int(inputs["input_ids"].shape[1])
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        predictions = model(**inputs, logits_to_keep=1, use_cache=False)
        logits = predictions.logits[0, -1, choices].float()
        assert bool(torch.isfinite(logits).all())
        yes_logit, no_logit = (float(x) for x in logits)
        yes_probability, no_probability = (float(x) for x in torch.softmax(logits, dim=-1))
    torch.cuda.synchronize()
    return dict(yes_logit=yes_logit, no_logit=no_logit, margin=yes_logit - no_logit,
                yes_probability=yes_probability, no_probability=no_probability, grid_thw=grid,
                input_tokens=tokens, seconds=time.perf_counter() - started,
                peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)


def main():
    wall = time.perf_counter()
    check_ac_power()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from PIL import Image

    torch.set_num_threads(4)
    torch.manual_seed(20261118)
    assert torch.cuda.is_available()
    previous = read(ORIGINAL_CONFIG)
    assert model_signature(MODEL_PATH) == previous["model"]
    assert previous["prompt_sha256"] == digest(DIRECT_PROMPT)
    assert previous["transformers"] == transformers.__version__
    processor = AutoProcessor.from_pretrained(MODEL_PATH, local_files_only=True, min_pixels=4096, max_pixels=200704)
    processor.image_processor.size = {"longest_edge": 200704, "shortest_edge": 4096}
    tokens = [processor.tokenizer.encode(c, add_special_tokens=False) for c in ("Yes", "No")]
    assert tokens == [[previous["direct_choice_tokens"]["Yes"]], [previous["direct_choice_tokens"]["No"]]]
    choices = [v[0] for v in tokens]
    assert previous["dtype"] == "bfloat16" and previous["attention"] == "sdpa"
    assert previous["max_pixels"] == 200704 and previous["min_pixels"] == 4096
    manifest_path = HERE / "manifest.json"
    manifest_sha = sha(manifest_path.read_bytes())
    tasks = tasks_from(read(manifest_path))
    config = {"reference_off_template": TEMPLATE, "reference_on_template": DIRECT_PROMPT,
              "full_input_config_sha256": sha(ORIGINAL_CONFIG.read_bytes()), "model": previous["model"],
              "prompt_change": "Use singular candidate role and remove retaining reference subject/context and comparing both images. Other scoring instructions unchanged.",
              "model_inputs": ["candidate RGB pixels", "original instruction inserted in fixed template"],
              "preprocessing": "single-image grid, direct PIL convert RGB, min 4096 max 200704 pixels",
              "transformers": transformers.__version__, "torch": str(torch.__version__), "cuda": str(torch.version.cuda),
              "device": torch.cuda.get_device_name(), "dtype": "bfloat16", "attention": "sdpa", "batch": 1,
              "seed":20261118, "choice_tokens": choices, "score": "next-token Yes logit minus No logit",
              "cache_identity": "configuration file SHA256, rendered prompt, candidate image byte SHA256",
              "manifest_sha256": manifest_sha}
    config_sha = freeze(HERE / "no_reference_config.json", config)
    load_start = time.perf_counter()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).eval().to("cuda")
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_start
    records = []
    fresh_count = 0
    inference_seconds = 0.0
    for pair_id, qid, instruction, candidate in tasks:
        check_ac_power()
        data = (IMAGE_DIR / candidate).read_bytes()
        image_sha = sha(data)
        prompt = TEMPLATE.format(instruction=instruction)
        key = digest([config_sha, prompt, image_sha])
        file = HERE / "no_ref_cache" / f"{key}.json"
        if file.exists():
            record = read(file)
            assert record["cache_key"] == key and record["image_sha256"] == image_sha
        else:
            record = measure_candidate(model, processor, choices, prompt, data, torch, Image)
            record.update(image_sha256=image_sha, cache_key=key, prompt_sha256=sha(prompt.encode("utf-8")))
            dump(file, record)
            fresh_count += 1
            inference_seconds += record["seconds"]
        records.append(dict(pair_id=pair_id, query_id=qid, candidate=candidate, **record))
        if len(records) % 40 == 0:
            print("Scored", len(records), "of", len(tasks), flush=True)
    assert len(records) == 200
    result = {"complete": True, "manifest_sha256": manifest_sha, "config_sha256": config_sha,
              "logical_count": len(records), "new_calls": fresh_count, "cache_hits": len(records)-fresh_count,
              "new_inference_seconds": inference_seconds, "load_seconds": load_seconds,
              "peak_allocated_MiB": max(r["peak_allocated_MiB"] for r in records),
              "peak_reserved_MiB": max(r["peak_reserved_MiB"] for r in records),
              "wall_seconds": time.perf_counter()-wall,
              "wall_scope": "Imports, manifest/config validation, model load, image I/O, preprocessing, all forwards and per-record persistence. Excludes final aggregate JSON write.",
              "records": records}
    dump(HERE / "no_reference_scores.json", result)
    print("Completed", len(records), "logical scores;", fresh_count, "new calls", flush=True)


if __name__ == "__main__":
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
