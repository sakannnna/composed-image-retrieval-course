"""Paired aligned/shifted overlay probe on the frozen 292-query development pool."""
import ctypes
import hashlib
import io
import os
import time
from pathlib import Path

from change_overlay import OVERLAY_SPEC, prepare_overlay, render_overlay
from try_vlm_dev import ROOT, DIRECT_PROMPT, check_ac_power, digest, dump, make_prompt, model_signature, read

OUT = ROOT / "results/变化定位_20261123"
BASE = ROOT / "results/development/lincir_rankings.json"
OLD = ROOT / "results/方案改进_20261118/vlm292"
OLD_HASH = "c423d02baa3cd5a3"
MODES = ("aligned", "shifted")
MODEL = ROOT / "weights/Qwen3-VL-2B-Instruct"
IMAGES = ROOT / "data/MACIR_dataset/images"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_image(name, image_type):
    data = (IMAGES / name).read_bytes()
    with image_type.open(io.BytesIO(data)) as image:
        return image.convert("RGB"), hashlib.sha256(data).hexdigest()


def score_marked(torch, processor, model, choices, rendered, reference, marked, old):
    inputs = processor(text=[rendered], images=[reference, marked], padding=True, return_tensors="pt").to("cuda")
    grid = inputs["image_grid_thw"].cpu().tolist()
    ntokens = int(inputs["input_ids"].shape[1])
    assert grid == old["image_grid_thw"] and ntokens == old["input_tokens"]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        result = model(**inputs, logits_to_keep=1, use_cache=False)
        logits = result.logits[0, -1, choices].float()
        assert bool(torch.isfinite(logits).all())
        y, n = logits.tolist()
        py, pn = logits.softmax(dim=0).tolist()
    torch.cuda.synchronize()
    return {"parsed": {"yes_logit": y, "no_logit": n, "yes_probability": py, "no_probability": pn},
            "image_grid_thw": grid, "input_tokens": ntokens, "seconds": time.perf_counter()-start,
            "peak_allocated_MiB": torch.cuda.max_memory_allocated()/2**20}


def finish(mode, rows, records, config_hash, new_calls, wall):
    ranked = []
    all_scores = records[mode]
    for row in rows:
        qid = row["query_id"]
        top = row["top100"][:10]
        results = [all_scores[qid, i] for i in range(10)]
        assert [v["candidate"] for v in results] == [c["image"] for c in top]
        indices = sorted(range(10), key=lambda i: -results[i]["parsed"]["yes_probability"])
        head = [top[i] for i in indices]
        order = [c["image"] for c in head]
        target = row["target_image"]
        rank = order.index(target) + 1 if target in order else row["target_rank"]
        ranked.append({**row, "base_rank": row["target_rank"], "target_rank": rank,
                       "top100": head + row["top100"][10:]})
    dump(OUT/mode/"rankings.json", ranked)
    values = list(all_scores.values())
    summary = {"complete": True, "mode": mode, "config_hash": config_hash, "query_count": len(ranked),
               "records": len(values), "invalid": 0, "new_calls_this_invocation": new_calls,
               "rankings_sha256": sha(OUT/mode/"rankings.json"),
               "model_forward_seconds_all_records": sum(r["seconds"] for r in values),
               "peak_allocated_MiB": max(r["peak_allocated_MiB"] for r in values),
               "paired_runner_wall_seconds_including_both_modes": wall,
               "recall_percent": {f"R@{k}": 100*sum(r["target_rank"] <= k for r in ranked)/len(ranked)
                                  for k in (1,5,10)}}
    dump(OUT/mode/"summary.json", summary)
    print("COMPLETED", mode, summary, flush=True)


def main():
    started = time.perf_counter()
    check_ac_power()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch
    import transformers
    import numpy
    import PIL
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    torch.set_num_threads(4)
    torch.manual_seed(20261118)
    assert torch.cuda.is_available()
    previous = OLD/"direct"/OLD_HASH
    config = read(previous/"config.json")
    assert model_signature(MODEL) == config["model"] and transformers.__version__ == config["transformers"]
    assert digest(DIRECT_PROMPT) == config["prompt_sha256"]
    assert config["dtype"] == "bfloat16" and config["attention"] == "sdpa"
    original_manifest = read(OLD/"probe_manifest.json")
    rows = read(BASE)
    split = read(ROOT/"results/frozen_split.json")
    ids = [r["query_id"] for r in rows]
    assert len(set(ids)) == len(rows) == 292 and set(ids) == set(split["development_ids"]) == set(original_manifest["query_ids"])
    assert not set(ids).intersection(split["heldout_ids"])
    for row in rows:
        names = [c["image"] for c in row["top100"][:10]]
        assert len(set(names)) == 10 and names == original_manifest["candidates"][str(row["query_id"])]
    plan = {"dataset": "MA-CIR 292 development, saved LinCIR first ten, no candidate injection",
            "original_config_hash": OLD_HASH, "original_config_sha256": sha(previous/"config.json"),
            "baseline_sha256": sha(BASE), "original_manifest_sha256": sha(OLD/"probe_manifest.json"),
            "query_ids": ids, "modes": MODES, "raw_input": "unchanged reference RGB + overlay candidate RGB + original direct prompt",
            "mask_spec": OVERLAY_SPEC, "implementation_sha256": sha(Path(__file__).with_name("change_overlay.py")),
            "image_processor_size": {"shortest_edge":4096, "longest_edge":200704},
            "sort": "Yes probability descending, initial LinCIR order for ties; tail unchanged",
            "primary": "R@1 on all 292; R@5, same-pool condition diagnostics; both aligned vs original and aligned vs shifted",
            "torch": str(torch.__version__), "pillow": PIL.__version__, "numpy": numpy.__version__,
            "batch_size": 1, "model": str(MODEL), "processor": "direct original RGB decoder, original grid/token parity required",
            "timing": "modes interleaved on same candidate, combined wall plus per-mode synchronized forward times"}
    plan["modes"] = list(MODES)
    if (OUT/"inference_plan.json").is_file():
        assert plan == read(OUT/"inference_plan.json"), "Inference plan changed"
    else:
        dump(OUT/"inference_plan.json", plan)
    config_hash = digest(plan)[:16]
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, min_pixels=4096, max_pixels=200704)
    processor.image_processor.size = plan["image_processor_size"]
    tokens = [processor.tokenizer.encode(choice, add_special_tokens=False) for choice in ("Yes","No")]
    assert tokens == [[config["direct_choice_tokens"][s]] for s in ("Yes","No")]
    choices = [v[0] for v in tokens]
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                attn_implementation="sdpa", local_files_only=True).eval().to("cuda")
    records = {mode:{} for mode in MODES}
    new = {mode:0 for mode in MODES}
    for ix,row in enumerate(rows,1):
        qid, ref = row["query_id"], row["reference_image"]
        prompt = make_prompt("direct", row["relative_caption"], None)
        content = [{"type":"image"},{"type":"image"},{"type":"text","text":prompt}]
        rendered = processor.apply_chat_template([{"role":"user","content":content}], tokenize=False, add_generation_prompt=True)
        reference, ref_sha = read_image(ref,Image)
        for j,c in enumerate(row["top100"][:10]):
            cand = c["image"]
            candidate, cand_sha = read_image(cand,Image)
            original_key = digest({"config_hash": OLD_HASH, "query_id":qid, "prompt":prompt, "images":[
                {"name":ref,"sha256":ref_sha},{"name":cand,"sha256":cand_sha}]})
            old = read(previous/"records"/f"{qid}_{j:03d}_{original_key[:16]}.json")
            assert old["cache_key"] == original_key and old["status"]=="ok" and old["candidate"] == cand
            mask = None
            for mode in MODES:
                path = OUT/mode/"records"/f"{qid}_{j:03d}.json"
                key = digest([config_hash,mode,original_key])
                if path.is_file():
                    rec = read(path)
                    assert rec["cache_key"] == key and rec["status"] == "ok" and rec["candidate"] == cand
                else:
                    check_ac_power()
                    if mask is None:
                        mask, diagnostics = prepare_overlay(reference, candidate)
                    marked = render_overlay(candidate, mask, mode)
                    assert marked.size==candidate.size
                    score = score_marked(torch, processor, model, choices, rendered, reference, marked, old)
                    del marked
                    rec = {"query_id":qid, "reference":ref, "candidate":cand, "original_rank":j+1, "config_hash":config_hash,
                           "original_cache_key":original_key, "cache_key":key, "mode":mode, "status":"ok", "prompt_sha256":digest(prompt),
                           "overlay_diagnostics":diagnostics, **score}
                    dump(path,rec)
                    new[mode]+=1
                records[mode][qid,j] = rec
            del candidate, mask
        del reference
        if ix % 10==0 or ix==1 or ix==len(rows):
            elapsed = time.perf_counter()-started
            dump(OUT/"progress.json",{"queries":ix,"expected":len(rows),"new":new,"wall":elapsed})
            print("PROGRESS",ix,"/",len(rows),"queries",round(elapsed,1),"sec",flush=True)
    for mode in MODES:
        finish(mode,rows,records,config_hash,new[mode],time.perf_counter()-started)


if __name__ == "__main__":
    if os.name=="nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name=="nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
