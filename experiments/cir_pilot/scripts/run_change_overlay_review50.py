"""Score the two existing candidates for both instructions of the preselected 50 pairs."""
import argparse
import ctypes
import os
import time
from collections import Counter
from pathlib import Path

from change_overlay import OVERLAY_SPEC, prepare_overlay, render_overlay
from run_change_overlay_dev import MODEL, MODES, OLD_HASH, OUT, read_image, score_marked, sha
from try_vlm_dev import DIRECT_PROMPT, ROOT, check_ac_power, digest, dump, make_prompt, model_signature, read

DEST = OUT / "review50"
MANIFEST = ROOT / "results/去参考图50对_20261118/manifest.json"
BASELINE = ROOT / "results/固定验证_20261118/baselines/macir_heldout/lincir_rankings.json"
ORIGINAL = ROOT / "results/固定验证_20261118/macir-heldout/direct" / OLD_HASH


def prepare():
    manifest = read(MANIFEST)
    assert sha(BASELINE) == manifest["source_sha256"]
    rows = {row["query_id"]: row for row in read(BASELINE)}
    split = read(ROOT / "results/frozen_split.json")
    dev_plan = read(OUT / "inference_plan.json")
    assert OVERLAY_SPEC == dev_plan["mask_spec"]
    assert sha(Path(__file__).with_name("change_overlay.py")) == dev_plan["implementation_sha256"]
    assert sha(ORIGINAL / "config.json") == dev_plan["original_config_sha256"]
    queries = []
    for pair in manifest["pairs"]:
        assert len(set(pair["targets"])) == len(set(pair["query_ids"])) == 2
        for qid, instruction in zip(pair["query_ids"], pair["instructions"]):
            row = rows[qid]
            assert row["reference_image"] == pair["reference_image"] and row["relative_caption"] == instruction
            top = [c["image"] for c in row["top100"][:10]]
            assert len(set(top)) == 10 and set(pair["targets"]).issubset(top)
            queries.append({"pair_id": pair["pair_id"], "query_id": qid, "reference": pair["reference_image"],
                            "instruction": instruction,
                            "candidates": [{"name": c, "original_rank": top.index(c)+1} for c in sorted(pair["targets"])]})
    ids = {q["query_id"] for q in queries}
    assert len(queries) == len(ids) == 100 and len({q["pair_id"] for q in queries}) == 50
    assert ids.issubset(split["heldout_ids"]) and ids.isdisjoint(split["development_ids"])
    plan = {"design": "All original 50 pairs, two queries x two designated candidates already retrieved in both original top tens. "
                      "Two-candidate diagnostic only. Resolve human judgments separately after both branches are complete.",
            "manifest_sha256": sha(MANIFEST), "baseline_sha256": sha(BASELINE), "original_config_hash": OLD_HASH,
            "development_plan_sha256": sha(OUT / "inference_plan.json"), "overlay_spec": OVERLAY_SPEC,
            "implementation_sha256": dev_plan["implementation_sha256"], "image_processor_size": dev_plan["image_processor_size"],
            "input": "original RGB reference + overlaid candidate, original direct prompt. No labels or names in prompt.",
            "old_pair_verification": "original file content hashes in old key, image identity, token count, image grids",
            "mode_order": list(MODES), "queries": queries, "expected_calls_per_mode": 200}
    file = DEST / "inference_plan.json"
    if file.is_file():
        assert plan == read(file), "Frozen review plan changed."
    else:
        dump(file, plan)
    return plan


def run(plan):
    from PIL import Image
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(20261118)
    assert torch.cuda.is_available()
    config = read(ORIGINAL / "config.json")
    assert model_signature(MODEL) == config["model"] and transformers.__version__ == config["transformers"]
    assert digest(DIRECT_PROMPT) == config["prompt_sha256"] and (config["attention"],config["dtype"]) == ("sdpa","bfloat16")
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, min_pixels=4096, max_pixels=200704)
    processor.image_processor.size = plan["image_processor_size"]
    tokens = [processor.tokenizer.encode(v, add_special_tokens=False) for v in ("Yes","No")]
    assert tokens == [[config["direct_choice_tokens"][v]] for v in ("Yes","No")]
    choices = [t[0] for t in tokens]
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                  attn_implementation="sdpa", local_files_only=True).eval().to("cuda")
    config_hash = digest(plan)[:16]
    new = Counter()
    records = {mode: [] for mode in MODES}
    for i, query in enumerate(plan["queries"], 1):
        ref, qid = query["reference"], query["query_id"]
        reference, ref_sha = read_image(ref, Image)
        prompt = make_prompt("direct", query["instruction"], None)
        content = [{"type":"image"}, {"type":"image"}, {"type":"text","text":prompt}]
        rendered = processor.apply_chat_template([{"role":"user","content":content}], tokenize=False, add_generation_prompt=True)
        for c in query["candidates"]:
            cand, rank = c["name"], c["original_rank"]
            candidate, cand_sha = read_image(cand, Image)
            original_key = digest({"config_hash": OLD_HASH, "query_id":qid, "prompt":prompt, "images":[
                {"name":ref,"sha256":ref_sha},{"name":cand,"sha256":cand_sha}]})
            old = read(ORIGINAL / "records" / f"{qid}_{rank-1:03d}_{original_key[:16]}.json")
            assert (old["cache_key"], old["status"], old["candidate"]) == (original_key, "ok", cand)
            mask = None
            for mode in MODES:
                record_path = DEST / mode / "records" / f"{qid}_{rank-1:03d}.json"
                key = digest([config_hash,mode,original_key])
                if record_path.is_file():
                    rec = read(record_path)
                    assert rec["cache_key"] == key and rec["status"] == "ok" and rec["candidate"] == cand
                else:
                    check_ac_power()
                    if mask is None:
                        mask, diagnostics = prepare_overlay(reference, candidate)
                    marked = render_overlay(candidate, mask, mode)
                    assert marked.size == candidate.size
                    score = score_marked(torch, processor, model, choices, rendered, reference, marked, old)
                    rec = {"pair_id": query["pair_id"], "query_id": qid, "reference": ref, "candidate": cand,
                           "original_rank": rank, "config_hash": config_hash, "original_cache_key": original_key,
                           "cache_key": key, "mode": mode, "status":"ok", "prompt_sha256":digest(prompt),
                           "overlay_diagnostics": diagnostics, **score}
                    dump(record_path, rec)
                    new[mode] += 1
                records[mode].append(rec)
        if i % 10 == 0:
            print("PROGRESS", i, "/ 100 reviewed queries", round(time.perf_counter()-started,1), flush=True)
    for mode, rows in records.items():
        assert len(rows) == len({(r["query_id"],r["candidate"]) for r in rows}) == 200
        dump(DEST / mode / "summary.json", {"complete":True, "pair_count":50, "query_count":100, "records":200,
             "invalid":0, "mode":mode, "config_hash":config_hash, "new_calls_this_invocation":new[mode],
             "model_forward_seconds_all_records": sum(r["seconds"] for r in rows),
             "paired_runner_wall_seconds_including_both_modes":time.perf_counter()-started,
             "peak_allocated_MiB": max(r["peak_allocated_MiB"] for r in rows)})
    print("COMPLETED fixed-pair scores", dict(new), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    plan = prepare()
    print("Plan frozen", digest(plan), flush=True)
    if not args.prepare_only:
        assert all(read(OUT / mode / "summary.json")["complete"] for mode in MODES), "Development inference is incomplete."
        check_ac_power()
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            run(plan)
        finally:
            if os.name == "nt":
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
