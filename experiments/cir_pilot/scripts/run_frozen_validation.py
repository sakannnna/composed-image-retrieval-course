"""Apply frozen direct/direct-edit configurations; resume automatically.

MA-CIR heldout excludes the reference exactly as its original baseline does.
CIRCO public validation retains it, matching the existing official protocol.
The model sees only two images and the original relative caption. Targets are
used solely after ordering, for recall or official-formula multi-positive AP.
"""
import argparse
import ctypes
import hashlib
import io
import math
import os
import time
import zipfile
from functools import lru_cache
from pathlib import Path

from try_vlm_dev import (ROOT, DIRECT_PROMPT, DIRECT_EDIT_PROMPT, check_ac_power,
                        digest, dump, make_prompt, model_signature, read)

DEFAULT_OUT = ROOT / "results/固定验证_20261118"
TOP_K = 10
GAP = 0.5
PROMPTS = {"direct": DIRECT_PROMPT, "direct-edit": DIRECT_EDIT_PROMPT}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(dataset, baseline_path=None):
    if dataset == "macir-heldout":
        baseline_path = baseline_path or DEFAULT_OUT / "baselines/macir_heldout/lincir_rankings.json"
        if not baseline_path.exists():
            raise FileNotFoundError(f"Heldout LinCIR rankings not ready: {baseline_path}")
        rows = read(baseline_path)
        byid = {q["query_id"]: q for q in rows}
        split_path = ROOT / "results/frozen_split.json"
        split = read(split_path)
        ids = split["heldout_ids"]
        assert len(rows) == len(byid) == len(ids) == 1621
        assert set(byid) == set(ids) and not set(ids) & set(split["development_ids"])
        image_root = Path(read(ROOT / "results/data_audit.json")["dataset_root"]) / "images"
        tasks = []
        for qid in ids:
            q = byid[qid]
            candidates = [c["image"] for c in q["top100"][:TOP_K]]
            assert len(candidates) == len(set(candidates)) == TOP_K
            assert q["reference_image"] not in [c["image"] for c in q["top100"]]
            tasks.append({"query_id": qid, "reference_id": q["reference_image"],
                          "reference_image": q["reference_image"], "instruction": q["relative_caption"],
                          "candidate_ids": candidates, "candidate_images": candidates})
        for name in {t["reference_image"] for t in tasks} | {n for t in tasks for n in t["candidate_images"]}:
            assert (image_root / name).is_file(), name
        protocol = {"reference_filtering": "remove reference, unchanged MA-CIR protocol",
                    "split_sha256": file_hash(split_path), "gallery_size": 2298}
    else:
        baseline_path = baseline_path or ROOT / "results/circo/lincir_rankings.json"
        rows = read(baseline_path)
        byid = {q["id"]: q for q in rows}
        data = ROOT / "data/circo"
        annotations_path = data / "annotations/val.json"
        metadata_path = data / "COCO2017_unlabeled/annotations/image_info_unlabeled2017.json"
        annotations = read(annotations_path)
        ids = [q["id"] for q in annotations]
        assert len(rows) == len(byid) == len(ids) == 220 and set(byid) == set(ids)
        names = {image["id"]: image["file_name"] for image in read(metadata_path)["images"]}
        assert len(names) == 123403
        tasks = []
        for annotation in annotations:
            qid = annotation["id"]
            q = byid[qid]
            assert q["reference_img_id"] == annotation["reference_img_id"]
            assert q["relative_caption"] == annotation["relative_caption"]
            candidates = q["top100"][:TOP_K]
            assert len(candidates) == len(set(candidates)) == TOP_K
            # Do not filter the reference: changing it would change the old
            # CIRCO baseline and its candidate pool before VLM re-ranking.
            tasks.append({"query_id": qid, "reference_id": q["reference_img_id"],
                          "reference_image": names[q["reference_img_id"]], "instruction": q["relative_caption"],
                          "candidate_ids": candidates, "candidate_images": [names[c] for c in candidates]})
        image_root = data / "unlabeled2017.zip"
        with zipfile.ZipFile(image_root) as archive:
            available = set(archive.namelist())
            for name in {t["reference_image"] for t in tasks} | {n for t in tasks for n in t["candidate_images"]}:
                assert "unlabeled2017/" + name in available, name
        protocol = {"reference_filtering": "none, unchanged official CIRCO/LinCIR protocol",
                    "annotations_sha256": file_hash(annotations_path), "metadata_sha256": file_hash(metadata_path),
                    "gallery_size": 123403, "scope": "previously inspected public validation; transfer check, not a new blind test"}
    manifest = {"dataset": dataset, "query_ids": ids, "query_count": len(ids), "top_k": TOP_K,
                "baseline_path": str(baseline_path.resolve()), "baseline_sha256": file_hash(baseline_path),
                "candidate_generator": "unchanged saved full-gallery LinCIR top10; no target injection",
                "prompts_sha256": {mode: digest(prompt) for mode, prompt in PROMPTS.items()},
                "fixed_gap_threshold": GAP, "gap_tolerance": 1e-6,
                "gap_units": "pure winner minus original top1 difference in Yes-minus-No logits",
                "policies": {"direct": ["lincir", "direct_pure", "gap0p50"], "direct-edit": ["lincir", "direct_pure"]},
                **protocol, "queries": tasks}
    plan = DEFAULT_OUT / "frozen_plan.json"
    if plan.exists():
        manifest["frozen_plan_sha256"] = file_hash(plan)
    return tasks, byid, manifest, image_root


def ap_at(order, positives, k):
    hits, precision_sum = 0, 0.0
    positive_set = set(positives)
    for rank, image in enumerate(order[:k], 1):
        if image in positive_set:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / min(len(positives), k)


def metrics(dataset, rows):
    n = len(rows)
    if dataset == "macir-heldout":
        return {"n": n, **{f"R@{k}": 100 * sum(q["target_rank"] <= k for q in rows) / n for k in (1, 5, 10)},
                "gained_top1_ids": [q["query_id"] for q in rows if q["base_rank"] > 1 and q["target_rank"] == 1],
                "lost_top1_ids": [q["query_id"] for q in rows if q["base_rank"] == 1 and q["target_rank"] > 1]}
    result = {"n": n,
              **{f"mAP@{k}": 100 * sum(q["ap"][str(k)] for q in rows) / n for k in (5, 10, 25, 50)},
              **{f"single_target_R@{k}": 100 * sum(q["target_img_id"] in q["top100"][:k] for q in rows) / n for k in (5, 10, 25, 50)},
              "any_annotated_positive_top1_percent": 100 * sum(q["top100"][0] in q["gt_img_ids"] for q in rows) / n}
    result["semantic_mAP@10"] = {aspect: 100 * sum(q["ap"]["10"] for q in rows if aspect in q["semantic_aspects"]) /
                               sum(aspect in q["semantic_aspects"] for q in rows)
                               for aspect in sorted({a for q in rows for a in q["semantic_aspects"]})}
    return result


def evaluate(dataset, mode, tasks, base, outputs):
    policies = ["lincir", "direct_pure"] + (["gap0p50"] if mode == "direct" else [])
    variants = {policy: [] for policy in policies}
    for task in tasks:
        qid, candidates = task["query_id"], task["candidate_ids"]
        records = outputs[qid]
        assert len(records) == TOP_K
        assert [r["candidate"] for r in records] == candidates
        valid = all(r["status"] == "ok" for r in records)
        order = sorted(range(TOP_K), key=lambda i: (-records[i]["parsed"]["yes_probability"], i)) if valid else list(range(TOP_K))
        winner = order[0]
        gain = None
        if valid:
            old, new = records[0]["parsed"], records[winner]["parsed"]
            gain = (new["yes_logit"] - new["no_logit"]) - (old["yes_logit"] - old["no_logit"])
        for policy in policies:
            keep = not valid or policy == "lincir" or (policy == "gap0p50" and gain < GAP - 1e-6)
            chosen = candidates if keep else [candidates[i] for i in order]
            # No target fields are read before this final evaluation stage.
            old = base[qid]
            row = {**old, "kept_original_order": keep, "invalid_query_fallback": not valid,
                   "new_winner_logit_gain": gain, "order_is_authoritative": True}
            if dataset == "macir-heldout":
                entries = {entry["image"]: entry for entry in old["top100"][:TOP_K]}
                row["top100"] = [entries[name] for name in chosen] + old["top100"][TOP_K:]
                row["base_rank"] = old["target_rank"]
                row["target_rank"] = chosen.index(old["target_image"]) + 1 if old["target_image"] in chosen else old["target_rank"]
            else:
                row["top100"] = chosen + old["top100"][TOP_K:]
                score_by_id = dict(zip(old["top100"], old["top100_scores"]))
                row["top100_scores"] = [score_by_id[image] for image in row["top100"]]
                row["positive_ranks"] = [chosen.index(image) + 1 if image in chosen else rank
                                         for image, rank in zip(old["gt_img_ids"], old["positive_ranks"])]
                row["base_ap"] = old["ap"]
                row["ap"] = {str(k): ap_at(row["top100"], old["gt_img_ids"], k) for k in (5, 10, 25, 50)}
            variants[policy].append(row)
    result = {}
    for policy, rows in variants.items():
        result[policy] = {"overall": metrics(dataset, rows),
                          "kept_original_order": sum(q["kept_original_order"] for q in rows),
                          "invalid_query_fallbacks": sum(q["invalid_query_fallback"] for q in rows)}
        if dataset == "macir-heldout":
            for field in ("condition_type", "composition_type"):
                result[policy][field] = {value: metrics(dataset, [q for q in rows if q[field] == value]) for value in sorted({q[field] for q in rows})}
    return variants, result


def main():
    wall_start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["macir-heldout", "circo-val"])
    parser.add_argument("--mode", choices=["direct", "direct-edit"], default="direct")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT, help="root containing one folder per dataset")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--model-path", type=Path, default=ROOT / "weights/Qwen3-VL-2B-Instruct")
    parser.add_argument("--limit", type=int, default=0, help="maximum NEW calls; zero runs all; exact caches always resume")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    tasks, base, manifest, image_root = prepare(args.dataset, args.baseline)
    output = args.output_dir / args.dataset
    manifest_path = output / "probe_manifest.json"
    if manifest_path.exists():
        assert read(manifest_path) == manifest, "Frozen manifest changed; do not mix validation protocols"
    dump(manifest_path, manifest)
    if args.prepare_only:
        print("PREPARED", args.dataset, len(tasks), "queries;", len(tasks) * TOP_K, "calls per mode;", manifest["reference_filtering"], flush=True)
        return
    check_ac_power()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    torch.set_num_threads(4)
    torch.manual_seed(20261118)
    assert torch.cuda.is_available()
    # Same exact configuration fields and hash as the original direct probes.
    config = {"model": model_signature(args.model_path), "max_pixels": 200704, "min_pixels": 4096,
              "dtype": "bfloat16", "attention": "sdpa", "generation": "greedy", "max_new_tokens": 24,
              "transformers": transformers.__version__, "prompt_sha256": digest(PROMPTS[args.mode]), "mode": args.mode}
    config_hash = digest(config)[:16]
    expected_hash = {"direct": "c423d02baa3cd5a3", "direct-edit": "ec4ecb59128a66c1"}[args.mode]
    assert config_hash == expected_hash, f"Frozen model/prompt/runtime configuration changed: {config_hash} != {expected_hash}"
    run_dir = output / args.mode / config_hash
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True, min_pixels=4096, max_pixels=200704)
    processor.image_processor.size = {"longest_edge": 200704, "shortest_edge": 4096}
    tokens = [processor.tokenizer.encode(choice, add_special_tokens=False) for choice in ("Yes", "No")]
    assert all(len(ids) == 1 for ids in tokens) and tokens[0] != tokens[1]
    choices = [ids[0] for ids in tokens]
    config["direct_choice_tokens"] = {"Yes": choices[0], "No": choices[1]}
    config["direct_score"] = "softmax over next-token Yes/No logits; conditional preference, not calibrated confidence"
    dump(run_dir / "config.json", config)
    load_start = time.perf_counter()
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model_path, torch_dtype=torch.bfloat16,
                    attn_implementation="sdpa", local_files_only=True).eval().to("cuda")
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_start
    print("MODEL_LOADED", args.dataset, args.mode, config_hash, round(load_seconds, 2), "seconds", flush=True)
    archive = zipfile.ZipFile(image_root) if args.dataset == "circo-val" else None

    @lru_cache(maxsize=32)
    def image_bytes(name):
        return archive.read("unlabeled2017/" + name) if archive else (image_root / name).read_bytes()

    hashes, outputs = {}, {}
    new_calls, cache_hits, inference_seconds, reused_seconds = 0, 0, 0.0, 0.0
    stop = False

    def save_summary():
        complete = sum(len(outputs.get(t["query_id"], [])) == TOP_K for t in tasks)
        done = complete == len(tasks)
        summary = {"dataset": args.dataset, "mode": args.mode, "config_hash": config_hash,
                   "probe": {k: v for k, v in manifest.items() if k != "queries"},
                   "all_queries_complete": done, "complete_queries": complete,
                   "expected_queries": len(tasks), "expected_calls": len(tasks) * TOP_K,
                   "new_calls_this_invocation": new_calls, "cache_hits_this_invocation": cache_hits,
                   "processed_model_calls_this_invocation": new_calls + cache_hits,
                   "new_model_inference_seconds": inference_seconds, "cached_inference_seconds_reused": reused_seconds,
                   "load_seconds": load_seconds, "invalid_records": sum(r["status"] != "ok" for rs in outputs.values() for r in rs),
                   "score_interpretation": "Yes/No conditional preference, not calibrated confidence",
                   "frozen_policy": "pure probability ordering, original-rank tie break; direct additionally uses fixed logit gain >= 0.5 - 1e-6; any invalid candidate falls back the entire query",
                   "complete_metrics_only": True}
        if done:
            variants, result = evaluate(args.dataset, args.mode, tasks, base, outputs)
            summary["metrics"] = result
            summary["ranking_paths"] = {}
            for policy, rows in variants.items():
                path = run_dir / f"{policy}_rankings.json"
                dump(path, rows)
                summary["ranking_paths"][policy] = str(path.resolve())
            dump(run_dir / "metrics.json", result)
        summary["wall_seconds_this_invocation"] = time.perf_counter() - wall_start
        summary["wall_time_scope"] = "Includes setup/load/cache checks/image I/O/preprocessing/inference/evaluation/ranking writes; excludes final summary writes. Historical cached inference is separate."
        dump(run_dir / "summary.json", summary)
        dump(output / f"{args.mode}_latest_summary.json", summary)
        return summary

    for query_index, task in enumerate(tasks, 1):
        qid = task["query_id"]
        outputs[qid] = []
        prompt = make_prompt(args.mode, task["instruction"], None)
        for index, (candidate, candidate_image) in enumerate(zip(task["candidate_ids"], task["candidate_images"])):
            names = [task["reference_image"], candidate_image]
            for name in names:
                if name not in hashes:
                    hashes[name] = hashlib.sha256(image_bytes(name)).hexdigest()
            key = digest({"config_hash": config_hash, "query_id": qid, "prompt": prompt,
                          "images": [{"name": name, "sha256": hashes[name]} for name in names]})
            cache_path = run_dir / "records" / f"{qid}_{index:03d}_{key[:16]}.json"
            if cache_path.exists():
                record = read(cache_path)
                assert record["cache_key"] == key and record["candidate"] == candidate
                cache_hits += 1
                reused_seconds += record["seconds"]
            else:
                if args.limit and new_calls >= args.limit:
                    stop = True
                    break
                check_ac_power()
                images = []
                for name in names:
                    with Image.open(io.BytesIO(image_bytes(name))) as image:
                        images.append(image.convert("RGB"))
                content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
                rendered = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[rendered], images=images, padding=True, return_tensors="pt").to("cuda")
                grid = inputs["image_grid_thw"].cpu().tolist()
                input_tokens = int(inputs["input_ids"].shape[1])
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                tick = time.perf_counter()
                parsed, error = None, None
                try:
                    with torch.inference_mode():
                        result = model(**inputs, logits_to_keep=1, use_cache=False)
                        logits = result.logits[0, -1, choices].float()
                        probabilities = torch.softmax(logits, dim=-1)
                        assert bool(torch.isfinite(logits).all())
                        parsed = {"yes_probability": float(probabilities[0]), "no_probability": float(probabilities[1]),
                                  "yes_logit": float(logits[0]), "no_logit": float(logits[1])}
                        del result, logits, probabilities
                except (RuntimeError, AssertionError) as exc:
                    error = f"{type(exc).__name__}: {str(exc)[:1000]}"
                torch.cuda.synchronize()
                seconds = time.perf_counter() - tick
                record = {"dataset": args.dataset, "query_id": qid, "reference": task["reference_image"],
                          "candidate": candidate, "candidate_image": candidate_image, "cache_key": key,
                          "prompt_sha256": digest(prompt), "config_hash": config_hash,
                          "status": "ok" if parsed is not None else "invalid", "parsed": parsed, "error": error,
                          "seconds": seconds, "input_tokens": input_tokens, "image_grid_thw": grid,
                          "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
                          "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20}
                dump(cache_path, record)
                new_calls += 1
                inference_seconds += seconds
                del inputs
                if error and "out of memory" in error.lower():
                    outputs[qid].append(record)
                    save_summary()
                    raise RuntimeError("CUDA OOM; saved cache. Do not silently change frozen image resolution.")
            outputs[qid].append(record)
        if query_index % 20 == 0 or stop:
            summary = save_summary()
            print("PROGRESS", args.dataset, args.mode, summary["complete_queries"], "/", len(tasks),
                  "new", new_calls, "cached", cache_hits, "wall", round(summary["wall_seconds_this_invocation"], 1), flush=True)
        if stop:
            break
    summary = save_summary()
    if archive:
        archive.close()
    print("SAVED", str(run_dir), "complete", summary["all_queries_complete"], flush=True)
    if summary["all_queries_complete"]:
        for policy, values in summary["metrics"].items():
            print(policy, values["overall"], flush=True)


if __name__ == "__main__":
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
