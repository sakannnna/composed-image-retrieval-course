"""Development-only guard comparing the LinCIR and pure-VLM winners.

Two swapped image orders are scored with next-token A/B logits. No training,
target labels, condition-type labels, or query-specific prompt rules are used.
Only a supported new winner activates the pure-VLM top-K order; otherwise the
whole query keeps LinCIR order, including queries with the same original winner.
"""
import argparse
import collections
import hashlib
import math
import os
import time
from pathlib import Path

from try_vlm_dev import ROOT, check_ac_power, digest, dump, model_signature, read


GENERIC_PROMPT = """Image 1 is the REFERENCE. Image 2 is candidate A. Image 3 is candidate B.
User modification: {instruction}
Which candidate better satisfies the requested modification while retaining the essential reference subject and context? Compare both candidates to the reference. Unspecified lighting and background may vary when they do not change the request's meaning.
Choose the better candidate. Answer A or B only."""

EDIT_AWARE_PROMPT = """Image 1 is the REFERENCE. Image 2 is candidate A. Image 3 is candidate B.
User modification: {instruction}
Which candidate better executes this modification while retaining the essential reference content?
Locate the object referred to by left/right, near/far, size, or another relation in the REFERENCE first; check that the requested object was changed.
For removal, the specified old object must disappear. For replacement, the specified old object must disappear and the requested new object must appear; merely adding the new object is insufficient. For addition, the requested new content must appear.
For an attribute change, the referred object must remain with the requested new attribute; deleting it is not a valid attribute change.
Unrequested changes to major people, animals, or objects are evidence against a candidate, but do not reject harmless extra details automatically. Allow lighting, background, or pose changes that do not alter the request's meaning.
Compare both candidates and choose the better one. Answer A or B only."""

PROMPTS = {"generic": GENERIC_PROMPT, "edit-aware": EDIT_AWARE_PROMPT}


def prepare(source):
    manifest = read(source / "probe_manifest.json")
    summary = read(source / "direct_latest_summary.json")
    assert summary["probe"] == manifest
    ids, k = manifest["query_ids"], manifest["top_k"]
    split = read(ROOT / "results/frozen_split.json")
    assert len(ids) == len(set(ids))
    assert set(ids) <= set(split["development_ids"])
    assert not set(ids) & set(split["heldout_ids"])
    source_split = "development" if "development" in manifest["candidate_generator"] else "pilot"
    base = {q["query_id"]: q for q in read(ROOT / f"results/{source_split}/lincir_rankings.json")}
    observed = {q["query_id"]: q for q in summary["evaluation"]["rows"]}
    assert set(observed) == set(ids), "Complete the direct probe before comparing its winners"
    tasks = []
    for qid in ids:
        q = base[qid]
        candidates = manifest["candidates"][str(qid)]
        assert candidates == [p["image"] for p in q["top100"][:k]]
        assert len(set(candidates)) == k and q["reference_image"] not in candidates
        scored = {p["image"]: p["semantic_score"] for p in observed[qid]["top_k"]}
        assert set(scored) == set(candidates)
        usable = all(v is not None and math.isfinite(v) for v in scored.values())
        order = sorted(range(k), key=lambda i: (-scored[candidates[i]], i)) if usable else list(range(k))
        pure_order = [candidates[i] for i in order]
        tasks.append({"query_id": qid, "reference": q["reference_image"],
                      "instruction": q["relative_caption"], "candidates": candidates,
                      "pure_order": pure_order, "lincir_winner": candidates[0],
                      "pure_winner": pure_order[0], "source_scores_valid": usable,
                      "needs_comparison": usable and pure_order[0] != candidates[0]})
    return tasks, base, manifest, summary


def metric(rows, base):
    n = len(rows)
    return {"n": n, **{f"R@{k}": 100 * sum(r["target_rank"] <= k for r in rows) / n for k in (1, 5, 10)},
            "gained_top1_ids": [r["query_id"] for r in rows if r["target_rank"] == 1 and base[r["query_id"]]["target_rank"] != 1],
            "lost_top1_ids": [r["query_id"] for r in rows if r["target_rank"] != 1 and base[r["query_id"]]["target_rank"] == 1]}


def evaluate(tasks, records, base, k):
    """Attach target labels only after the guarded image order is decided."""
    variants = {"mean_logit": [], "both_orders": []}
    decisions = []
    for task in tasks:
        qid = task["query_id"]
        pair = records.get(qid, [])
        valid = task["needs_comparison"] and len(pair) == 2 and all(r["status"] == "ok" for r in pair)
        margins = [r["parsed"]["pure_logit_margin"] for r in pair] if valid else []
        mean = sum(margins) / 2 if valid else None
        accepts = {"mean_logit": valid and mean > 0, "both_orders": valid and min(margins) > 0}
        decisions.append({"query_id": qid, "needs_comparison": task["needs_comparison"],
                          "valid_comparison": valid, "pure_logit_margins": margins,
                          "mean_pure_logit_margin": mean, "accepts": accepts,
                          "order_disagrees": valid and (margins[0] > 0) != (margins[1] > 0)})
        for name, accept in accepts.items():
            names = task["pure_order"] if accept else task["candidates"]
            old = base[qid]
            target_rank = names.index(old["target_image"]) + 1 if old["target_image"] in names else old["target_rank"]
            variants[name].append({**{key: value for key, value in old.items() if key not in ("top100", "target_rank")},
                                   "target_rank": target_rank, "base_rank": old["target_rank"],
                                   "guard_accepts_pure": bool(accept),
                                   "top100": [{"image": image, "score": (k - i) / k} for i, image in enumerate(names)] + old["top100"][k:],
                                   "score_caveat": "Top-K scores encode final order only; unchanged tail scores use the original retrieval scale."})
    metrics = {}
    for name, rows in variants.items():
        metrics[name] = {"overall": metric(rows, base), "accepted_queries": sum(r["guard_accepts_pure"] for r in rows)}
        for field in ("condition_type", "composition_type"):
            metrics[name][field] = {value: metric([r for r in rows if r[field] == value], base) for value in sorted({r[field] for r in rows})}
    return variants, metrics, decisions


def main():
    wall_start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-vlm", type=Path, default=ROOT / "results/方案试跑_20261118/vlm100")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--prompt", choices=list(PROMPTS), default="generic")
    parser.add_argument("--max-pixels", type=int, default=200704)
    parser.add_argument("--limit", type=int, default=0, help="limit NEW calls; zero runs all, each changed winner needs two calls")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    tasks, base, source_manifest, source_summary = prepare(args.source_vlm)
    output = args.output_dir or ROOT / f"results/方案改进_20261118/pairwise{len(tasks)}"
    manifest = {"query_ids": source_manifest["query_ids"], "top_k": source_manifest["top_k"],
                "source_direct_config_hash": source_summary["config_hash"],
                "source_manifest_sha256": hashlib.sha256((args.source_vlm / "probe_manifest.json").read_bytes()).hexdigest(),
                "split": "development only", "heldout_accessed": False,
                "eligible_query_ids": [t["query_id"] for t in tasks if t["needs_comparison"]],
                "tasks": tasks}
    manifest_path = output / "pairwise_manifest.json"
    if manifest_path.exists():
        assert read(manifest_path) == manifest, "Different source winners: use a separate output directory"
    dump(manifest_path, manifest)
    if args.prepare_only:
        print("PREPARED", len(tasks), "queries;", len(manifest["eligible_query_ids"]), "changed winners;",
              2 * len(manifest["eligible_query_ids"]), "model calls per prompt", flush=True)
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
    if args.model_path is None:
        source_config = read(args.source_vlm / "direct" / source_summary["config_hash"] / "config.json")
        args.model_path = Path(source_config["model"]["path"])
    config = {"model": model_signature(args.model_path), "prompt_name": args.prompt,
              "prompt_sha256": digest(PROMPTS[args.prompt]), "max_pixels": args.max_pixels,
              "min_pixels": 4096, "dtype": "bfloat16", "attention": "sdpa",
              "transformers": transformers.__version__, "score": "next-token A/B logit margin; two swapped orders",
              "cache_version": 1}
    config_hash = digest(config)[:16]
    run_dir = output / args.prompt / config_hash
    dump(run_dir / "config.json", config)
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    processor.image_processor.size = {"longest_edge": args.max_pixels, "shortest_edge": 4096}
    token_ids = [processor.tokenizer.encode(choice, add_special_tokens=False) for choice in ("A", "B")]
    assert all(len(ids) == 1 for ids in token_ids) and token_ids[0] != token_ids[1], token_ids
    choice_tokens = [ids[0] for ids in token_ids]
    load_start = time.perf_counter()
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model_path, torch_dtype=torch.bfloat16,
                attn_implementation="sdpa", local_files_only=True).eval().to("cuda")
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_start
    print("MODEL_LOADED", round(load_seconds, 2), "seconds; A/B tokens", choice_tokens, flush=True)
    image_root = Path(read(ROOT / "results/data_audit.json")["dataset_root"]) / "images"
    image_hashes, outputs = {}, {}
    new_calls, cache_hits, inference_seconds, reused_seconds = 0, 0, 0.0, 0.0
    stop = False

    def save_summary():
        completed = sum(len(outputs.get(qid, [])) == 2 for qid in manifest["eligible_query_ids"])
        all_done = completed == len(manifest["eligible_query_ids"])
        summary = {"prompt": args.prompt, "config_hash": config_hash, "probe": manifest,
                   "choice_tokens": {"A": choice_tokens[0], "B": choice_tokens[1]},
                   "comparison_queries_completed": completed, "all_queries_complete": all_done,
                   "new_calls_this_invocation": new_calls, "cache_hits_this_invocation": cache_hits,
                   "processed_model_calls_this_invocation": new_calls + cache_hits,
                   "load_seconds": load_seconds, "new_model_inference_seconds": inference_seconds,
                   "cached_inference_seconds_reused": reused_seconds,
                   "invalid_records": sum(r["status"] != "ok" for rs in outputs.values() for r in rs),
                   "guard_definition": "Only different winners are compared. Accept pure-VLM top-K if mean signed logit margin > 0 or both margins > 0, respectively; otherwise retain the entire LinCIR order. Unchanged winners also retain LinCIR. Invalid or tied comparisons retain LinCIR.",
                   "warning": "Development diagnostics; two fixed prompts and two decision rules, not independent validation. Conditional A/B probabilities are not calibrated confidence."}
        if all_done:
            variants, metrics, decisions = evaluate(tasks, outputs, base, manifest["top_k"])
            summary["metrics"] = metrics
            summary["decisions"] = decisions
            for name, rows in variants.items():
                dump(run_dir / f"{name}_rankings.json", rows)
            dump(run_dir / "metrics.json", metrics)
        summary["wall_seconds_this_invocation"] = time.perf_counter() - wall_start
        summary["wall_time_scope"] = "This invocation through evaluation and ranking writes; excludes final summary writes. Historical cached inference time is separate."
        dump(run_dir / "summary.json", summary)
        dump(output / f"{args.prompt}_latest_summary.json", summary)
        return summary

    for task in tasks:
        if not task["needs_comparison"]:
            continue
        qid = task["query_id"]
        outputs[qid] = []
        prompt = PROMPTS[args.prompt].format(instruction=task["instruction"])
        for order in ("pure_A", "pure_B"):
            a, b = ((task["pure_winner"], task["lincir_winner"]) if order == "pure_A" else
                    (task["lincir_winner"], task["pure_winner"]))
            names = [task["reference"], a, b]
            for name in names:
                if name not in image_hashes:
                    image_hashes[name] = hashlib.sha256((image_root / name).read_bytes()).hexdigest()
            key = digest({"config_hash": config_hash, "query_id": qid, "prompt": prompt,
                          "images": [{"name": name, "sha256": image_hashes[name]} for name in names]})
            cache_path = run_dir / "records" / f"{qid}_{order}_{key[:16]}.json"
            if cache_path.exists():
                record = read(cache_path)
                assert record["cache_key"] == key and record["candidate_a"] == a and record["candidate_b"] == b
                cache_hits += 1
                reused_seconds += record["seconds"]
            else:
                if args.limit and new_calls >= args.limit:
                    stop = True
                    break
                check_ac_power()
                images = []
                for name in names:
                    with Image.open(image_root / name) as image:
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
                        logits = result.logits[0, -1, choice_tokens].float()
                        probs = torch.softmax(logits, dim=-1)
                        assert bool(torch.isfinite(logits).all()), "Nonfinite A/B logits"
                        margin = float(logits[0] - logits[1])
                        parsed = {"a_logit": float(logits[0]), "b_logit": float(logits[1]),
                                  "a_probability": float(probs[0]), "b_probability": float(probs[1]),
                                  "pure_logit_margin": margin if order == "pure_A" else -margin}
                        del result, logits, probs
                except (RuntimeError, AssertionError) as exc:
                    error = f"{type(exc).__name__}: {str(exc)[:1000]}"
                torch.cuda.synchronize()
                seconds = time.perf_counter() - tick
                record = {"query_id": qid, "order": order, "reference": task["reference"],
                          "candidate_a": a, "candidate_b": b, "cache_key": key,
                          "config_hash": config_hash, "prompt_sha256": digest(prompt),
                          "status": "ok" if parsed is not None else "invalid", "parsed": parsed,
                          "error": error, "seconds": seconds, "input_tokens": input_tokens,
                          "image_grid_thw": grid, "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
                          "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20}
                dump(cache_path, record)
                new_calls += 1
                inference_seconds += seconds
                del inputs
                print(args.prompt, qid, order, record["status"], round(seconds, 2), "s", flush=True)
                if error and "out of memory" in error.lower():
                    raise RuntimeError("CUDA OOM; record saved. Reduce max-pixels for a separate configuration.")
            outputs[qid].append(record)
        save_summary()
        if stop:
            break
    summary = save_summary()
    print("SAVED", str(run_dir), flush=True)
    if summary["all_queries_complete"]:
        for name, metrics in summary["metrics"].items():
            print(name, metrics["overall"], flush=True)


if __name__ == "__main__":
    main()
