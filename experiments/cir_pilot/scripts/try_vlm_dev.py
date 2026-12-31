"""Small, frozen MA-CIR development-only VLM probe. No training.

Example (use a Python environment supporting Qwen3-VL):
  python try_vlm_dev.py --model-path /local/Qwen3-VL-2B-Instruct --mode constraints
  python try_vlm_dev.py --model-path /local/Qwen3-VL-2B-Instruct --mode direct
  python try_vlm_dev.py --model-path /local/Qwen3-VL-2B-Instruct --mode structured
  python try_vlm_dev.py --model-path /local/Qwen3-VL-2B-Instruct --mode structured-v2 --limit 10

--limit limits NEW model calls, useful for a one-call smoke test. Completed
cache entries are reused. Partial queries never enter reported retrieval metrics.
--prepare-only writes the fixed manifest without importing torch/transformers.
Only reference image, original user text, candidate image and generated
constraints enter model prompts. Dataset labels are read only by evaluation.
"""
import argparse
import collections
import ctypes
import hashlib
import json
import math
import os
import random
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results/方案试跑_20261118/vlm"
DEVELOPMENT_OUT = ROOT / "results/方案改进_20261118/vlm292"
SEED = 20261118
CONSTRAINT_PROMPT = """You are preparing a composed image retrieval query.
The image is the REFERENCE. The user wants to find an existing image after this modification:
{instruction}
Return JSON only, with these exact keys:
{{"target_description":"one short description of the desired image","required":["up to two essential conditions that must hold in the candidate"],"forbidden":["up to two things that must NOT be present after an explicit removal/replacement"],"preserve":["up to two essential reference subjects/relations that must remain"]}}
Each condition must be a short independently checkable statement. Use [] when not needed.
Do not preserve an attribute the user asks to change. Do not require unchanged background, pose or lighting unless necessary for the instruction. Do not invent unseen details. Do not include explanations."""
DIRECT_PROMPT = """The first image is the REFERENCE. The second image is a CANDIDATE retrieved from an existing gallery.
User modification: {instruction}
Judge whether the candidate satisfies the user's change while retaining the essential reference subject/context. Compare both images. Unspecified background, pose and lighting may vary. Do not require an attribute that the user wants changed to remain unchanged.
Does the candidate satisfy the modified retrieval request? Answer Yes or No only."""
DIRECT_EDIT_PROMPT = """The first image is the REFERENCE. The second image is a CANDIDATE retrieved from an existing gallery.
User modification: {instruction}
Judge whether the candidate executes this modification while retaining the essential reference content.
Locate the object referred to by left/right, near/far, size, or another relation in the REFERENCE first; check that the requested object was changed.
For removal, the specified old object must disappear. For replacement, the specified old object must disappear and the requested new object must appear; merely adding the new object is insufficient. For addition, the requested new content must appear.
For an attribute change, the referred object must remain with the requested new attribute; deleting it is not a valid attribute change.
Unrequested changes to major people, animals, or objects are evidence against a candidate, but do not reject harmless extra details automatically. Allow lighting, background, or pose changes that do not alter the request's meaning.
Does the candidate satisfy the modified retrieval request? Answer Yes or No only."""
STRUCTURED_PROMPT = """The first image is the REFERENCE. The second image is a CANDIDATE.
User modification: {instruction}
Conditions derived from the reference and user request:
{conditions}
Compare both images. For each statement answer whether it is TRUE in the candidate, using exactly "yes", "no", or "unknown". "unknown" means the visual evidence is insufficient. For forbidden statements, "yes" means the forbidden thing IS PRESENT (a violation). Do not infer correctness from file names or the order of images.
Return JSON only with lists in exactly the same order and lengths as the provided conditions:
{{"required":[...],"forbidden":[...],"preserve":[...]}}
No explanation."""
STRUCTURED_V2_PROMPT = """The first image is the REFERENCE. The second image is the CANDIDATE.
User modification: {instruction}
Check whether each numbered statement is TRUE in the CANDIDATE image. Answer "yes" if true, "no" if false, or "unknown" if the visual evidence is insufficient. Judge each statement exactly as written, including any negation.
STATEMENTS:
{statements}
Return JSON only, with a single key "answers" whose value is an array of exactly {count} strings, one per statement in numbered order. Every string must be "yes", "no", or "unknown".
Do not copy the statements. Do not output conditions, explanations, or any other keys."""


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def check_ac_power():
    if os.name != "nt":
        return
    class Status(ctypes.Structure):
        _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte),
                    ("percent", ctypes.c_ubyte), ("reserved", ctypes.c_ubyte),
                    ("seconds", ctypes.c_ulong), ("full_seconds", ctypes.c_ulong)]
    status = Status()
    if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) and status.ac == 0:
        raise RuntimeError("AC power disconnected; cached work is saved")


def select_rows(num_queries, top_k, out, development=False):
    rows = read(ROOT / "results/pilot/lincir_rankings.json")
    split = read(ROOT / "results/frozen_split.json")
    lookup = {r["query_id"]: r for r in rows}
    rng = random.Random(SEED)
    buckets = {}
    for kind in ("add", "remove", "replace"):
        ids = sorted(r["query_id"] for r in rows if r["condition_type"] == kind)
        rng.shuffle(ids)
        buckets[kind] = ids
    # 25 first entries have add=8, remove=9, replace=8; no rank/label sampling.
    ordered = []
    while any(buckets.values()):
        for kind in ("remove", "add", "replace"):
            if buckets[kind]:
                ordered.append(buckets[kind].pop(0))
    ids = ordered[:num_queries]
    if not development:
        assert 1 <= num_queries <= len(rows), "num-queries outside pilot"
    if development:
        pilot = lookup
        previous = read(ROOT / "results/方案试跑_20261118/vlm100/probe_manifest.json")
        assert len(previous["query_ids"]) == len(pilot) == 100 and set(previous["query_ids"]) == set(pilot), "Expected the completed 100-query pilot manifest"
        rows = read(ROOT / "results/development/lincir_rankings.json")
        lookup = {r["query_id"]: r for r in rows}
        assert len(lookup) == len(rows) == len(split["development_ids"]) == 292
        assert set(lookup) == set(split["development_ids"])
        for qid, old in pilot.items():
            current = lookup[qid]
            assert current["reference_image"] == old["reference_image"]
            assert current["relative_caption"] == old["relative_caption"]
            assert [p["image"] for p in current["top100"][:top_k]] == [p["image"] for p in old["top100"][:top_k]], "Pilot candidate order changed"
        # Reuse the exact old query/candidate order, then cover all remaining
        # development IDs. Labels and retrieval outcomes never choose queries.
        ids = previous["query_ids"] + [qid for qid in split["development_ids"] if qid not in pilot]
    assert set(ids) <= set(split["development_ids"])
    assert not set(ids) & set(split["heldout_ids"])
    selected = [lookup[i] for i in ids]
    manifest = {"seed": SEED, "selection": "fixed shuffled condition-stratified pilot subset; no outcome-based selection",
                "query_ids": ids, "top_k": top_k, "candidate_generator": "saved LinCIR full-gallery pilot",
                "condition_counts": dict(collections.Counter(r["condition_type"] for r in selected)),
                "query_count": len(ids), "split": "development only", "heldout_accessed": False,
                "candidates": {str(r["query_id"]): [x["image"] for x in r["top100"][:top_k]] for r in selected}}
    if development:
        manifest["selection"] = "all frozen development IDs; existing 100-query manifest order first, remaining IDs in frozen split order"
        manifest["candidate_generator"] = "saved LinCIR full-gallery development"
    target = out / "probe_manifest.json"
    if target.exists() and read(target) != manifest:
        raise RuntimeError("Existing probe manifest differs: use a different --output-dir")
    dump(target, manifest)
    return selected, manifest


def parse_object(raw):
    # Accept optional surrounding markdown but never evaluate Python code.
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", raw):
        try:
            obj, _ = decoder.raw_decode(raw[match.start():])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    raise ValueError("No JSON object in model output")


def validate(obj, mode, conditions=None):
    if mode in ("direct", "direct-edit"):
        score = obj.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 4:
            raise ValueError("score must be a number from 0 to 4")
        return {"score": float(score)}
    if mode == "structured-v2":
        values = obj.get("answers")
        count = sum(len(conditions[group]) for group in ("required", "forbidden", "preserve"))
        if not isinstance(values, list) or len(values) != count:
            raise ValueError(f"answers must contain exactly {count} items")
        values = ["yes" if v is True else "no" if v is False else
                  v.strip().lower() if isinstance(v, str) else v for v in values]
        obj, offset = {}, 0
        for group in ("required", "forbidden", "preserve"):
            size = len(conditions[group])
            obj[group] = values[offset:offset + size]
            offset += size
    answer = {}
    for group in ("required", "forbidden", "preserve"):
        value = obj.get(group)
        if not isinstance(value, list):
            raise ValueError(f"Missing list {group}")
        if mode == "constraints":
            if len(value) > 2 or any(not isinstance(v, str) or not v.strip() for v in value):
                raise ValueError(f"{group} must contain at most two nonempty strings")
            answer[group] = [v.strip() for v in value]
        else:
            if len(value) != len(conditions[group]):
                raise ValueError(f"Wrong number of {group} answers")
            if any(v not in ("yes", "no", "unknown") for v in value):
                raise ValueError(f"Invalid answer in {group}")
            answer[group] = value
    if mode == "constraints":
        description = obj.get("target_description")
        if not isinstance(description, str) or not description.strip():
            raise ValueError("Missing target_description")
        answer["target_description"] = description.strip()
    return answer


def semantic_score(answer, mode):
    if mode in ("direct", "direct-edit"):
        return answer["yes_probability"]
    values = []
    known = 0
    for group in ("required", "forbidden", "preserve"):
        for answer_value in answer[group]:
            if answer_value == "unknown":
                values.append(0.5)
            else:
                known += 1
                values.append(float(answer_value == ("no" if group == "forbidden" else "yes")))
    return sum(values) / len(values) if known and values else None


def model_signature(path):
    result = {"path": str(path.resolve())}
    for name in ("config.json", "download_manifest.json"):
        f = path / name
        if f.exists():
            result[name + "_sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
    result["weights"] = [{"name": f.name, "bytes": f.stat().st_size,
                           "mtime_ns": f.stat().st_mtime_ns} for f in sorted(path.glob("*.safetensors"))]
    return result


def make_prompt(mode, instruction, conditions):
    if mode == "constraints":
        return CONSTRAINT_PROMPT.format(instruction=instruction)
    if mode == "direct":
        return DIRECT_PROMPT.format(instruction=instruction)
    if mode == "direct-edit":
        return DIRECT_EDIT_PROMPT.format(instruction=instruction)
    if mode == "structured-v2":
        statements = [s for group in ("required", "forbidden", "preserve") for s in conditions[group]]
        return STRUCTURED_V2_PROMPT.format(instruction=instruction, count=len(statements),
                                           statements="\n".join(f"{i}. {s}" for i, s in enumerate(statements, 1)))
    return STRUCTURED_PROMPT.format(instruction=instruction, conditions=json.dumps(
        {k: conditions[k] for k in ("required", "forbidden", "preserve")}, ensure_ascii=False))


def evaluate(selected, outputs, mode, k):
    # This is the only stage in the inference pipeline consuming target labels.
    ranked_rows = []
    for q in selected:
        records = outputs.get(q["query_id"], [])
        if len(records) != k:
            continue
        semantic_scores = [semantic_score(rec["parsed"], mode) if rec["status"] == "ok" else None for rec in records]
        fallback = any(score is None for score in semantic_scores)
        pairs = []
        for rank, (candidate, rec) in enumerate(zip(q["top100"][:k], records), 1):
            prior = (k - rank) / max(k - 1, 1)
            semantic = semantic_scores[rank - 1]
            # Fixed pilot recipe, not selected on this probe's results.
            score = prior if fallback else 0.2 * prior + 0.8 * semantic
            pairs.append((score, rank, candidate["image"], semantic))
        order = sorted(pairs, key=lambda x: (-x[0], x[1]))
        names = [x[2] for x in order]
        new_rank = names.index(q["target_image"]) + 1 if q["target_image"] in names else q["target_rank"]
        ranked_rows.append({"query_id": q["query_id"], "reference_image": q["reference_image"],
                            "relative_caption": q["relative_caption"], "target_image": q["target_image"],
                            "condition_type": q["condition_type"], "composition_type": q["composition_type"],
                            "query_fallback": fallback,
                            "base_rank": q["target_rank"], "target_rank": new_rank,
                            "top_k": [{"image": x[2], "score": x[0], "original_rank": x[1],
                                       "semantic_score": x[3]} for x in order]})
    def stats(rows):
        n = len(rows)
        if not n:
            return {"n": 0}
        return {"n": n, "baseline": {f"R@{t}": 100 * sum(r["base_rank"] <= t for r in rows) / n for t in (1, 5, 10)},
                "reranked": {f"R@{t}": 100 * sum(r["target_rank"] <= t for r in rows) / n for t in (1, 5, 10)},
                "top1_improved": sum(r["base_rank"] > 1 and r["target_rank"] == 1 for r in rows),
                "top1_degraded": sum(r["base_rank"] == 1 and r["target_rank"] > 1 for r in rows),
                "query_fallbacks": sum(r["query_fallback"] for r in rows),
                "target_in_candidates": sum(r["base_rank"] <= k for r in rows)}
    return {"overall": stats(ranked_rows), "by_condition": {
        v: stats([r for r in ranked_rows if r["condition_type"] == v]) for v in ("add", "remove", "replace")},
        "scoring": "0.2 * linear original-rank prior + 0.8 * semantic score; any invalid/all-unknown candidate makes the whole query fall back to original order",
        "only_complete_queries": True, "rows": ranked_rows}


def main():
    invocation_started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--mode", choices=["constraints", "direct", "direct-edit", "structured", "structured-v2"], default="constraints")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--num-queries", type=int, default=25)
    parser.add_argument("--development", action="store_true", help="use all 292 frozen development queries; num-queries applies only to the pilot")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0, help="maximum NEW inference calls; zero means all")
    parser.add_argument("--max-pixels", type=int, default=200704)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.output_dir = args.output_dir or (DEVELOPMENT_OUT if args.development else DEFAULT_OUT)
    assert 1 <= args.top_k <= 100
    selected, manifest = select_rows(args.num_queries, args.top_k, args.output_dir, args.development)
    if args.prepare_only:
        print(json.dumps(manifest, ensure_ascii=True), flush=True)
        return
    if args.model_path is None or not args.model_path.is_dir():
        parser.error("--model-path must be an existing local model directory")
    check_ac_power()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    assert torch.cuda.is_available(), "CUDA required for VLM probe"
    dtype = torch.bfloat16
    token_limit = args.max_new_tokens or {"constraints": 260, "direct": 24, "direct-edit": 24, "structured": 96, "structured-v2": 96}[args.mode]
    sig = model_signature(args.model_path)
    config = {"model": sig, "max_pixels": args.max_pixels, "min_pixels": 4096,
              "dtype": "bfloat16", "attention": "sdpa", "generation": "greedy",
              "max_new_tokens": token_limit, "transformers": transformers.__version__,
              "prompt_sha256": digest({"constraints": CONSTRAINT_PROMPT, "direct": DIRECT_PROMPT,
                                       "direct-edit": DIRECT_EDIT_PROMPT,
                                       "structured": STRUCTURED_PROMPT,
                                       "structured-v2": STRUCTURED_V2_PROMPT}[args.mode]), "mode": args.mode}
    config_hash = digest(config)[:16]
    run_dir = args.output_dir / args.mode / config_hash
    dump(run_dir / "config.json", config)
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True,
                                             min_pixels=4096, max_pixels=args.max_pixels)
    # Qwen3 fast processor uses size's area limits; min/max_pixels kwargs alone
    # can leave the checkpoint's very large default size unchanged.
    processor.image_processor.size = {"longest_edge": args.max_pixels, "shortest_edge": 4096}
    print("IMAGE_PROCESSOR_SIZE", processor.image_processor.size, flush=True)
    direct_tokens = None
    if args.mode in ("direct", "direct-edit"):
        yes = processor.tokenizer.encode("Yes", add_special_tokens=False)
        no = processor.tokenizer.encode("No", add_special_tokens=False)
        if len(yes) != 1 or len(no) != 1 or yes == no:
            raise RuntimeError(f"Expected distinct single-token Yes/No, got {yes}/{no}")
        direct_tokens = [yes[0], no[0]]
        config["direct_choice_tokens"] = {"Yes": yes[0], "No": no[0]}
        config["direct_score"] = "softmax over next-token Yes/No logits; conditional preference, not calibrated confidence"
        dump(run_dir / "config.json", config)
    started = time.perf_counter()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=dtype, attn_implementation="sdpa", local_files_only=True).eval().to("cuda")
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    print("MODEL_LOADED", round(load_seconds, 2), "seconds", flush=True)
    processing_started = time.perf_counter()
    dataset_root = Path(read(ROOT / "results/data_audit.json")["dataset_root"]) / "images"
    condition_file = args.output_dir / "constraints_latest.json"
    stored_conditions = read(condition_file) if condition_file.exists() else {}
    outputs, new_calls, elapsed = {}, 0, []
    cache_hits, reused_inference_seconds = 0, 0.0
    summary = {}
    stop = False
    for q in selected:
        qid = q["query_id"]
        conditions = None
        missing_constraints = False
        if args.mode in ("structured", "structured-v2"):
            saved = stored_conditions.get(str(qid))
            if not saved or saved.get("status") != "ok":
                print("FALLBACK_MISSING_CONSTRAINTS", qid, flush=True)
                missing_constraints = True
            else:
                conditions = saved["parsed"]
        prompt = make_prompt(args.mode, q["relative_caption"], conditions) if not missing_constraints else ""
        candidates = [None] if args.mode == "constraints" else [x["image"] for x in q["top100"][:args.top_k]]
        query_records = []
        for index, candidate in enumerate(candidates):
            if missing_constraints:
                query_records.append({"query_id": qid, "candidate": candidate, "status": "missing_constraints",
                                      "parsed": None, "error": "Missing or invalid query constraints; whole-query original-rank fallback",
                                      "seconds": 0})
                continue
            image_names = [q["reference_image"]] + ([candidate] if candidate else [])
            key_data = {"config_hash": config_hash, "query_id": qid, "prompt": prompt,
                        "images": [{"name": n, "sha256": hashlib.sha256((dataset_root / n).read_bytes()).hexdigest()}
                                   for n in image_names]}
            key = digest(key_data)
            cache = run_dir / "records" / f"{qid}_{index:03d}_{key[:16]}.json"
            if cache.exists():
                record = read(cache)
                assert record["cache_key"] == key
                cache_hits += 1
                reused_inference_seconds += record.get("seconds", 0)
            else:
                if args.limit and new_calls >= args.limit:
                    stop = True
                    break
                check_ac_power()
                images = []
                for name in image_names:
                    with Image.open(dataset_root / name) as image:
                        images.append(image.convert("RGB"))
                content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
                messages = [{"role": "user", "content": content}]
                rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[rendered], images=images, padding=True, return_tensors="pt").to("cuda")
                input_token_count = int(inputs["input_ids"].shape[1])
                image_grid = inputs["image_grid_thw"].cpu().tolist() if "image_grid_thw" in inputs else None
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                tick = time.perf_counter()
                raw, parsed, error = "", None, None
                try:
                    with torch.inference_mode():
                        if args.mode in ("direct", "direct-edit"):
                            result = model(**inputs, logits_to_keep=1, use_cache=False)
                            logits = result.logits[0, -1, direct_tokens].float()
                            probs = torch.softmax(logits, dim=-1)
                            parsed = {"yes_probability": float(probs[0]), "no_probability": float(probs[1]),
                                      "yes_logit": float(logits[0]), "no_logit": float(logits[1])}
                            raw = json.dumps(parsed)
                            del result, logits, probs
                        else:
                            generated = model.generate(**inputs, max_new_tokens=token_limit, do_sample=False,
                                                       use_cache=True)
                            raw = processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:],
                                                         skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
                            parsed = validate(parse_object(raw), args.mode, conditions)
                except (ValueError, RuntimeError) as exc:
                    error = f"{type(exc).__name__}: {str(exc)[:1000]}"
                torch.cuda.synchronize()
                seconds = time.perf_counter() - tick
                record = {"query_id": qid, "candidate": candidate, "reference": q["reference_image"],
                          "cache_key": key, "prompt_sha256": digest(prompt), "config_hash": config_hash,
                          "status": "ok" if parsed is not None else "invalid", "raw": raw, "parsed": parsed,
                          "error": error, "seconds": seconds,
                          "input_tokens": input_token_count, "image_grid_thw": image_grid,
                          "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
                          "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20}
                dump(cache, record)
                elapsed.append(seconds)
                new_calls += 1
                del inputs
                if "generated" in locals():
                    del generated
                if error and "out of memory" in error.lower():
                    raise RuntimeError("CUDA OOM: record saved; reduce --max-pixels before continuing")
                print(args.mode, "query", qid, "candidate", index + 1, "/", len(candidates),
                      record["status"], round(seconds, 2), "s", flush=True)
            query_records.append(record)
            if args.mode == "constraints":
                stored_conditions[str(qid)] = record
                dump(condition_file, stored_conditions)
        outputs[qid] = query_records
        summary = {"mode": args.mode, "config_hash": config_hash, "probe": manifest,
                   "new_calls_this_invocation": new_calls, "load_seconds": load_seconds,
                   "cache_hits_this_invocation": cache_hits,
                   "processed_model_calls_this_invocation": new_calls + cache_hits,
                   "new_model_inference_seconds": sum(elapsed),
                   "cached_inference_seconds_reused": reused_inference_seconds,
                   "new_call_seconds": elapsed,
                   "cached_and_new_records": sum(len(x) for x in outputs.values()),
                   "invalid_records": sum(x["status"] != "ok" for r in outputs.values() for x in r)}
        if args.mode != "constraints":
            summary["evaluation"] = evaluate(selected, outputs, args.mode, args.top_k)
        summary["wall_seconds_this_invocation"] = time.perf_counter() - invocation_started
        summary["processing_wall_seconds_after_load"] = time.perf_counter() - processing_started
        summary["wall_time_scope"] = "This invocation including setup, model load, cache checks, preprocessing, inference, evaluation and earlier summary writes; excludes the final summary writes. Reused historical inference seconds are reported separately."
        dump(run_dir / "summary.json", summary)
        dump(args.output_dir / (args.mode + "_latest_summary.json"), summary)
        if stop:
            break
    print("SAVED", str(run_dir), flush=True)
    if args.mode != "constraints" and "evaluation" in summary:
        print(json.dumps(summary["evaluation"]["overall"], ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
