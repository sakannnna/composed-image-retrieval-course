"""End-to-end development check of a fixed RRF ten-candidate pool. Original reranker only."""
import argparse
import hashlib
import os
from pathlib import Path
import time

import numpy as np

from score_change_operation import WEIGHT, edge_change, operation
from score_directional_change import COEFFICIENT, DATA, DEV, KEY, OUT as OLD_RESULTS, RESULTS, centroid, direction
from summarize_validation_statistics import paired_interval
from try_vlm_dev import DIRECT_PROMPT, check_ac_power, digest, dump, make_prompt, model_signature, read


DEST = RESULTS/"答辩补充_20261123"
WORK = DEST/"补位新候选打分"
MANIFEST = WORK/"candidate_scores_before_inference.json"
BASE = RESULTS/"development/lincir_rankings.json"
CACHE = DEV/"vlm292/direct"/KEY
REFERENCE = OLD_RESULTS/"edge_dev.json"


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepare():
    ranks={r["qid"]:r for r in read(DEST/"前十补位核验.json")["dev"]["queries"]}
    previous={r["qid"]:r for r in read(REFERENCE)["rows"]}
    frozen=np.load(DEST/"原前十各方法分数_dev.npz", allow_pickle=False)
    assert frozen["methods"].tolist()==["original","position","operation","combined"]
    qindex={int(q):i for i,q in enumerate(frozen["query_ids"])}
    old_names, old_scores = frozen["candidates"], frozen["scores"]
    queries=read(BASE)
    rows=[]
    n_new=0
    for q in queries:
        qid=q["query_id"]; ref=q["reference_image"]; text=q["relative_caption"]
        i=qindex[qid]
        assert [c["image"] for c in q["top100"][:10]]==old_names[i].tolist()
        full=old_scores[i,:,3]
        order=np.argsort(-full,kind="stable")
        old_target=next((j for j,name in enumerate(old_names[i][order],1) if name==q["target_image"]),q["target_rank"])
        assert old_target==previous[qid]["ranks"]["edge"]
        chosen=ranks[qid]["selected_original_ranks_for_tail"]["reciprocal"]
        original_ranks=sorted([1,2,3,4,5,6,*chosen])
        assert len(set(original_ranks))==10 and max(original_ranks)<=30
        word=direction(text); action=operation(text); candidates=[]
        for rank in original_ranks:
            image=q["top100"][rank-1]["image"]
            item={"image":image,"original_lincir_rank":rank}
            if rank<=10:
                item.update(existing_margin=float(old_scores[i,rank-1,0]), fixed_score=float(full[rank-1]))
            else:
                signed=0.0
                if word:
                    x,y=centroid(ref,image)
                    signed=COEFFICIENT*{"left":-x,"right":x,"top":-y,"bottom":y}[word]
                edge=0.0
                if action:
                    edge=WEIGHT*float(edge_change(ref,image))*(1 if action=="add" else -1)
                item.update(position_adjustment=signed,operation_adjustment=edge,sha256=sha(DATA/image))
                n_new+=1
            candidates.append(item)
        rows.append({"qid":qid,"reference":ref,"reference_sha256":sha(DATA/ref),"instruction":text,"candidates":candidates})
    n_old=10*len(rows)-n_new
    assert n_new==427 and n_old==2493 and len(rows)==len(qindex)==len(previous)==len(ranks)==292
    plan={"scope":"Only the predeclared equal reciprocal-rank refill on all original 292 development queries. Leave heldout and image-only alternative unevaluated at the second stage.",
          "cap":"Original first six plus four among original 7-30. Retain original LinCIR order to break reranker score ties throughout, isolating membership.",
          "reranker":"Unaltered two-image Qwen next-token Yes-No score + fixed signed centroid + fixed signed change in edge energy. Reuse identical frozen four-way final scores for overlapping query-candidates. No new text/crop features.",
          "original_config":KEY,"original_config_sha256":sha(CACHE/"config.json"),"source_sha256":sha(BASE),
          "old_score_sha256":sha(DEST/"原前十各方法分数_dev.npz"),"refill_sha256":sha(DEST/"前十补位核验.json"),
          "new_candidate_count":n_new,"reused_candidate_count":n_old,"rows":rows}
    if MANIFEST.exists() and read(MANIFEST)!=plan:
        raise RuntimeError("Existing candidate manifest differs")
    dump(MANIFEST,plan)
    print("ready",len(rows),"new",n_new,"reused",n_old,flush=True)


def infer():
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    plan=read(MANIFEST)
    check_ac_power()
    torch.set_num_threads(4)
    torch.manual_seed(20261118)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model_path=DATA.parents[2]/"weights/Qwen3-VL-2B-Instruct"
    config=read(CACHE/"config.json")
    assert sha(CACHE/"config.json")==plan["original_config_sha256"]
    assert model_signature(model_path)==config["model"] and transformers.__version__==config["transformers"]
    assert config["prompt_sha256"]==digest(DIRECT_PROMPT) and (config["attention"],config["dtype"])==("sdpa","bfloat16")
    processor=AutoProcessor.from_pretrained(model_path,local_files_only=True,min_pixels=config["min_pixels"],max_pixels=config["max_pixels"])
    processor.image_processor.size={"shortest_edge":config["min_pixels"],"longest_edge":config["max_pixels"]}
    ids=[config["direct_choice_tokens"][s] for s in ("Yes","No")]
    assert [processor.tokenizer.encode(s,add_special_tokens=False) for s in ("Yes","No")]==[[v] for v in ids]
    model=Qwen3VLForConditionalGeneration.from_pretrained(model_path,torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",local_files_only=True).eval().to("cuda")
    started=time.perf_counter()
    new=0
    for q in plan["rows"]:
        qid=q["qid"]; ref=q["reference"]
        prompt=make_prompt("direct",q["instruction"],None)
        rendered=processor.apply_chat_template([{"role":"user","content":[{"type":"image"},{"type":"image"},{"type":"text","text":prompt}]}],tokenize=False,add_generation_prompt=True)
        reference=None
        for item in q["candidates"]:
            if "fixed_score" in item:
                continue
            image=item["image"]; rank=item["original_lincir_rank"]
            key=digest({"config_hash":KEY,"query_id":qid,"prompt":prompt,"images":[{"name":ref,"sha256":q["reference_sha256"]},{"name":image,"sha256":item["sha256"]}]})
            dest=WORK/"records"/f"{qid}_{rank:03d}.json"
            if dest.exists():
                rec=read(dest)
                assert rec["cache_key"]==key and rec["status"]=="ok" and rec["candidate"]==image
                continue
            check_ac_power()
            if reference is None:
                assert sha(DATA/ref)==q["reference_sha256"]
                with Image.open(DATA/ref) as im:
                    reference=im.convert("RGB")
            assert sha(DATA/image)==item["sha256"]
            with Image.open(DATA/image) as im:
                candidate=im.convert("RGB")
            inputs=processor(text=[rendered],images=[reference,candidate],padding=True,return_tensors="pt").to("cuda")
            torch.cuda.reset_peak_memory_stats()
            t=time.perf_counter()
            with torch.inference_mode():
                values=model(**inputs,logits_to_keep=1,use_cache=False).logits[0,-1,ids].float()
                assert bool(torch.isfinite(values).all())
                yes,no=values.tolist()
            rec={"query_id":qid,"reference":ref,"candidate":image,"cache_key":key,"config_hash":KEY,"status":"ok",
                 "yes_logit":yes,"no_logit":no,"original_rank":rank,"prompt_sha256":digest(prompt),
                 "input_tokens":int(inputs["input_ids"].shape[1]),"image_grid_thw":inputs["image_grid_thw"].tolist(),
                 "seconds":time.perf_counter()-t,"peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20}
            dump(dest,rec)
            del inputs,values
            new+=1
            if new%50==0:
                print("new model scores",new,"of",plan["new_candidate_count"],flush=True)
    assert len(list((WORK/"records").glob("*.json")))==plan["new_candidate_count"]
    print("finished",new,"new, wall",time.perf_counter()-started,flush=True)


def evaluate():
    plan=read(MANIFEST)
    baseline={q["query_id"]:q for q in read(BASE)}
    old={r["qid"]:r for r in read(REFERENCE)["rows"]}
    output=[]
    count=0
    for q in plan["rows"]:
        qid=q["qid"]; target=baseline[qid]["target_image"]; scores=[]
        for c in q["candidates"]:
            rank=c["original_lincir_rank"]
            if "fixed_score" in c:
                value=c["fixed_score"]
            else:
                rec=read(WORK/"records"/f"{qid}_{rank:03d}.json")
                assert (rec["query_id"],rec["reference"],rec["candidate"],rec["config_hash"],rec["status"])==(qid,q["reference"],c["image"],KEY,"ok")
                value=rec["yes_logit"]-rec["no_logit"]+c["position_adjustment"]+c["operation_adjustment"]
                count+=1
            scores.append((c["image"],value))
        final=sorted(scores,key=lambda x:-x[1])
        r=next((j for j,(name,_) in enumerate(final,1) if name==target),None)
        old_rank=old[qid]["ranks"]["edge"]
        output.append({"qid":qid,"family":old[qid]["family"],"target":target,"old_pool_rank":old_rank if old_rank<=10 else None,
                       "new_pool_rank":r,"new_first":final[0][0],"scored_new_pool":scores})
    summary={}
    for k in (1,5,10):
        old_hits=[r["old_pool_rank"] is not None and r["old_pool_rank"]<=k for r in output]
        new_hits=[r["new_pool_rank"] is not None and r["new_pool_rank"]<=k for r in output]
        delta=[int(b)-int(a) for a,b in zip(old_hits,new_hits)]
        summary[f"R@{k}"]={"old":sum(old_hits),"new":sum(new_hits),"gains":delta.count(1),"losses":delta.count(-1),"delta":paired_interval(delta,[r["family"] for r in output])}
    assert len(output)==292 and count==427 and len(list((WORK/"records").glob("*.json")))==count
    assert [summary[f"R@{k}"]["old"] for k in (1,5,10)]==[145,259,265]
    assert (summary["R@10"]["new"],summary["R@10"]["gains"],summary["R@10"]["losses"])==(274,14,5)
    entrants=[r for r in output if r["old_pool_rank"] is None and r["new_pool_rank"] is not None]
    dropouts=[r for r in output if r["old_pool_rank"] is not None and r["new_pool_rank"] is None]
    conversions={"newly_recalled_to_top1":sum(r["new_pool_rank"]==1 for r in entrants),
                 "newly_recalled_to_top5":sum(r["new_pool_rank"]<=5 for r in entrants),
                 "dropped_targets_previously_top1":sum(r["old_pool_rank"]==1 for r in dropouts),
                 "dropped_targets_previously_top5":sum(r["old_pool_rank"]<=5 for r in dropouts)}
    dump(DEST/"补位后实际检索.json",{"summary":summary,"conversion":conversions,"queries":output,
                                   "new_scores":count,"reused_scores":plan["reused_candidate_count"],"candidate_manifest_sha256":sha(MANIFEST)})
    lines=["# 在 292 条开发查询中，更换前十候选后实际能排到第几？","",
           "原先保留 LinCIR 前十。现在固定保留前六，末四席在原第 7–30 名中按 LinCIR 和图像余弦的等权倒数秩和选择。两组随后都用同一套双图核验、变化方位与轮廓增减规则排序。分数相同的候选均按原 LinCIR 名次分先后。","",
           "| 指标 | 原候选池 | 补位后 | 改对 | 改错 | 配对差（百分点）与 95% 描述区间 |","|---|---:|---:|---:|---:|---:|"]
    for k,v in summary.items():
        diff=v["delta"];lo,hi=diff["paired_cluster_bootstrap_95_percentile_interval"]
        lines.append(f"| {k} | {v['old']}/292（{100*v['old']/292:.2f}%） | {v['new']}/292（{100*v['new']/292:.2f}%） | {v['gains']} | {v['losses']} | {diff['difference_percentage_points']:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    lines+=["",f"新增召回的 14 条中，{conversions['newly_recalled_to_top1']} 条排到首位，{conversions['newly_recalled_to_top5']} 条进入前五。被挤出前十的 5 条里，原先有 {conversions['dropped_targets_previously_top1']} 条在首位、{conversions['dropped_targets_previously_top5']} 条在前五。即使目标留在两个候选池，换入的其他候选也可能改变它的名次。","",
            "这次复用了 2,493 个查询—候选分数，只给新增的 427 个组合补跑 Qwen。上表是开发集端到端评价。1,621 条留出查询只做了候选覆盖检验，尚未运行补位后的重排。","",
            "[开发集逐条排序](补位后实际检索.json) · [开发与留出的候选召回](前十补位核验.md)"]
    (DEST/"补位后实际检索.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print({k:(v["old"],v["new"],v["gains"],v["losses"]) for k,v in summary.items()},conversions,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("prepare","infer","evaluate"))
    stage=ap.parse_args().stage
    if stage=="prepare":
        prepare()
    elif stage=="infer":
        infer()
    else:
        evaluate()
