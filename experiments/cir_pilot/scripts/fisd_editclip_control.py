"""Evaluate the authors' frozen six-channel EditCLIP on the blinded FISD change candidate pairs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from PIL import Image


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/语义变化_20261123"
WEIGHTS=ROOT/"weights/EditCLIP"
PROCESSOR=ROOT/"weights/clip-vit-large-patch14"
REV="a3122661219f34b5427daea824a95b51b2e993c3"
WEIGHT_SHA="fcc8e3edb412a7f07a5e09c27532c3724c9f0bd7be167001eac22423a593a42e"
CODE_REV="e956ec6d3b08d8c13e85624994c7a6c5b268505a"
BLIND=OUT/"editclip_blind_scores.json"
BATCH=4


def read(path):
    return json.loads(path.read_bytes())


def save(path,obj):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    temp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def prepare():
    checks=read(OUT/"editclip_preprocessing_check.json")
    assert checks["author_implementation_rev"]==CODE_REV
    manifest=OUT/"fisd_blind_manifest.json"
    assert checks["manifest_sha256"]==sha(manifest) and checks["all_original_instructions_identical_token_ids"]==200
    plan={"weights_revision":REV,"weight_lfs_sha256":WEIGHT_SHA,"authors_code_revision":CODE_REV,
          "manifest_sha256":sha(manifest),"preprocessing_check_sha256":sha(OUT/"editclip_preprocessing_check.json"),
          "protocol":"Comparison adapted to all 200 FISD change positive/hard-negative pairs. Blind fixed slots. Original instruction in full. Preprocess each image with author-equivalent CLIP-L/14 processor. Concatenate original RGB first and candidate RGB second. L2-normalize projected text and six-channel vision embeddings; score with their dot product, matching EC2T in paper Eq.(8). No threshold, tuning, test-time augmentation or retraining. Save 400 raw scores before opening answer key; equal scores do not count as strict successes.",
          "precision":"float32 CPU", "threads":4, "queries_per_batch":BATCH,"implementation_sha256":sha(Path(__file__))}
    existing=OUT/"editclip_plan.json"
    if existing.exists():
        assert plan==read(existing)
    else:
        save(existing,plan)


def infer():
    import torch
    from torch.nn.functional import normalize
    from transformers import CLIPImageProcessor,CLIPModel,CLIPTokenizerFast
    prepare()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assert sha(WEIGHTS/"model.safetensors")==WEIGHT_SHA
    repo_manifest=read(WEIGHTS/"download_manifest.json")
    assert repo_manifest["revision"]==REV and repo_manifest["files"]["model.safetensors"]["sha256"]==WEIGHT_SHA
    model,info=CLIPModel.from_pretrained(WEIGHTS,local_files_only=True,output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"],info
    model=model.cpu().eval()
    assert model.vision_model.embeddings.patch_embedding.weight.shape[1]==6
    assert model.dtype==torch.float32 and next(model.parameters()).device.type=="cpu"
    tok=CLIPTokenizerFast.from_pretrained(PROCESSOR,local_files_only=True)
    processor=CLIPImageProcessor.from_pretrained(PROCESSOR,local_files_only=True)
    rows=read(OUT/"fisd_blind_manifest.json")["rows"]
    assert len(rows)==len({r["query_id"] for r in rows})==200
    key=sha(OUT/"editclip_plan.json")
    checkpoint=OUT/"editclip_blind_progress.json"
    previous=read(checkpoint) if checkpoint.exists() else {"plan_sha256":key,"scores":[],"inference_seconds":0}
    assert previous["plan_sha256"]==key
    scores=previous["scores"]
    assert [s["query_id"] for s in scores]==[s["query_id"] for s in rows[:len(scores)]]
    prior_seconds=previous["inference_seconds"]
    start=time.perf_counter()
    with torch.inference_mode():
        for offset in range(len(scores),len(rows),BATCH):
            block=rows[offset:offset+BATCH]
            all_images=[]
            for q in block:
                for filename in (q["reference_path"],*q["candidate_paths"]):
                    with Image.open(filename) as image:
                        all_images.append(image.convert("RGB"))
            encoded=processor(images=all_images,return_tensors="pt")["pixel_values"]
            h=len(block)
            assert encoded.shape==(h*3,3,224,224)
            rgb=encoded.reshape(h,3,3,224,224)
            reference=rgb[:,0:1].expand(-1,2,-1,-1,-1)
            pairs=torch.cat((reference,rgb[:,1:]),dim=2).reshape(2*h,6,224,224)
            captions=tok([r["relative_caption"] for r in block],padding=True,truncation=False,return_tensors="pt")
            assert captions.input_ids.shape[1]<=77
            v=normalize(model.get_image_features(pixel_values=pairs),dim=-1).reshape(h,2,-1)
            t=normalize(model.get_text_features(**captions),dim=-1)
            cosine=(v*t[:,None,:]).sum(-1)
            assert torch.isfinite(cosine).all()
            for r,values in zip(block,cosine.tolist()):
                scores.append({"query_id":r["query_id"],"candidate_paths":r["candidate_paths"],"cosine":values})
            if len(scores)%20==0:
                result={"plan_sha256":key,"weight_sha256":WEIGHT_SHA,"scores":scores,
                        "inference_seconds":prior_seconds+time.perf_counter()-start}
                save(checkpoint,result)
                print(f"{len(scores)}/200 pairs, {result['inference_seconds']:.1f}s",flush=True)
    assert len(scores)==200
    save(BLIND,read(checkpoint))


def evaluate():
    from summarize_validation_statistics import paired_interval
    cached=read(BLIND)
    assert cached["plan_sha256"]==sha(OUT/"editclip_plan.json") and cached["weight_sha256"]==WEIGHT_SHA
    inputs=read(OUT/"fisd_blind_manifest.json")["rows"]
    rows=cached["scores"]
    assert len(rows)==200
    assert [(r["query_id"],r["candidate_paths"]) for r in inputs]==[(r["query_id"],r["candidate_paths"]) for r in rows]
    answers=read(OUT/"fisd_answers.json")
    assert [r["query_id"] for r in answers]==[r["query_id"] for r in rows]
    diffs=[r["cosine"][a["positive_index"]]-r["cosine"][1-a["positive_index"]] for r,a in zip(rows,answers)]
    result={"blind_scores_sha256":sha(BLIND),"answer_sha256":sha(OUT/"fisd_answers.json"),
            "strict":sum(d>0 for d in diffs),"tie":diffs.count(0.),"wrong":sum(d<0 for d in diffs),
            "inference_seconds":cached["inference_seconds"],"target_minus_hard_negative":diffs,"comparisons":{}}
    methods={"qwen":"原双图核验","base":"原双图＋方位与轮廓","local":"局部语义变化","trained":"开发集校准的全图＋局部语义变化"}
    if (OUT/"score_fisd.json").exists():
        other=read(OUT/"score_fisd.json")
        assert other["query_ids"]==[r["query_id"] for r in rows]
        for m in methods:
            prior=other["margins_target_minus_distractor"][m]
            changes=[int(a>0)-int(b>0) for a,b in zip(diffs,prior)]
            result["comparisons"][m]={"other_hits":sum(d>0 for d in prior),"other_ties":sum(d==0 for d in prior),
                "both_hit":sum(a>0 and b>0 for a,b in zip(diffs,prior)),"only_editclip":changes.count(1),
                "only_other":changes.count(-1),"both_miss_or_tie":sum(a<=0 and b<=0 for a,b in zip(diffs,prior)),
                "editclip_minus_other":paired_interval(changes,[a["source_reference"] for a in answers])}
    save(OUT/"EditCLIP对照.json",result)
    lines=["# FISD 的困难二选一：正式权重 EditCLIP 对照","",
        f"同一参考图与同一句完整编辑指令，分别给指定目标和官方困难负例打分。在 FISD change 的 200 对上，EditCLIP 严格选对 **{result['strict']}/200（{result['strict']/2:.1f}%）**，平局 {result['tie']} 对，选错 {result['wrong']} 对。该指标衡量两个给定候选的相对排序。","",
        "本组将作者 ICCV 2025 论文式（8）的 EditCLIP-to-Text 分数适配到 FISD。每张 RGB 图片按作者提供的 CLIP 预处理配置缩放、中心裁剪到 224、归一化，沿通道拼接参考图和候选图，计算编辑对视觉嵌入与原始完整指令嵌入的余弦相似度。用了作者正式 ViT-L/14 六通道权重；作者论文主要评价 Top-Bench-X，本表使用 FISD 指定候选，评价任务与官方论文表格不同。",
        "", f"先保存匿名候选 A/B 的 400 个原始分数，再读答案。CPU 四线程、float32 实际推理和图片读取耗时 {cached['inference_seconds']/60:.1f} 分钟。固定权重版本为 {REV}，1,712,946,164 字节，模型 SHA-256 已与 Hugging Face 官方 LFS 清单核对。本地复用的 CLIP 词表 49,408 项与 BPE 合并规则 48,894 条均与作者文件匹配，200 句输入的实际 token ID 逐条相同。"]
    if result["comparisons"]:
        lines+=["","| 本组方法 | 本组严格选对 | 两者皆选对 | 仅 EditCLIP 选对 | 仅本组方法选对 | 两者皆错或平 |","|---|---:|---:|---:|---:|---:|"]
        for m,d in result["comparisons"].items():
            lines.append(f"| {methods[m]} | {d['other_hits']}/200 | {d['both_hit']} | {d['only_editclip']} | {d['only_other']} | {d['both_miss_or_tie']} |")
    lines+=["",f"[作者论文式（8）](https://openaccess.thecvf.com/content/ICCV2025/papers/Wang_EditCLIP_Representation_Learning_for_Image_Editing_ICCV_2025_paper.pdf) · [作者拼接与验证代码](https://github.com/QianWangX/EditCLIP/blob/{CODE_REV}/src/open_clip_train/train.py#L330-L361) · [图像预处理配置](https://github.com/QianWangX/EditCLIP/blob/{CODE_REV}/clip_ckpt/editclip_vit_l_14/preprocessor_config.json) · [固定模型权重](https://huggingface.co/QWW/EditCLIP/tree/{REV})","",
            "[匿名候选分数](editclip_blind_scores.json) · [逐题差值与配对统计](EditCLIP对照.json) · [预处理核对](editclip_preprocessing_check.json) · [冻结协议](editclip_plan.json)"]
    (OUT/"EditCLIP对照.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(result["strict"],result["tie"],result["wrong"],list(result["comparisons"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["prepare","infer","evaluate"])
    {"prepare":prepare,"infer":infer,"evaluate":evaluate}[parser.parse_args().stage]()
