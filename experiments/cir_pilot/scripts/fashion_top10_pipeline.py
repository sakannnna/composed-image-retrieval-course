"""Audit official top-one accuracy on fresh queries, including candidate misses."""
import argparse
import hashlib
import random

import numpy as np

from broad_edit_probe import ROOT, read, write
from encode_external_change_pairs import score_direct_pairs
from fashion_clause_transfer import DATA, OUT as PREVIOUS
from summarize_validation_statistics import components, paired_interval

OUT = ROOT / "results/FashionIQ自然候选端到端_20261125"


def prepare():
    import torch
    import torch.nn.functional as F
    from train_lincir_adapter import Retriever
    from train_synthetic_transfer import sha
    manifest = read(DATA/"manifest.json")
    old = {int(r["qid"][1:]) for r in read(PREVIOUS/"fixed_pools.json")}
    selected = sorted(random.Random(2026112503).sample(sorted(set(manifest["query_indices"]) - old),200))
    dataset = read(DATA/"cap.dress.val.json")
    ranks = read(ROOT/"results/FashionIQ候选覆盖_20261125/target_ranks.json")
    expected = dict(zip(ranks["query_indices"],ranks["ranks"]["whole"],strict=True))
    cache = torch.load(ROOT/"cache/fashioniq_dress_val_vitl14.pt",weights_only=True,map_location="cpu")
    assert cache["manifest"]==sha(DATA/"manifest.json") and cache["ids"]==manifest["ids"]
    ids=cache["ids"]
    idx={n:i for i,n in enumerate(ids)}
    raw=cache["raw"]
    all_ids=manifest["query_indices"]
    clauses=[[c.strip().rstrip(" .,!?:;").strip() for c in dataset[i]["captions"]] for i in all_ids]
    refs=np.array([idx[dataset[i]["candidate"]] for i in all_ids])
    model=Retriever()
    bank=F.normalize(raw.cuda().float(),dim=-1)
    # Reproduce the original 48-query matrix batches to keep near-ties identical.
    selected_set=set(selected)
    rankings={}
    for start in range(0,len(all_ids),48):
        block=all_ids[start:start+48]
        if selected_set.isdisjoint(block):
            continue
        texts=[" and ".join(c) for c in clauses[start:start+48]]
        x,e=model.prefix(raw[refs[start:start+48]],texts)
        scores=(model.predict(x,e) @ bank.T).cpu().numpy()
        scores[np.arange(len(block)),refs[start:start+48]]=-np.inf
        for j,i in enumerate(block):
            if i in selected_set:
                rankings[i]=np.argsort(-scores[j],kind="stable")
    rows,inputs=[],[]
    lookup_parts=dict(zip(all_ids,clauses,strict=True))
    for i in selected:
        parts,indices=lookup_parts[i],rankings[i]
        item=dataset[i]
        target=item["target"]
        rank=int(np.flatnonzero(indices==idx[target])[0])+1
        assert rank==expected[i]
        names=[ids[j] for j in indices[:10]]
        row=dict(qid=f"f{i:04}",reference=item["candidate"],target=target,candidates=names,clauses=parts,initial_rank=rank)
        rows.append(row)
        # If an official target is absent, any permutation has exactly zero top-one credit.
        if rank<=10:
            texts=[" and ".join(parts)]+[p+". Judge only this requirement. Other changes are allowed." for p in parts]
            for j,instruction in enumerate(texts):
                inputs.append(dict(qid=f"{row['qid']}-{j}",reference=row["reference"],candidates=names,instruction=instruction))
    write(OUT/"sample.json",rows)
    write(OUT/"inputs.json",inputs)


def run():
    path=OUT/"inputs.json"
    rows=[dict(r,paths=[DATA/"images"/(n+".jpg") for n in [r["reference"],*r["candidates"]]]) for r in read(path)]
    score_direct_pairs(rows,path,OUT/"records",OUT/"qwen.json")


def evaluate():
    rows=read(OUT/"sample.json")
    data=read(OUT/"qwen.json")
    assert data["manifest_sha256"]==hashlib.sha256((OUT/"inputs.json").read_bytes()).hexdigest()
    pred={p["query_id"]:p for p in data["rows"]}
    assert len(rows)==len({r["qid"] for r in rows})==200
    assert len(pred)==3*sum(r["initial_rank"]<=10 for r in rows)
    assert data["new_or_reused_scores"]==10*len(pred)
    groups=components([dict(reference_img_id=r["reference"],gt_img_ids=[r["target"]]) for r in rows],"fashion")
    result={}
    for k in (3,10):
        hits={m:[] for m in ("initial","whole","average","weakest")}
        strict={m:0 for m in ("whole","average","weakest")}
        for r in rows:
            correct=dict.fromkeys(hits,False)
            correct["initial"]=r["initial_rank"]==1
            if r["initial_rank"]<=k:
                parts=[pred[f"{r['qid']}-{j}"] for j in range(3)]
                assert all(p["candidates"]==r["candidates"] and p["reference"]==r["reference"] for p in parts)
                whole,a,b=np.array([p["margins"][:k] for p in parts])
                pos=r["candidates"].index(r["target"])
                for m,s in (("whole",whole),("average",(a+b)/2),("weakest",np.minimum(a,b))):
                    assert np.isfinite(s).all()
                    # A deployable tie rule: retain the original retrieval order.
                    correct[m]=int(np.argmax(s))==pos
                    strict[m]+=int(correct[m] and np.count_nonzero(s==s.max())==1)
            r.setdefault("top1_correct",{})[str(k)]=correct
            for m in hits:
                hits[m].append(correct[m])
        delta=np.asarray(hits["weakest"],int)-np.asarray(hits["whole"],int)
        result[str(k)]=dict(n=len(rows),covered=sum(r["initial_rank"]<=k for r in rows),
                            top1={m:sum(v) for m,v in hits.items()},
                            strict_top1=strict,gained=int((delta>0).sum()),lost=int((delta<0).sum()),
                            interval=paired_interval(delta,groups),
                            whole_vs_initial=paired_interval(np.asarray(hits["whole"],int)-np.asarray(hits["initial"],int),groups),
                            weakest_vs_initial=paired_interval(np.asarray(hits["weakest"],int)-np.asarray(hits["initial"],int),groups))
    write(OUT/"summary.json",result)
    write(OUT/"outcomes.json",rows)
    lines=["# 真实商品前十候选的端到端抽查", "",
           "在 FashionIQ 连衣裙公开验证集去掉上轮 30 题后，按固定种子 2026112503 不放回抽取 200 题。抽样时不看目标名次或描述内容。使用全部 3,817 个商品，整句 LinCIR 排名，按编号排除参考商品。每一题的初检名次均与全量实验核对。",
           "", "同一份自然候选按四种方法选出第一张。两项要求直接取自数据集提供的两条原始描述，包括可能重叠或含糊的描述。最高分并列时沿用初检顺序。前三和前十分别统计。所有漏召回题保留在 200 题分母内，其首选必错，因此省略这些题的模型推理；这种省算方式不能用于估算部署耗时。",
           "", "|候选池|包含目标|原始首选|整句核对首选|逐项平均首选|逐项取低首选|取低相对整句纠正 / 失去|",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for k,r in result.items():
        lines.append("|"+"|".join(map(str,["前"+k,r["covered"],*r["top1"].values(),f'{r["gained"]} / {r["lost"]}']))+"|")
    p=result["10"]["interval"]
    lo,hi=p["paired_cluster_bootstrap_95_percentile_interval"]
    lines+=["",f'前十候选内逐项取低相对整句的端到端首选正确率变化为 {p["difference_percentage_points"]:+.2f} 个百分点。按关联商品抽样的描述性 95% 区间为 [{lo:+.2f}, {hi:+.2f}] 个百分点。',
            "", "如沿用早先三选一受控实验的严格口径，仅将目标独占第一计入命中，前十候选内的整句、逐项平均、逐项取低分别选对 "+
            "、".join(str(result["10"]["strict_top1"][m]) for m in ("whole","average","weakest"))+" 题。",
            "", "[固定样本与候选](sample.json) · [逐题首选对错](outcomes.json) · [全量初检覆盖实验](../FashionIQ候选覆盖_20261125/实验结果.md)"]
    previous_train = ROOT / "results/合成训练对照_20261125"
    query_order = read(previous_train / "query_order.json")["fashion"]
    original = dict(zip(query_order, read(previous_train / "fashion_original.json")["ranks"], strict=True))
    sample_ids = [int(row["qid"][1:]) for row in rows]
    assert [original[i] for i in sample_ids] == [row["initial_rank"] for row in rows]
    lines += ["", "## 换用已有的初检模型", "",
              "对照此前已训练的 A 版（用旧题微调）的三份权重。读取它们在同一图库上的已有商品名次，只统计本次抽中的 200 题。原版前十命中 45 题。", "",
              "|训练种子|微调版前十命中|找回原版漏掉的目标|原本在前十但跌出|",
              "|---|---:|---:|---:|"]
    for seed in (20261124, 20261125, 20261126):
        adapted = dict(zip(query_order, read(previous_train / str(seed) / "fashion_A.json")["ranks"], strict=True))
        covered = sum(adapted[i] <= 10 for i in sample_ids)
        gained = sum(original[i] > 10 and adapted[i] <= 10 for i in sample_ids)
        lost = sum(original[i] <= 10 and adapted[i] > 10 for i in sample_ids)
        lines.append(f"|{seed}|{covered}|{gained}|{lost}|")
    lines += ["", "这里衡量的是前十能否找到指定商品。表中三套新候选的最终首选命中需要单独实测。"]
    (OUT/"实验结果.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","run","evaluate"))
    {"prepare":prepare,"run":run,"evaluate":evaluate}[parser.parse_args().stage]()
