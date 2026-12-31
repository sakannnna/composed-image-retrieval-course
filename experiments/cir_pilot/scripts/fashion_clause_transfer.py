"""Frozen three-choice transfer check on locally archived FashionIQ dress queries."""
import argparse
from collections import Counter
import hashlib
import random
import re

from broad_edit_probe import ROOT, read, write

DATA = ROOT / "data/fashioniq_dress_val"
OUT = ROOT / "results/FashionIQ双条件复测_20261125"
PATTERNS = {
    "color": r"black|white|red|green|yellow|blue|pink|purple|teal|orange|navy|beige|grey|gray|brown|coral|magenta|turquoise|darker|lighter|brighter",
    "sleeve": r"sleeves?|sleeved|sleeveless|straps?|strapless|shoulders?|shouldered",
    "length": r"longer|shorter|knee|length|short|long",
    "pattern": r"floral|striped|stripes|polka|dots|plaid|lace|ruffles?|patterned|print",
    "neck": r"neck|neckline|necked|collar|collared",
    "fit": r"tighter|looser|fitted|flowy|flowing",
}


def tag(caption):
    text = caption.strip().lower()
    if re.search(r"\b(and|but|with|or|except|not)\b|[,;/]", text):
        return None
    hits = {name for name, pattern in PATTERNS.items() if re.search(r"\b(?:"+pattern+r")\b",text)}
    # Attribute "longer sleeves" to sleeves rather than garment length.
    if "sleeve" in hits:
        hits.discard("length")
    return next(iter(hits)) if len(hits)==1 else None

def prepare():
    import torch
    import torch.nn.functional as F
    from train_lincir_adapter import Retriever
    manifest = read(DATA / "manifest.json")
    cache = torch.load(ROOT / "cache/fashioniq_dress_val_vitl14.pt",map_location="cpu",weights_only=True)
    assert cache["ids"] == manifest["ids"] and cache["manifest"] == hashlib.sha256((DATA/"manifest.json").read_bytes()).hexdigest()
    names, raw = cache["ids"],cache["raw"]
    lookup = {n:i for i,n in enumerate(names)}
    original = read(DATA/"cap.dress.val.json")
    chosen = []
    for i in manifest["query_indices"]:
        item = original[i]
        kinds = [tag(c) for c in item["captions"]]
        if None in kinds or kinds[0] == kinds[1]:
            continue
        parts = [c.strip().rstrip(" .,;!?") for c in item["captions"]]
        text = " and ".join(parts)
        assert re.split(r"\s+and\s+",text,flags=re.I)==parts
        chosen.append(dict(qid=f"f{i:04}", reference=item["candidate"],target=item["target"],instruction=text,kinds=kinds))
    assert len(chosen)==30
    model = Retriever()
    x,e = model.prefix(raw[[lookup[q["reference"]] for q in chosen]],[q["instruction"] for q in chosen])
    scores=model.predict(x,e).cpu() @ F.normalize(raw.float(),dim=-1).T
    inputs=[]
    records=[]
    rng=random.Random(11917)
    for q,score in zip(chosen,scores,strict=True):
        ref,target=q["reference"],q["target"]
        ranked=[names[i] for i in score.argsort(descending=True,stable=True).tolist() if names[i]!=ref]
        actual=ranked[:3]
        digests={manifest["photos"][n]["sha256"] for n in (ref,target)}
        forced=[target]
        for n in ranked:
            h=manifest["photos"][n]["sha256"]
            if h not in digests:
                forced.append(n)
                digests.add(h)
            if len(forced)==3:
                break
        candidates=list(dict.fromkeys(actual+forced))
        rng.shuffle(candidates)
        records.append(dict(**q,top3=actual,forced=forced,target_rank=ranked.index(target)+1))
        parts=re.split(r"\s+and\s+",q["instruction"],flags=re.I)
        prompts=[q["instruction"]]+[part+". Judge only this requirement. Other changes are allowed." for part in parts]
        for idx,prompt in enumerate(prompts):
            inputs.append(dict(qid=q["qid"]+f"-{idx}",reference=ref,candidates=candidates,instruction=prompt))
    write(OUT/"fixed_pools.json",records)
    write(OUT/"inputs.json",inputs)


def run():
    from encode_external_change_pairs import score_direct_pairs
    path=OUT/"inputs.json"
    rows=[dict(r,paths=[DATA/"images"/(n+".jpg") for n in [r["reference"],*r["candidates"]]]) for r in read(path)]
    score_direct_pairs(rows,path,OUT/"records",OUT/"qwen.json")


def evaluate():
    from math import isfinite
    pools=read(OUT/"fixed_pools.json")
    path=OUT/"inputs.json"
    result=read(OUT/"qwen.json")
    assert result["manifest_sha256"]==hashlib.sha256(path.read_bytes()).hexdigest()
    pred={r["query_id"]:r for r in result["rows"]}
    counts={}; outcomes=[]
    for sample in pools:
        parts=[pred[sample["qid"]+f"-{i}"] for i in range(3)]
        names=parts[0]["candidates"]
        assert all(r["reference"]==sample["reference"] and r["candidates"]==names for r in parts)
        opts=list(zip(parts[1]["margins"],parts[2]["margins"],strict=True))
        full={"whole":parts[0]["margins"],"average":[sum(z)/2 for z in opts],"weakest":[min(z) for z in opts]}
        row={}
        for mode in ("top3","forced"):
            ids=sample[mode];assert len(ids)==len(set(ids))==3
            for method,sc in full.items():
                scores=[sc[names.index(n)] for n in ids]
                assert all(isfinite(s) for s in scores)
                top=[n for n,s in zip(ids,scores) if s==max(scores)]
                hit=top==[sample["target"]]
                row[mode+"_"+method]=hit
                counts.setdefault(mode,Counter())[method]+=hit
        outcomes.append(dict(**sample,hit=row,candidate_order=names,scores=full))
    write(OUT/"outcomes.json",outcomes)
    coverage=sum(r["target_rank"]<=3 for r in pools)
    cutoff10=sum(r["target_rank"]<=10 for r in pools)
    changes={m:{w:sum((r["hit"][m+"_weakest"],r["hit"][m+"_whole"])==v for r in outcomes)
                for w,v in (("gained",(True,False)),("lost",(False,True)))} for m in counts}
    write(OUT/"summary.json",dict(n=len(pools),coverage=coverage,coverage10=cutoff10,counts=counts,paired=changes))
    lines=["# 在 FashionIQ 真实连衣裙图库复测双条件", "",
           "使用本地 3,817 个真实商品编号和 2,017 条验证查询。筛选只读原始文字：两条描述各命中不同属性词组，排除内部另含 and、but、with 等词的复杂短语。共 30 条，全部计入。将两条原文以 and 连成一句，通过唯一连接词自动拆分。这个小样覆盖容易划分的服装描述。",
           "", "冻结原版 LinCIR 从完整图库初检，排除参考商品。正式候选是初检前三。为单独测排序，另设放入指定目标加两个排名最高的不同图片干扰项的三选一；后者按文件摘要排除与原图、目标和彼此相同的图像。同一套候选用同一冻结 Qwen 评分，官方目标独占第一计对。商品外观可能相似，计分单位是指定商品编号。", "",
           f"30 题中初检前三已有指定目标的有 {coverage} 题，前十有 {cutoff10} 题。", "",
           "|设置|题数|整句|逐项平均|逐项取低分|相对整句纠正 / 失去|","|---|---:|---:|---:|---:|---:|"]
    for m,label in (("top3","实际初检前三"),("forced","目标保证在场")):
        c=counts[m];p=changes[m]
        lines.append(f'|{label}|30|{c["whole"]}|{c["average"]}|{c["weakest"]}|{p["gained"]} / {p["lost"]}|')
    example=next(r for r in pools if r["qid"]=="f1509")
    image_folder="../../data/fashioniq_dress_val/images"
    lines+=["","第 1509 号原始查询的两条描述是“黑色”和“袖子更长”。这两项要相对于参考款式核对。",
            "",f'[参考商品照片]({image_folder}/{example["reference"]}.jpg) · [标注目标照片]({image_folder}/{example["target"]}.jpg)',
            "","[原始查询](../../data/fashioniq_dress_val/cap.dress.val.json) · [固定候选和名次](fixed_pools.json) · [逐题分数](outcomes.json)"]
    (OUT/"实验结果.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("prepare","run","evaluate"))
    {"prepare":prepare,"run":run,"evaluate":evaluate}[p.parse_args().stage]()

