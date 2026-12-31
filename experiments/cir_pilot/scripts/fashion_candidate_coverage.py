"""Compare fixed-budget first-stage retrieval over the complete dress validation set."""
import numpy as np
import torch
import torch.nn.functional as F

from broad_edit_probe import ROOT, read, write
from summarize_validation_statistics import components, paired_interval
from train_lincir_adapter import Retriever, check_ac_power
from train_synthetic_transfer import FASHION, sha

OUT = ROOT / "results/FashionIQ候选覆盖_20261125"
OLD = ROOT / "results/合成训练对照_20261125"
METHODS = {"whole":"两句合搜","parts":"两句分别搜，分数平均","blend":"合搜和分搜各占一半"}
LIMITS = (3, 10, 20, 50)


def target_ranks(scores, references, targets):
    assert torch.isfinite(scores).all()
    values = scores.cpu().numpy()
    values[np.arange(len(targets)), references] = -np.inf
    ranked = np.argsort(-values,axis=1,kind="stable")
    return (np.argmax(ranked == targets[:,None],axis=1)+1).tolist()


@torch.inference_mode()
def main():
    check_ac_power()
    manifest=read(FASHION/"manifest.json")
    cache=torch.load(ROOT/"cache/fashioniq_dress_val_vitl14.pt",map_location="cpu",weights_only=True)
    assert cache["manifest"]==sha(FASHION/"manifest.json") and cache["ids"]==manifest["ids"]
    ids=manifest["query_indices"]
    assert ids==read(OLD/"query_order.json")["fashion"]
    source=read(FASHION/"cap.dress.val.json")
    rows=[source[i] for i in ids]
    photos={n:i for i,n in enumerate(cache["ids"])}
    assert len(rows)==2017 and len(photos)==3817
    ref=np.array([photos[r["candidate"]] for r in rows])
    target=np.array([photos[r["target"]] for r in rows])
    assert (ref!=target).all()
    raw=cache["raw"]
    gallery=F.normalize(raw.cuda().float(),dim=-1)
    model=Retriever()
    ranks={m:[] for m in METHODS}
    for start in range(0,len(rows),48):
        stop=min(start+48,len(rows))
        parts=[[c.strip().rstrip(" .,!?:;").strip() for c in r["captions"]] for r in rows[start:stop]]
        assert all(len(p)==2 for p in parts)
        reference=raw[ref[start:stop]]
        def search(text):
            x,eos=model.prefix(reference,text)
            return model.predict(x,eos) @ gallery.T
        whole=search([" and ".join(p) for p in parts])
        separate=(search([p[0] for p in parts])+search([p[1] for p in parts]))/2
        blend=(whole+separate)/2
        for m,s in (("whole",whole),("parts",separate),("blend",blend)):
            ranks[m].extend(target_ranks(s,ref[start:stop],target[start:stop]))
    original=read(OLD/"fashion_original.json")["ranks"]
    # The archive used a different matrix batch size. Check all reported cutoffs.
    for k in (*LIMITS,1):
        assert np.array_equal(np.array(original)<=k,np.array(ranks["whole"])<=k)
    groups=components([dict(reference_img_id=r["candidate"],gt_img_ids=[r["target"]]) for r in rows],"fashion")
    old30={int(r["qid"][1:]) for r in read(ROOT/"results/FashionIQ双条件复测_20261125/fixed_pools.json")}
    cohorts={"all":np.ones(len(ids),dtype=bool),"other":~np.isin(ids,list(old30)),"previous30":np.isin(ids,list(old30))}
    summary={}
    for name,mask in cohorts.items():
        base=np.array(ranks["whole"])[mask]
        result={}
        for m in METHODS:
            observed=np.array(ranks[m])[mask]
            delta=(observed<=10).astype(int)-(base<=10).astype(int)
            result[m]={"n":len(base),"hits":{str(k):int((observed<=k).sum()) for k in LIMITS},
                       "gained10":int((delta>0).sum()),"lost10":int((delta<0).sum()),
                       "paired10":paired_interval(delta,np.array(groups)[mask])}
        summary[name]=result
    write(OUT/"summary.json",summary)
    write(OUT/"target_ranks.json",{"query_indices":ids,"ranks":ranks})
    lines=["# 两条原始描述怎样影响全库初检", "",
           "在 FashionIQ 连衣裙公开验证集的 3,817 个商品中检索全部 2,017 条查询。每题排除参考商品，按指定商品编号计分。固定原版 LinCIR，比较整句一次、两条原描述分别各搜一次并平均相似度、两路结果等权融合。主指标是前十包含正确商品的题数，同时列出其他候选预算。分句直接取自数据集提供的两条描述，未按答案挑选或调权。", "",
           "|查询范围|方法|题数|前三|前十|前二十|前五十|前十新增 / 跌出|", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for key,label in (("all","全部"),("other","去掉上轮 30 题"),("previous30","上轮 30 题")):
        for m,description in METHODS.items():
            r=summary[key][m]
            cells=[label,description,r["n"],*[r["hits"][str(k)] for k in LIMITS],f'{r["gained10"]} / {r["lost10"]}']
            lines.append("|"+"|".join(map(str,cells))+"|")
    lines+=["","同一预算下，相对两句合搜，以下是全部查询的前十覆盖率差值。以共享参考或目标商品的连通组作配对抽样。"]
    for m in ("parts","blend"):
        p=summary["all"][m]["paired10"]
        lo,hi=p["paired_cluster_bootstrap_95_percentile_interval"]
        lines.append(f'- {METHODS[m]}：{p["difference_percentage_points"]:+.2f} 个百分点，描述性 95% 区间 [{lo:+.2f}, {hi:+.2f}]。')
    lines+=["","覆盖衡量正确图能否进入后续复核的候选池。前十、前二十、前五十均未运行 Qwen 重排。此公开验证集以前已用于评估，这次新增的比较覆盖全部查询，包括两条描述部分重复或难拆的题。","",
            "[逐题目标名次](target_ranks.json) · [分组结果](summary.json) · [上轮真实商品复核](../FashionIQ双条件复测_20261125/实验结果.md)"]
    (OUT/"实验结果.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
