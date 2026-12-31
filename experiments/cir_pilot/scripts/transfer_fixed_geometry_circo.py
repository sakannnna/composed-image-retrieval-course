"""Apply the frozen MA-CIR geometry cues to the CIRCO public validation shortlist."""
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from change_overlay import prepare_overlay
from run_frozen_validation import ap_at, prepare
from score_directional_change import COEFFICIENT, KEY, OLD, OUT, direction
from score_change_operation import operation


def read(path):
    return json.loads(path.read_bytes())


def image(archive, name):
    with Image.open(io.BytesIO(archive.read("unlabeled2017/"+name))) as im:
        return im.convert("RGB")


def centroid_signal(reference, candidate, word):
    mask,_=prepare_overlay(reference,candidate)
    values=np.asarray(mask,dtype=np.float64)
    mass=values.sum()
    if not mass:
        return 0.
    axis=0 if word in ("left","right") else 1
    line=values.sum(axis=axis)
    centre=np.dot(line,(np.arange(len(line))+.5)*2/len(line)-1)/mass
    return float(centre if word in ("right","bottom") else -centre)


def main():
    tasks, base, manifest, zip_path = prepare("circo-val")
    frozen=OLD/"circo-val"
    existing_manifest=read(frozen/"probe_manifest.json")
    for field in ("baseline_sha256","reference_filtering","annotations_sha256","metadata_sha256","queries"):
        assert manifest[field] == existing_manifest[field]
    prior=read(frozen/"direct_latest_summary.json")
    assert prior["all_queries_complete"] and prior["config_hash"]==KEY
    original_path=frozen/"direct"/KEY/"direct_pure_rankings.json"
    old={r["id"]: r for r in read(original_path)}
    assert len(old)==len(tasks)==220
    records_dir=original_path.parent/"records"
    record_files={p.name.rsplit("_",1)[0]:p for p in records_dir.glob("*.json")}
    assert len(record_files)==2200
    triggered=[t["query_id"] for t in tasks if direction(t["instruction"])]
    assert set(triggered)=={9,48,159,163} and not any(operation(t["instruction"]) for t in tasks)
    assert read(OUT/"directional_plan.json")["coefficient"]==COEFFICIENT
    results=[]
    active=[]
    with ZipFile(zip_path) as archive:
        for task in tasks:
            q=task["query_id"]
            row=old[q]
            head=row["top100"][:10]
            new=head.copy()
            assert set(head)==set(task["candidate_ids"])
            word=direction(task["instruction"])
            signals=[]
            if word:
                reference=image(archive,task["reference_image"])
                for idx,(cid,name) in enumerate(zip(task["candidate_ids"],task["candidate_images"])):
                    record=read(record_files[f"{q}_{idx:03d}"])
                    assert (record["query_id"],record["candidate"],record["reference"],record["candidate_image"],record["config_hash"],record["status"])==(q,cid,task["reference_image"],name,KEY,"ok")
                    parsed=record["parsed"]
                    margin=parsed["yes_logit"]-parsed["no_logit"]
                    location=centroid_signal(reference,image(archive,name),word)
                    signals.append({"image_id":cid, "margin":margin,"signed_centroid":location,
                                    "adjusted":margin+COEFFICIENT*location})
                assert [s["image_id"] for s in sorted(signals,key=lambda s:s["margin"],reverse=True)]==head
                new=[s["image_id"] for s in sorted(signals,key=lambda s:s["adjusted"],reverse=True)]
            positives=row["gt_img_ids"]
            assert positives==base[q]["gt_img_ids"] and set(new)==set(head)
            oldap=ap_at(row["top100"],positives,10)
            assert abs(oldap-row["ap"]["10"]) < 1e-12
            newap=ap_at(new+row["top100"][10:],positives,10)
            r={"qid":q,"original_AP10":oldap,"combined_AP10":newap,"head_changed":head!=new,"first_changed":head[0]!=new[0]}
            if word:
                r.update({"instruction":task["instruction"],"positives_in_head":sorted(set(head)&set(positives)),
                          "old_positive_ranks_within_ten":[i for i,v in enumerate(head,1) if v in positives],
                          "new_positive_ranks_within_ten":[i for i,v in enumerate(new,1) if v in positives],
                          "original_top10":head,"combined_top10":new,"scores":signals})
                active.append(r)
            results.append(r)
    oldmean=100*sum(r["original_AP10"] for r in results)/len(results)
    newmean=100*sum(r["combined_AP10"] for r in results)/len(results)
    assert abs(oldmean-prior["metrics"]["direct_pure"]["overall"]["mAP@10"])<1e-12
    nchanged=sum(r["head_changed"] for r in results)
    first=sum(r["first_changed"] for r in results)
    apchanges=sum(r["original_AP10"]!=r["combined_AP10"] for r in results)
    output={"scope":"CIRCO public validation, fixed LinCIR head of ten, reference filtering unchanged (none). Frozen VLM and MA-CIR geometry coefficients/lexical triggers. No model inference; recompute AP@10 on all 220 official positive lists.",
            "queries":220,"direction_triggers":len(active),"operation_triggers":0,"total_head_changed":nchanged,
            "winner_changed":first,"AP10_changed":apchanges,"original_mAP10_pct":oldmean,
            "combined_mAP10_pct":newmean,"difference_pp":newmean-oldmean,"queries_details":results,
            "sources_sha256":{"direct_pure_ranking":sha256(original_path.read_bytes()).hexdigest(),
                              **{k:manifest[k] for k in ("baseline_sha256","annotations_sha256","metadata_sha256")},
                              **{name:sha256((OUT/name).read_bytes()).hexdigest() for name in ("directional_plan.json","edge_plan.json")}}}
    (OUT/"CIRCO覆盖实测.json").write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    lines=["# 两项规则移到 CIRCO 自然图库后会怎样？","",
           f"对公开验证集 220 条查询全部复算。原始双图核验 mAP@10 为 {oldmean:.4f}%，叠加冻结的方位和操作规则后为 {newmean:.4f}%，变化 {newmean-oldmean:+.4f} 个百分点。冻结的方位词触发 4 条（1.82%），增删操作触发 0 条。最终 {nchanged} 条查询前十名内部顺序发生变化，{first} 条首位换图，{apchanges} 条的 AP@10 发生变化。其余 216 条沿用原始排序。","",
           "| 查询 | 英文指令 | 原前十内正例名次 | 新前十内正例名次 | 前十名顺序 | 首位 | AP@10（原 → 新） |",
           "|---|---|---|---|---|---|---:|"]
    for x in active:
        def ranks(key):
            return "、".join(map(str,x[key])) or "无"
        lines.append(f'| {x["qid"]} | {x["instruction"]} | {ranks("old_positive_ranks_within_ten")} | {ranks("new_positive_ranks_within_ten")} | {"变" if x["head_changed"] else "保持"} | {"变" if x["first_changed"] else "保持"} | {x["original_AP10"]:.4f} → {x["combined_AP10"]:.4f} |')
    lines+=["","四条指令都在描述从上方拍摄的视角。原规则在受控编辑图上把 top 当作应有物体变化的空间位置，此处出现了词义错配。这四条指令的原始前十均缺少官方标注的正例，无论怎样重排前十，AP@10 都固定为零。这次迁移直接揭示了词表覆盖和候选召回两项限制。","",
            "图片直接从本地官方图库压缩包读取，保留冻结检索的前十及尾部排序、原参考图处理（保留参考图）。参与推理的 40 个候选使用原模型 Yes 减 No 分差叠加固定方位项，逐条核对移除方位项可还原原前十。AP@10 按所有官方相关图计算，在各命中名次累加 precision，除以 min(相关图数, 10)，再对 220 个查询取平均。",""]
    report="\n".join(lines)
    (OUT/"CIRCO覆盖实测.md").write_text(report,encoding="utf8")
    print(report)


if __name__=="__main__":
    main()
