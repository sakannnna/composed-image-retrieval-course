"""Replicate the preservation and conjunction comparisons on new ImageGen scenes."""
import argparse
from collections import Counter, defaultdict
import hashlib
import math
import random

from broad_edit_probe import ROOT, DATA as FIRST, gallery, prepare, read, retrieve, write

DATA = ROOT / "data/broad_edits_replication_20261125"
OUT = ROOT / "results/多题型独立复测_20261125"
MANIFEST = DATA / "model_inputs.json"
METHODS = {"qwen":"整句复核","keep":"点名保留属性","average":"逐项取平均","weakest":"逐项取较低分"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files_to_lock():
    return [DATA / n for n in ("protocol.md","design.json","visual_review.json","queries.json",
                               "answers.json","provenance.json","model_inputs.json")] + sorted((DATA / "images").glob("*.png"))


def prepare_inputs():
    specs = read(DATA / "design.json")
    qc = read(DATA / "visual_review.json")
    assert set(qc) == {s["id"] for s in specs}
    for scene, accepted in qc.items():
        assert accepted == digest(DATA / "boards" / (scene+".png"))
    if (DATA/"lock.json").is_file():
        verify_lock()
        return
    prepare(DATA, seed=2026112502)
    old_images = {p.name for p in (FIRST / "images").glob("*.png")}
    new_images = {p.name for p in (DATA / "images").glob("*.png")}
    assert len(new_images)==48 and not (new_images & old_images)
    # The lookup uses the edit phrase alone, never reference or target state values.
    preserve = {clause:s["preserve"][1-axis] for s in specs for axis, pair in enumerate(s["instructions"]) for clause in pair}
    assert len(preserve)==48
    model_inputs = []
    for row in read(DATA / "queries.json"):
        model_inputs.append(row)
        clauses = row["instruction"].removesuffix(". Keep everything else the same.").split(". ")
        if len(clauses)==1:
            prompt = row["instruction"]+" In particular, check that "+preserve[clauses[0]]+" matches the reference photo."
            model_inputs.append(dict(row,qid=row["qid"]+"-keep",instruction=prompt))
        else:
            for index, clause in enumerate(clauses):
                model_inputs.append(dict(row,qid=f"{row['qid']}-{index}",
                                         instruction=clause+". Judge only this requirement. Other changes are allowed."))
    assert len(model_inputs)==len({r["qid"] for r in model_inputs})==336
    write(MANIFEST,model_inputs)
    lock = {p.relative_to(DATA).as_posix():digest(p) for p in files_to_lock()}
    write(DATA/"lock.json",lock)


def verify_lock():
    assert read(DATA/"lock.json")=={p.relative_to(DATA).as_posix():digest(p) for p in files_to_lock()}


def run():
    from encode_external_change_pairs import score_direct_pairs
    verify_lock()
    rows = [dict(r, paths=[DATA/"images"/name for name in [r["reference"],*r["candidates"]]])
            for r in read(MANIFEST)]
    score_direct_pairs(rows,MANIFEST,OUT/"records",OUT/"qwen.json")


def baselines():
    verify_lock()
    retrieve(read(DATA/"queries.json"),DATA,OUT)


def paired(rows, method, event="选对"):
    by_scene = defaultdict(list)
    gains = losses = 0
    for r in rows:
        delta = int(r["status"][method]==event)-int(r["status"]["qwen"]==event)
        gains += delta==1
        losses += delta==-1
        by_scene[r["scene"]].append(delta)
    scene_values = [sum(v)/len(v) for v in by_scene.values()]
    rng = random.Random(20261125)
    sims = sorted(100*sum(rng.choices(scene_values,k=len(scene_values)))/len(scene_values) for _ in range(10000))
    return dict(gains=gains,losses=losses,pp=100*(gains-losses)/len(rows),interval=[sims[249],sims[9749]],
                scenes={s:sum(v) for s,v in by_scene.items()})


def evaluate():
    verify_lock()
    predictions = read(OUT/"qwen.json")
    assert predictions["manifest_sha256"]==digest(MANIFEST)
    pred = {p["query_id"]:p for p in predictions["rows"]}
    assert set(pred)=={r["qid"] for r in read(MANIFEST)} and predictions["new_or_reused_scores"]==1008
    answers = read(DATA/"answers.json")
    scenes = read(DATA/"provenance.json")
    retrieval = read(OUT/"retrieval.json")
    assert set(retrieval)==set(answers)
    outcomes = []
    for row in read(DATA/"queries.json"):
        qid = row["qid"]
        def margins(suffix=""):
            p = pred[qid+suffix]
            assert row["candidates"]==p["candidates"] and row["reference"]==p["reference"]
            assert len(p["margins"])==3 and all(math.isfinite(v) for v in p["margins"])
            return p["margins"]
        a = answers[qid]
        values = dict(**retrieval[qid],qwen=margins())
        if len(a["types"])==1:
            values["keep"]=margins("-keep")
        else:
            parts=list(zip(margins("-0"),margins("-1"),strict=True))
            values.update(average=[(x+y)/2 for x,y in parts],weakest=[min(x,y) for x,y in parts])
        status = {}
        names = scenes[a["scene"]]["images"]
        for method, scores in values.items():
            best = [i for i,v in enumerate(scores) if v==max(scores)]
            if len(best)>1:
                status[method]="并列"
            else:
                pick=row["candidates"][best[0]]
                if pick==a["target"]:
                    status[method]="选对"
                elif len(a["types"])==2:
                    status[method]="漏一项"
                elif names.index(pick)^names.index(row["reference"])==3:
                    status[method]="多改"
                else:
                    status[method]="只改了别处"
        outcomes.append(dict(**row,**a,scores=values,status=status,correct={m:v=="选对" for m,v in status.items()}))
    singles = [r for r in outcomes if len(r["types"])==1]
    doubles = [r for r in outcomes if len(r["types"])==2]
    assert (len(singles),len(doubles))==(96,48)
    groups = {"全部单条件":singles,"全部双条件":doubles}
    for r in outcomes:
        groups.setdefault(" + ".join(r["types"]),[]).append(r)
    summary = {k:{m:dict(Counter(r["status"][m] for r in group)) for m in group[0]["status"]} for k,group in groups.items()}
    comparisons = {"keep":paired(singles,"keep"),"weakest":paired(doubles,"weakest"),"average":paired(doubles,"average")}
    extra_change = paired(singles,"keep","多改")
    write(OUT/"summary.json",dict(counts=summary,paired=comparisons,overedit_change=extra_change))
    write(OUT/"outcomes.json",outcomes)
    gallery(outcomes,dict(image="只看原图",lincir="原版 LinCIR",adapted="MA-CIR 微调",**METHODS),DATA,OUT)
    lines=["# 新场景复测：该保留什么，双条件怎样核对", "",
           "12 个全新生成场景，48 张候选和参考共用图片，每题三选一。单条件 96 题，双条件 48 题。所有图片和题目经目视核对后锁定，沿用第一批冻结的 Qwen 和评分方法。并列第一算未通过。",
           "", "[看图逐题核对](逐题看图.html) · [运行前方案](../../data/broad_edits_replication_20261125/protocol.md) · [模型实际收到的所有指令](../../data/broad_edits_replication_20261125/model_inputs.json) · [逐题分数](outcomes.json)",
           "", "## 原有方法在新题上答对多少", "",
           "|题型|题数|只看原图|原版 LinCIR|MA-CIR 微调|Qwen 整句|","|---|---:|---:|---:|---:|---:|"]
    for group in ("全部单条件","全部双条件"):
        stats=summary[group]
        lines.append("|"+"|".join(map(str,[group,sum(stats["qwen"].values()),*[stats[m].get("选对",0) for m in ("image","lincir","adapted","qwen")]]))+"|")
    lines += ["", "## 单条件：点名提醒要保留的属性", "",
           "额外指出应保留的属性名称，例如要求给工具箱换颜色时，再提醒核对箱盖开合是否与原图相同。提示不透露原图里箱盖是开还是关，但属性名称由题目设计提供。两种方法的核验次数相同。", "",
           "|题型|题数|整句答对|提醒后答对|整句多改|提醒后多改|整句并列|提醒后并列|","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group,stats in summary.items():
        if "keep" in stats:
            cells=[stats[m].get(key,0) for key in ("选对","多改","并列") for m in ("qwen","keep")]
            lines.append("|"+"|".join(map(str,[group,sum(stats["qwen"].values()),*cells]))+"|")
    lines += ["","## 双条件：整句与逐项复核", "",
              "|题型|题数|整句答对|取平均答对|取较低分答对|","|---|---:|---:|---:|---:|"]
    for group,stats in summary.items():
        if "weakest" in stats:
            lines.append("|"+"|".join(map(str,[group,sum(stats["qwen"].values()),*[stats[m].get("选对",0) for m in ("qwen","average","weakest")]]))+"|")
    lines += ["","## 配对结果", ""]
    for m,stat in comparisons.items():
        lo,hi=stat["interval"]
        vals=stat["scenes"].values()
        lines.append(f'- {METHODS[m]}相对整句，纠正 {stat["gains"]} 题、误伤 {stat["losses"]} 题，净变化 {stat["pp"]:+.1f} 个百分点。12 个场景中 {sum(v>0 for v in vals)} 个改善、{sum(v<0 for v in vals)} 个退步。按场景重复抽样的描述性 95% 区间为 [{lo:+.1f}, {hi:+.1f}] 个百分点。')
    lines += [f'- 点名保留后，多改率的变化为 {extra_change["pp"]:+.1f} 个百分点，同口径区间为 [{extra_change["interval"][0]:+.1f}, {extra_change["interval"][1]:+.1f}]。',
              "", "## 同一种策略在两批题上的结果", "",
              "|双条件题|整句复核|逐项取平均|逐项取较低分|", "|---|---:|---:|---:|"]
    old = read(ROOT/"results/多题型横评_20261125/clause_summary.json")["全部双条件"]
    lines.append("|第一批|"+"|".join(f'{old[k]}/{old["n"]}' for k in ("whole","average","weakest"))+"|")
    lines.append("|本次新场景|"+"|".join(f'{summary["全部双条件"][k].get("选对",0)}/{len(doubles)}' for k in ("qwen","average","weakest"))+"|")
    lines += ["", "## 改法在哪些题上改变了对错", "",
              "每种主策略按锁定的题号，各取第一道纠正和第一道误伤；某一方向没有变化时留空。", "",
              "|策略|变化|原题|修改要求|","|---|---|---|---|"]
    for method, group in (("keep",singles),("weakest",doubles)):
        for label,correct in (("纠正",True),("误伤",False)):
            first = next((r for r in group if r["correct"][method]==correct and r["correct"]["qwen"]!=correct),None)
            if first:
                qid=first["qid"]
                lines.append(f'|{METHODS[method]}|{label}|[{qid}](逐题看图.html#{qid})|{first["instruction"]}|')
    lines += ["","这批题测试候选排序。每组题型搭配仅有两个独立新场景，抽样区间反映这些场景间的波动。自然图库上的召回和泛化需要另测。逐项方法每张候选要核验两次。","",
              "[第一批结果](../多题型横评_20261125/实验结果.md) · [逐场景净得失](summary.json)"]
    (OUT/"实验结果.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","baselines","run","evaluate"))
    stage=parser.parse_args().stage
    {"prepare":prepare_inputs,"baselines":baselines,"run":run,"evaluate":evaluate}[stage]()
