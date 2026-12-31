"""Run the frozen multi-type three-choice pilot on ImageGen scene boards."""
import argparse
from collections import defaultdict
import hashlib
from html import escape
import json
from pathlib import Path
import random

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/broad_edits_20261125"
OUT = ROOT / "results/多题型横评_20261125"
METHODS = ["image", "lincir", "adapted", "qwen"]


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def prepare(data=DATA, seed=20261125):
    rng = random.Random(seed)
    queries, answers, provenance = [], {}, {}
    folder = data / "images"
    folder.mkdir(exist_ok=True)
    for spec in read(data / "design.json"):
        scene = spec["id"]
        board = data / "boards" / (scene + ".png")
        names = []
        with Image.open(board) as im:
            w, h = im.size
            for i in range(4):
                x, y = i % 2, i // 2
                tile = im.crop((w*x//2+2, h*y//2+2, w*(x+1)//2-2, h*(y+1)//2-2)).convert("RGB")
                name = hashlib.sha256(tile.tobytes()).hexdigest()[:20] + ".png"
                tile.save(folder / name)
                names.append(name)
        assert len(set(names)) == 4
        provenance[scene] = dict(board_sha256=hashlib.sha256(board.read_bytes()).hexdigest(), images=names)
        for ref in range(4):
            for mask in (1, 2, 3):
                target = ref ^ mask
                axes = [axis for axis in range(2) if mask & (1 << axis)]
                clauses = [spec["instructions"][axis][(target >> axis) & 1] for axis in axes]
                if len(clauses) == 2 and ref % 2:
                    clauses.reverse()
                instruction = ". ".join(clauses) + ". Keep everything else the same."
                choices = [n for n in names if n != names[ref]]
                rng.shuffle(choices)
                qid = f"q{len(queries)+1:03}"
                queries.append(dict(qid=qid,reference=names[ref],instruction=instruction,candidates=choices))
                answers[qid] = dict(scene=scene,types=[spec["types"][i] for i in axes], target=names[target])
    assert len(queries) == len(answers) == 144
    write(data / "queries.json",queries)
    write(data / "answers.json",answers)
    write(data / "provenance.json",provenance)


def retrieve(rows, data=DATA, out=OUT):
    import torch
    from train_lincir_adapter import Retriever, OUT as WEIGHTS
    from train_synthetic_transfer import encode_photos
    names = sorted({r["reference"] for r in rows})
    raw = encode_photos([data / "images" / n for n in names])
    indices = {n:i for i,n in enumerate(names)}
    refs = [indices[r["reference"]] for r in rows]
    gallery = torch.nn.functional.normalize(raw,dim=-1)
    model = Retriever()
    x, eos = model.prefix(raw[refs], [r["instruction"] for r in rows])
    vectors = {"image":gallery[refs], "lincir":model.predict(x,eos).cpu()}
    checkpoint = torch.load(WEIGHTS / "lincir_ordinary.pt", map_location="cpu", weights_only=True)
    model.restore(checkpoint["weights"])
    vectors["adapted"] = model.predict(x,eos).cpu()
    result = {}
    for i,r in enumerate(rows):
        candidates = gallery[[indices[n] for n in r["candidates"]]]
        result[r["qid"]] = {method:(candidates @ features[i]).tolist() for method,features in vectors.items()}
    write(out / "retrieval.json",result)


def review(rows):
    from encode_external_change_pairs import score_direct_pairs
    rows = [dict(r,paths=[DATA / "images" / n for n in [r["reference"],*r["candidates"]]]) for r in rows]
    score_direct_pairs(rows, DATA / "queries.json", OUT / "qwen_records", OUT / "qwen.json")


def review_clauses(rows):
    from encode_external_change_pairs import score_direct_pairs
    parts = []
    for row in rows:
        clauses = row["instruction"].removesuffix(". Keep everything else the same.").split(". ")
        if len(clauses) != 2:
            continue
        for index, clause in enumerate(clauses):
            parts.append(dict(row, qid=f"{row['qid']}-{index}",
                              instruction=clause+". Judge only this requirement. Other changes are allowed."))
    manifest = OUT / "clause_queries.json"
    assert len(parts)==96
    write(manifest,parts)
    inputs = [dict(r,paths=[DATA / "images" / n for n in [r["reference"],*r["candidates"]]]) for r in parts]
    score_direct_pairs(inputs,manifest,OUT / "clause_records",OUT / "clauses.json")


def clause_report(rows):
    import math
    records = read(OUT / "clauses.json")
    assert records["manifest_sha256"] == hashlib.sha256((OUT / "clause_queries.json").read_bytes()).hexdigest()
    scores = {r["query_id"]:r for r in records["rows"]}
    totals = defaultdict(lambda:dict(n=0,whole=0,average=0,weakest=0))
    per_query = []
    for r in rows:
        if len(r["types"]) != 2:
            continue
        qid = r["qid"]
        pair = [scores[f"{qid}-{i}"] for i in range(2)]
        assert all(s["candidates"]==r["candidates"] and s["reference"]==r["reference"] for s in pair)
        aligned = list(zip(pair[0]["margins"],pair[1]["margins"],strict=True))
        values = dict(whole=r["scores"]["qwen"],average=[(a+b)/2 for a,b in aligned],
                      weakest=[min(a,b) for a,b in aligned])
        j = r["candidates"].index(r["target"])
        assert all(math.isfinite(v) for vs in values.values() for v in vs)
        hit = {m:all(v[j]>s for i,s in enumerate(v) if i!=j) for m,v in values.items()}
        for g in ("全部双条件"," + ".join(r["types"])):
            totals[g]["n"] += 1
            for m in hit:
                totals[g][m] += int(hit[m])
        per_query.append(dict(qid=qid,correct=hit,scores=values))
    assert len(per_query)==48 and len(scores)==96
    write(OUT / "clause_summary.json",totals)
    write(OUT / "clause_outcomes.json",per_query)
    lines = ["## 同时改两项时，逐项核对有帮助吗？", "",
             "只用原句中的两项要求拆题，对每张候选分别问两次。每次明确允许其他变化，分别取两项是非得分差的平均值、较低值来排序。对照为同一个冻结模型一次核对整条指令。前两种方式会增加一倍核验次数。", "",
             "|双条件题|题数|整句复核|逐项取平均|逐项取较低分|","|---|---:|---:|---:|---:|"]
    for group,stats in totals.items():
        lines.append("|"+"|".join(map(str,[group,*[stats[k] for k in ("n","whole","average","weakest")]]))+"|")
    lines += ["", "[逐项打分明细](clause_outcomes.json)"]
    return lines


def evaluate(rows):
    import math
    answers = read(DATA / "answers.json")
    scores = read(OUT / "retrieval.json")
    qwen = read(OUT / "qwen.json")
    assert qwen["manifest_sha256"] == hashlib.sha256((DATA / "queries.json").read_bytes()).hexdigest()
    reviews = {r["query_id"]:r for r in qwen["rows"]}
    assert set(answers) == set(scores) == set(reviews) == {r["qid"] for r in rows}
    counts = defaultdict(lambda:dict(n=0, **dict.fromkeys(METHODS, 0)))
    outcomes = []
    for r in rows:
        qid = r["qid"]
        answer = answers[qid]
        assert reviews[qid]["candidates"] == r["candidates"] and reviews[qid]["reference"] == r["reference"]
        values = dict(scores[qid],qwen=reviews[qid]["margins"])
        target = r["candidates"].index(answer["target"])
        hit = {}
        for method in METHODS:
            v = values[method]
            assert len(v) == 3 and all(math.isfinite(s) for s in v)
            hit[method] = all(v[target] > s for i,s in enumerate(v) if i != target)
        kinds = answer["types"]
        groups = ["全部", "场景/"+answer["scene"]]
        groups += ["单条件", kinds[0]] if len(kinds)==1 else ["双条件", "组合/"+" + ".join(kinds)]
        for group in groups:
            counts[group]["n"] += 1
            for m in METHODS:
                counts[group][m] += int(hit[m])
        outcomes.append(dict(**r, **answer, scores=values, correct=hit))
    write(OUT / "summary.json",counts)
    write(OUT / "outcomes.json",outcomes)
    report(counts,outcomes)
    print(json.dumps(counts,ensure_ascii=False,indent=2))


def report(counts, outcomes):
    design = read(DATA / "design.json")
    source = read(DATA / "provenance.json")
    methods = {"image":"只看原图相似度","lincir":"原版 LinCIR","adapted":"MA-CIR 微调","qwen":"Qwen 对照复核"}
    lines = ["# 新生成场景的多题型检索横评", "",
             "12 个新场景，每个场景让两个条件独立变化，每种条件组合都有对应图片。四张图轮流当参考，另外三张打乱作为候选。每个参考分别问只改第一项、只改第二项和两项都改，共 144 题。单条件题明确要求保留其余内容。双条件题的两个干扰项各只完成一项。",
             "", "例如，同一张花盆照片可以要求把一朵郁金香变成三朵，可以只要求移走旁边的园艺铲，也可以同时要求这两件事。三个问题的正确图各不相同。", "",
             "[看图逐题对照](逐题看图.html) · [全部生成图](../../data/broad_edits_20261125/overview.jpg) · [题目](../../data/broad_edits_20261125/queries.json) · [答案](../../data/broad_edits_20261125/answers.json) · [逐题得分](outcomes.json)", "",
             "## 同一批题上的首选命中数", "",
             "第一列方法忽略指令，作为对照。其余依次使用项目原版 LinCIR、此前在 MA-CIR 上训练的普通微调权重、沿用原提示的 Qwen3-VL-2B 双图复核。四种方法看到同样的三张候选，正确图独占第一才算通过。下列分组有重叠，按各行分母解读。", "",
             "|题型|题数|"+"|".join(methods.values())+"|","|---|---:|---:|---:|---:|---:|"]
    groups = ["全部","单条件","双条件"]
    groups += list(dict.fromkeys(kind for s in design for kind in s["types"]))
    groups += list(dict.fromkeys("组合/"+" + ".join(s["types"]) for s in design))
    for name in groups:
        group = counts[name]
        lines.append("|"+"|".join(map(str,[name,group["n"],*[group[m] for m in METHODS]]))+"|")
    lines.extend(["","## 单条件题是怎么错的", "",
                  "一个干扰项只改了另一件事，另一个完成了指定改动，却把本应保留的条件也改了。只统计唯一首选，榜首并列另列。", "",
                  "|方法|选对|只改了别的条件|改对但多改了一项|榜首并列|","|---|---:|---:|---:|---:|"])
    errors = {}
    qwen_extra = []
    for m,label in methods.items():
        error = [0,0,0,0]
        for row in outcomes:
            if len(row["types"]) != 1:
                continue
            scores = row["scores"][m]
            winners = [i for i,v in enumerate(scores) if v == max(scores)]
            if len(winners) != 1:
                error[3] += 1
                continue
            pick = row["candidates"][winners[0]]
            states = source[row["scene"]]["images"]
            if pick == row["target"]:
                error[0] += 1
            elif states.index(row["reference"]) ^ states.index(pick) == 3:
                error[2] += 1
                if m=="qwen":
                    qwen_extra.append(row)
            else:
                error[1] += 1
        assert sum(error)==counts["单条件"]["n"] and error[0]==counts["单条件"][m]
        errors[m] = error
        lines.append("|"+"|".join(map(str,[label,*error]))+"|")
    extra_scenes = {r["scene"] for r in qwen_extra}
    extra_types = {r["types"][0] for r in qwen_extra}
    examples = " · ".join(f'[{r["scene"]} {r["qid"]}](逐题看图.html#{r["qid"]})'
                          for r in qwen_extra[:3])
    lines.extend(["", f'整句复核在单条件题上有 {len(qwen_extra)} 次独自选中了多改一项的图，涉及 {len(extra_scenes)} 个场景、{len(extra_types)} 种单条件题。另有 {errors["qwen"][3]} 题榜首并列。可打开逐题对照查看原图、指令和候选。{examples}'])
    if (OUT / "clauses.json").exists():
        lines.extend(["",*clause_report(outcomes)])
    lines.extend(["","## 这些结果能回答什么", "",
                  "这是受控的候选排序。图片已按四格设计目视复核，答案由场景状态给出。每类单条件来自 2 个场景，颜色来自 4 个。144 题复用了同一场景的参考和候选，独立场景数为 12。生成图可能带有光影、轮廓或镜像线索。名次差异描述这一批题上的表现；真实图库的召回能力仍应采用公开评测。", "",
                  "下一批先按题型换主体、背景和措辞，在运行前锁定答案。对持续出错的类型，再比较增强规则和冻结的原策略；保留其他题型观察误伤。各批次按来源场景切分，已用于选择改法的场景归入开发集。"])
    (OUT / "实验结果.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    gallery(outcomes, methods)


def gallery(outcomes, methods, data=DATA, out=OUT):
    sections = []
    directory = f"../../data/{data.name}/images/"
    for row in outcomes:
        figures = []
        for i,name in enumerate([row["reference"],*row["candidates"]]):
            label = "参考图" if i==0 else f"候选 {i}"
            if name == row["target"]:
                label += " · 正确答案"
            figures.append(f'<figure><img loading="lazy" src="{directory}{name}" alt="{label}"><figcaption>{label}</figcaption></figure>')
        verdicts = []
        for key,title in methods.items():
            if key not in row["scores"]:
                continue
            scores = row["scores"][key]
            winners = [str(i+1) for i,s in enumerate(scores) if s==max(scores)]
            pick = "、".join(winners) + (" 并列" if len(winners)>1 else "")
            verdicts.append(f'{title}选 {pick}')
        kind = "、".join(row["types"])
        passed = "答对" if row["correct"]["qwen"] else "未答对"
        sections.append(f'<article id="{row["qid"]}" data-kinds="{escape(kind)}" data-hit="{passed}"><h2>{row["qid"]}　{escape(kind)}</h2><p lang="en">{escape(row["instruction"])}</p><div class="photos">{"".join(figures)}</div><p>{"　·　".join(verdicts)}</p></article>')
    kinds = sorted({t for row in outcomes for t in row["types"]})
    choices = "".join(f"<option>{escape(t)}</option>" for t in kinds)
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>多题型逐题对照</title>
<style>body{max-width:1050px;margin:auto;padding:1rem;font:16px/1.6 system-ui,sans-serif;color:#202924;background:#f3f4ef}h1{margin-bottom:.3rem}h2{font-size:1.15rem}label{display:inline-block;margin-right:1em}select{font:inherit}article{background:white;border:1px solid #d3d8d4;border-radius:8px;padding:1rem;margin:1rem 0}.photos{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.5rem}figure{margin:0}img{width:100%;height:auto;display:block}figcaption{font-size:.9rem}article[hidden]{display:none}@media(max-width:650px){.photos{grid-template-columns:1fr 1fr}}</style>
<h1>多题型逐题对照</h1><label>题型 <select id="kind"><option value="">全部</option>""" + choices + """</select></label><label>Qwen 整句复核 <select id="res"><option value="">全部</option><option>答对</option><option>未答对</option></select></label><output id="count"></output>
""" + "\n".join(sections) + """
<script>
const kind=document.querySelector('#kind'),res=document.querySelector('#res');
function filter(){let count=0;for(const item of document.querySelectorAll('article')){
  item.hidden=(kind.value&&!item.dataset.kinds.split('、').includes(kind.value))||(res.value&&item.dataset.hit!==res.value);
  if(!item.hidden)count++;
}document.querySelector('#count').textContent=count+' 题';}
kind.onchange=res.onchange=filter;filter();
</script></html>"""
    (out / "逐题看图.html").write_text(page,encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare","retrieve","review","clauses","evaluate"))
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        {"retrieve":retrieve,"review":review,"clauses":review_clauses,"evaluate":evaluate}[stage](read(DATA / "queries.json"))
