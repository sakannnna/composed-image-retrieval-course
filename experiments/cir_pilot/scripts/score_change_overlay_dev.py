"""Freeze lexical slices, then compare unchanged, aligned, and shifted inputs."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import re

import numpy as np

from summarize_validation_statistics import components, paired_interval

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/变化定位_20261123"
BASE = ROOT / "results/development/lincir_rankings.json"
OLD = ROOT / "results/方案改进_20261118/vlm292"
OLD_RANK = OLD / "score_ablation/direct_semantic_only_rankings.json"
RULES = {
    "horizontal": r"\b(?:left|right|leftmost|rightmost)\b",
    "vertical": r"\b(?:top|bottom|above|below|upper|lower|uppermost|lowermost|topmost|bottommost)\b",
    "size": r"\b(?:small|smaller|smallest|little|large|larger|largest|big|bigger|biggest|tiny|tinier|tiniest|tall|taller|tallest|short|shorter|shortest)\b",
}
LABELS = {"all":"全部开发查询","horizontal":"含水平方位词","vertical":"含垂直方位词","direction":"含任一方位词",
          "size":"含大小／高矮词","overlap":"同时含方位与大小词","either":"方位或大小词（并集）","other":"其余指令"}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def put(path, doc):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(path)


def freeze_slices():
    base = read(BASE)
    ids = [row["query_id"] for row in base]
    assert len(set(ids)) == len(ids) == 292
    assert set(ids) == set(read(ROOT / "results/frozen_split.json")["development_ids"])
    sets = {k: {r["query_id"] for r in base if re.search(expr,r["relative_caption"],re.I)} for k,expr in RULES.items()}
    sets["direction"] = sets["horizontal"] | sets["vertical"]
    sets["overlap"] = sets["direction"] & sets["size"]
    sets["either"] = sets["direction"] | sets["size"]
    sets["all"] = set(ids)
    sets["other"] = sets["all"] - sets["either"]
    plan = {"source_sha256":digest(BASE),"primary":"All 292 queries R@1; aligned minus original full-input and aligned minus same-opacity shifted control",
            "secondary":"R@5; R@10 unchanged; all lexical slices are descriptive; inspect error movement without tuning on these scores",
            "filter":"Case-insensitive word search on relative_caption only. Lexical slices may contain false positives and missed paraphrases. Before new scoring.",
            "regex":RULES,"inference":"Every selected query uses all original LinCIR top10 candidates, irrespective of subgroup.",
            "ties":"Descending conditional Yes probability, ties use the previous LinCIR order. Score ties also tabulated separately.",
            "groups":{k:sorted(sets[k]) for k in LABELS},"bootstrap":"Query-weighted paired difference, resample whole source-image families, 10000 draws, seed 20261118."}
    OUT.mkdir(exist_ok=True,parents=True)
    path = OUT / "evaluation_plan.json"
    if path.exists():
        existing = read(path)
        existing.pop("frozen_utc")
        assert plan == existing, "Existing evaluation plan and current inputs disagree"
    else:
        put(path,{**plan,"frozen_utc":datetime.now(timezone.utc).isoformat()})
    return base,plan


METHODS = {"lin":"LinCIR","original":"原双图核验","aligned":"变化位置叠色","shifted":"错位叠色"}
PAIRS = [("original","aligned"),("shifted","aligned"),("original","shifted")]


def audited_records(directory, base, mode):
    records = {}
    checksum = sha256()
    config = set()
    for path in sorted(directory.glob("*.json")):
        binary = path.read_bytes()
        checksum.update(path.name.encode() + b"\0" + sha256(binary).digest())
        rec = json.loads(binary)
        q, rank = map(int,path.stem.split("_")[:2])
        assert q in base and 0 <= rank < 10 and (q,rank) not in records
        assert rec["status"] == "ok" and rec["query_id"] == q
        assert rec["reference"] == base[q]["reference_image"]
        assert rec["candidate"] == base[q]["top100"][rank]["image"]
        if mode != "original":
            assert rec["mode"] == mode and rec["original_rank"] == rank + 1
        config.add(rec["config_hash"])
        parsed = rec["parsed"]
        prob, margin = parsed["yes_probability"], parsed["yes_logit"] - parsed["no_logit"]
        assert isfinite(margin) and 0 <= prob <= 1
        assert isclose(prob, 1 / (1 + np.exp(-margin)), abs_tol=2e-7)
        records[q,rank] = rec
    assert len(config) == 1 and len(records) == len(base)*10
    return records, {"config_hash":config.pop(),"raw_record_set_sha256":checksum.hexdigest(),"valid_calls":len(records)}


def score_methods(base_list):
    base = {r["query_id"]:r for r in base_list}
    families = dict(zip(base,components(base_list,"macir-heldout")))
    rows, sources = {}, {}
    old_inputs, mask_diagnostics = {}, {}
    for mode in METHODS:
        if mode == "lin":
            ranks_file = BASE
            ranked = base
        else:
            old = mode == "original"
            record_dir = OLD/"direct/c423d02baa3cd5a3/records" if old else OUT/mode/"records"
            ranks_file = OLD_RANK if old else OUT/mode/"rankings.json"
            if not old:
                s = read(OUT/mode/"summary.json")
                assert s["complete"] and s["query_count"] == 292 and s["records"] == 2920 and s["invalid"] == 0
            ranked = {r["query_id"]:r for r in read(ranks_file)}
            assert set(ranked) == set(base)
            recs, sources[mode] = audited_records(record_dir,base,mode)
            if not old:
                assert s["config_hash"] == sources[mode]["config_hash"]
                assert s["rankings_sha256"] == digest(ranks_file)
                sources[mode]["runtime"] = {k:s[k] for k in ("model_forward_seconds_all_records","peak_allocated_MiB","paired_runner_wall_seconds_including_both_modes","new_calls_this_invocation")}
        sources.setdefault(mode,{})["rankings_sha256"] = digest(ranks_file)
        for q,b in base.items():
            top = b["top100"][:10]
            if mode == "lin":
                values = [c["score"] for c in top]
                rows[q] = {"query_id":q,"source_family":families[q],"instruction":b["relative_caption"],
                           "reference_image":b["reference_image"],"target_image":b["target_image"],"methods":{}}
            else:
                values = []
                for i in range(10):
                    rec = recs[q,i]
                    values.append(rec["parsed"]["yes_probability"])
                    if mode == "original":
                        old_inputs[q,i] = (rec["image_grid_thw"],rec["input_tokens"],rec["prompt_sha256"],rec["cache_key"])
                    else:
                        assert (rec["image_grid_thw"],rec["input_tokens"],rec["prompt_sha256"],rec["original_cache_key"]) == old_inputs[q,i]
                        if mode == "aligned":
                            mask_diagnostics[q,i] = rec["overlay_diagnostics"]
                        else:
                            assert rec["overlay_diagnostics"] == mask_diagnostics[q,i]
            order = sorted(range(10),key=values.__getitem__,reverse=True)
            head = [top[i]["image"] for i in order]
            expected = head + [v["image"] for v in b["top100"][10:]]
            assert expected == [v["image"] for v in ranked[q]["top100"]]
            target = b["target_image"]
            rank = head.index(target)+1 if target in head else b["target_rank"]
            assert rank == ranked[q]["target_rank"]
            rows[q]["methods"][mode] = {"target_rank":rank,"top1_image":head[0],"top1_tie":values.count(max(values))>1,
                                         "any_score_tie":len(set(values))<10,"candidates_tied_at_top":values.count(max(values))}
    stats = {m:sum(v["methods"][m]["target_rank"]==1 for v in rows.values()) for m in METHODS}
    assert stats["lin"] == 74 and stats["original"] == 107
    assert sum(v["methods"]["original"]["target_rank"]<=5 for v in rows.values()) == 249
    return rows,sources


def summarize(rows):
    n = len(rows)
    if not n:
        return {"n":0}
    families = [v["source_family"] for v in rows]
    totals, effects = {}, {}
    for m in METHODS:
        x = [v["methods"][m] for v in rows]
        totals[m] = {f"R@{k}":sum(t["target_rank"]<=k for t in x) for k in (1,5,10)}
        totals[m].update(top1_tie_queries=sum(t["top1_tie"] for t in x),
                         any_score_tie_queries=sum(t["any_score_tie"] for t in x))
    for before,after in PAIRS:
        effect = {}
        for k in (1,5):
            d = np.asarray([int(v["methods"][after]["target_rank"]<=k)-int(v["methods"][before]["target_rank"]<=k) for v in rows])
            effect[f"R@{k}"] = {**paired_interval(d,families), "gains":int((d>0).sum()),"losses":int((d<0).sum()),
                                 "unchanged":int((d==0).sum())}
        effect["top1_image_changed"] = sum(v["methods"][before]["top1_image"]!=v["methods"][after]["top1_image"] for v in rows)
        effects[f"{after}_minus_{before}"] = effect
    assert len({t["R@10"] for t in totals.values()})==1
    return {"n":n,"families":len(set(families)),"methods":totals,"differences":effects}


def score_entry(count, n):
    return f"{count}/{n}（{100*count/n:.2f}%）"


def interval_text(result):
    lo,hi = result["paired_cluster_bootstrap_95_percentile_interval"]
    return f"{result['difference_percentage_points']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def render_comparison(summary, rows):
    """Show two approaches and their controls on the same queries and metric."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    directional = read(OUT/"directional_dev.json")
    cpu = directional["summary"]["whole"]
    image = summary["groups"]["all"]
    n = image["n"]
    assert cpu["n"] == n and cpu["families"] == image["families"]
    assert {r["qid"] for r in directional["rows"]} == set(rows)
    assert all(r["ranks"]["original"] == rows[r["qid"]]["methods"]["original"]["target_rank"]
               for r in directional["rows"])
    common_hits = image["methods"]["original"]["R@1"]
    assert common_hits == cpu["methods"]["original"]["R@1"]["hits"]
    points = []
    for label, method in (("标出变化位置","aligned"),("平移同一遮罩","shifted")):
        points.append((label, image["methods"][method]["R@1"],
                       image["differences"][method+"_minus_original"]["R@1"]))
    for label,method in (("按指令方位加分","position"),("按相反方位加分","reverse")):
        res = cpu["methods"][method]["R@1"]
        points.append((label, res["hits"], res["vs_original"]))

    with plt.rc_context({"font.family":"Microsoft YaHei", "axes.unicode_minus":False,
                         "savefig.facecolor":"white"}):
        fig = plt.figure(figsize=(11.8,6.3))
        fig.text(.045,.90,"怎样把变化位置用于候选排序？",fontsize=23,weight="bold",color="#152C39")
        fig.text(.046,.822,
                 f"MA-CIR 开发集全部 {n} 条  ·  原双图核验首位命中 {common_hits}/{n}（{100*common_hits/n:.1f}%）",
                 fontsize=12,color="#374C5B")
        ax = fig.add_axes([.44,.23,.52,.49])
        ax.set_ylim(-.58,3.58)
        bounds = [x for _,_,res in points for x in res["paired_cluster_bootstrap_95_percentile_interval"]]
        step = 5
        extent = max(10, int(np.ceil((max(map(abs,bounds))+1)/step))*step)
        ax.set_xlim(-extent,extent)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#DCE4E7",linewidth=.7)
        ax.axvline(0,color="#445A68",linewidth=1.2)
        ax.xaxis.set_major_locator(MultipleLocator(step))
        ax.set_yticks([])
        ax.tick_params(axis="x",length=0,labelcolor="#485D68",labelsize=10,pad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.text(.046,.758,"方法与对照",fontsize=11,weight="bold")
        fig.text(.296,.758,"首位命中",fontsize=11,weight="bold")
        fig.text(.44,.758,"与原双图核验的首位命中率之差（百分点）",fontsize=11,weight="bold")
        for (label,hit,res),y,color in zip(points,(3.20,2.26,.74,-.20),
                                          ("#007B79","#707E85","#007B79","#707E85")):
            value = res["difference_percentage_points"]
            lo,hi = res["paired_cluster_bootstrap_95_percentile_interval"]
            ax.plot([lo,hi],[y,y],color=color,lw=2.3,solid_capstyle="round")
            ax.scatter(value,y,s=58,color=color,edgecolors="white",linewidth=1,zorder=3)
            ax.annotate(f"{value:+.1f}",xy=(value,y),xytext=(0,6),textcoords="offset points",
                        ha="center",fontsize=10,color=color,weight="bold")
            fy = .23 + .49*(y+.58)/4.16
            fig.text(.046,fy,label,ha="left",va="center",fontsize=12,color=color)
            fig.text(.296,fy,f"{hit}/{n}",ha="left",va="center",fontsize=12,color="#152C39")
        fig.add_artist(plt.Line2D([.045,.96],[.485,.485],transform=fig.transFigure,color="#C8D4D9",lw=.6))
        fig.text(.046,.105,"上两行直接修改候选图输入。下两行保留原图，仅对含单一明确方位词的 96 条指令调整候选分数。",
                 fontsize=10,color="#435864")
        fig.text(.046,.053,"横线给出按 49 个来源家族配对重采样的 95% 区间。每种方法使用相同的前十候选。",
                 fontsize=10,color="#435864")
        fig.savefig(OUT/"变化定位_两条方法的首位命中.png",dpi=185)
        plt.close(fig)
    return cpu


def write_report(summary, rows):
    groups = summary["groups"]
    first = groups["all"]
    n = first["n"]
    lines = ["# 变化位置叠色对 MA-CIR 开发集检索的影响","",
             f"全部 {n} 条查询、{first['families']} 个来源家族。沿用原提示、模型、每条问题的前 10 张候选和原有图像预算。对齐叠色根据参考图与候选图的像素差异标出变化位置，错位对照对同一张遮罩循环平移，保留遮罩的像素强度分布。","",
             "| 方法 | 首位命中 R@1 | 前五命中 R@5 | 前十覆盖 R@10 | 最高分并列查询 |",
             "|---|---:|---:|---:|---:|"]
    for m,label in METHODS.items():
        t=first["methods"][m]
        lines.append("| "+label+" | "+" | ".join(score_entry(t[f"R@{k}"],n) for k in (1,5,10))+f" | {t['top1_tie_queries']} |")
    lines+=["","最高分并列时沿用 LinCIR 的先后次序。每条查询前十的图片集合及第 11–100 名顺序已逐一复算。","",
            "| 配对比较 | R@1 上升／下降 | R@1 差值及 95% 区间（百分点） | R@5 上升／下降 | R@5 差值及 95% 区间（百分点） |",
            "|---|---:|---:|---:|---:|"]
    for before,after in PAIRS:
        e=first["differences"][f"{after}_minus_{before}"]
        a,b=e["R@1"],e["R@5"]
        lines.append(f"| {METHODS[after]} 减 {METHODS[before]} | {a['gains']}／{a['losses']} | {interval_text(a)} | {b['gains']}／{b['losses']} | {interval_text(b)} |")
    a=first["differences"]["aligned_minus_original"]["R@1"]
    b=first["differences"]["aligned_minus_shifted"]["R@1"]
    lo,hi=b["paired_cluster_bootstrap_95_percentile_interval"]
    if lo>0:
        position_note="当前样本中，对齐位置相对错位的差值区间全为正。"
    elif hi<0:
        position_note="当前样本中，错位叠色的首位命中更多，差值区间全为负。"
    else:
        position_note="对齐与错位的配对差值区间包含 0，目前仍难区分正确标记位置带来的增益和样本波动。"
    align = first["differences"]["aligned_minus_original"]
    r5 = align["R@5"]
    r5lo,r5hi = r5["paired_cluster_bootstrap_95_percentile_interval"]
    lines.extend(["",f"对齐叠色让 {align['top1_image_changed']} 条查询换了首图。相对原双图核验，它让 {a['gains']} 条目标升到第一，同时让 {a['losses']} 条既有首位命中落后。前五命中净变化 {r5['gains']-r5['losses']:+d} 条，差值区间为 [{r5lo:+.2f}, {r5hi:+.2f}] 个百分点。相对错位叠色，首位命中净变化 {b['gains']-b['losses']:+d} 条。"+position_note,
                  "","区间以来源图像家族为单位，做 10,000 次配对重采样，查询等权。‘上升／下降’只计跨过该指标命中界限的查询。比较对齐和错位两种叠色，可以判断标记正确位置是否有额外价值。"])
    if "directional_comparison" in summary:
        cpu = summary["directional_comparison"]["whole"]["methods"]
        pos,rev = cpu["position"]["R@1"],cpu["reverse"]["R@1"]
        lines+=["", "## 将方位信息直接用于排序","",
                f"相同的 {n} 条查询中，另一项实验在指令仅含一个明确方位词时，把候选图变化重心与该方位的一致程度加入原核验分数。该规则触发 96 条，其余保留原排序。全体首位命中为 {score_entry(pos['hits'],n)}，比原核验多 {pos['gains']-pos['losses']} 条。将同一项反向计分后，首位命中为 {score_entry(rev['hits'],n)}。","",
                "![两种变化位置用法的首位命中](变化定位_两条方法的首位命中.png)","",
                "[方位加分实验的逐查询结果](directional_dev.json)"]
    lines+=["","## 预先固定的指令切片","",
            "| 切片 | 查询／家族 | 前十覆盖 | 原提示 R@1 | 对齐 R@1 | 错位 R@1 | 对齐减原提示 R@1（百分点） | 对齐减错位 R@1（百分点） |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g,label in LABELS.items():
        if g=="all":
            continue
        s=groups[g]
        if not s["n"]:
            lines.append(f"| {label} | 0 | — | — | — | — | — | — |")
            continue
        e=s["differences"]
        subset_cells=[score_entry(s["methods"][m]["R@1"],s["n"]) for m in ("original","aligned","shifted")]
        coverage = score_entry(s["methods"]["lin"]["R@10"],s["n"])
        lines.append(f"| {label} | {s['n']}／{s['families']} | {coverage} | "+" | ".join(subset_cells+[interval_text(e["aligned_minus_original"]["R@1"]),interval_text(e["aligned_minus_shifted"]["R@1"])])+" |")
    lines+=["","词汇分组按整词、忽略大小写匹配。方位含水平和垂直，大小含高矮，分组详情及交集见冻结表。切片成员由原始指令决定，可能包括对朝向等属性的描述。各切片是探索性描述，区间未经多重比较校正。","",
            "水平子组仅有 5 个来源家族，垂直子组有 13 个，大小子组有 12 个。少数组的重采样区间可能很不稳定，应结合实际命中条数阅读。","",
            "## 两种着色给出不同首位的例子","",
            "每种命中方向选查询编号最小的一例。表中数字是同一张标注目标图的名次。","",
            "| 哪个方法找到目标 | 查询编号 | 原始修改句 | 原双图名次 | 对齐名次 | 错位名次 |",
            "|---|---:|---|---:|---:|---:|"]
    for delta,label in ((1,"仅对齐首位命中"),(-1,"仅错位首位命中")):
        examples = [q for q,r in rows.items() if r["paired_hit_changes"]["aligned_minus_shifted"]["R@1"]==delta]
        if examples:
            q=min(examples)
            r=rows[q]
            instruction = r["instruction"].replace("|","\\|")
            lines.append(f"| {label} | {q} | {instruction} | "+" | ".join(str(r["methods"][m]["target_rank"]) for m in ("original","aligned","shifted"))+" |")
        else:
            lines.append(f"| {label} | — | 本组没有符合条件的例子 | — | — | — |")
    if (OUT/"开发样例_实际变化与错位标记.jpg").is_file():
        lines.extend(["","[查看同一对图片上两种着色的位置差异](开发样例_实际变化与错位标记.jpg)"])
    lines+=["","## 本机投入",""]
    for m in ("aligned","shifted"):
        res=summary["sources"][m]["runtime"]
        lines.append(f"- {METHODS[m]}共 2,920 条有效候选记录，前向累计 {res['model_forward_seconds_all_records']/60:.2f} 分钟，峰值张量显存 {res['peak_allocated_MiB']:.0f} MiB。")
    wall=max(summary["sources"][m]["runtime"]["paired_runner_wall_seconds_including_both_modes"] for m in ("aligned","shifted"))
    lines+=["",f"两种输入交错运行，共耗时 {wall/60:.2f} 分钟，包括两组前向、读图与处理。原检索与原双图推理均复用已保存结果。","",
            "MA-CIR 每条查询按数据集指定的目标图判分。目标未进入前十时，重排无法找回它。其他排名靠前的候选可能也符合自然语言要求，以上分数衡量对指定编辑结果的复原程度。","",
            "本轮只分析 292 条已观察开发查询。像素差异同时对视角、背景和光照变化敏感。近似均匀的遮罩平移后仍然近似均匀，这会减弱错位对照。","",
            "[抽样范围与词表](evaluation_plan.json) · [完整统计、分项与来源](evaluation.json) · [逐查询目标名次、首位图片与平分](query_results.json)"]
    if (OUT/"平均着色量弱对照.md").is_file():
        lines.extend(["","[事后诊断：只按平均着色量重排](平均着色量弱对照.md)"])
    (OUT/"结果.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-only",action="store_true")
    args = parser.parse_args()
    base,plan=freeze_slices()
    if args.freeze_only:
        print({g:len(ids) for g,ids in plan["groups"].items()})
        return
    rows,sources=score_methods(base)
    for q,r in rows.items():
        r["target_in_fixed_top10"]=r["methods"]["lin"]["target_rank"]<=10
        r["lexical_slices"]=[g for g in LABELS if g!="all" and q in plan["groups"][g]]
        r["paired_hit_changes"]={}
        for old,new in PAIRS:
            a,b=r["methods"][old]["target_rank"],r["methods"][new]["target_rank"]
            r["paired_hit_changes"][f"{new}_minus_{old}"]={f"R@{k}":int(b<=k)-int(a<=k) for k in (1,5)}
    groups={g:summarize([rows[q] for q in ids]) for g,ids in plan["groups"].items()}
    summary={"plan_sha256":digest(OUT/"evaluation_plan.json"),"sources":sources,"groups":groups}
    if (OUT/"directional_dev.json").is_file():
        summary["directional_comparison"]={"whole":render_comparison(summary, rows),
                                           "source_sha256":digest(OUT/"directional_dev.json")}
    put(OUT/"query_results.json",list(rows.values()))
    put(OUT/"evaluation.json",summary)
    write_report(summary, rows)
    print(json.dumps(groups["all"],ensure_ascii=False))


if __name__ == "__main__":
    main()
