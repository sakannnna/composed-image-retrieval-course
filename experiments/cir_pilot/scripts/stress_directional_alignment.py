"""Stress the fixed image-difference centroid under synthetic misregistration."""
from functools import lru_cache
import hashlib
import json
from math import sqrt
from pathlib import Path

import numpy as np
from PIL import Image

from change_overlay import OVERLAY_SPEC, _work_image, prepare_overlay
from score_directional_change import COEFFICIENT, DATA, OUT, OLD, direction
from summarize_validation_statistics import paired_interval

LEVELS = (0, 2, 5)


def read(path):
    return json.loads(path.read_bytes())


def offset_signs(refname, candname):
    """Independent signs per axis, shared across strengths and repeated uses of a pair."""
    key = ("MA-CIR geometry stress v1\0" + refname + "\0" + candname).encode("utf-8")
    hashed = hashlib.sha256(key).digest()
    return tuple(1 if x & 1 else -1 for x in hashed[:2])


@lru_cache(maxsize=56)
def scaled(filename, shape):
    with Image.open(DATA / filename) as im:
        return _work_image(im.convert("RGB"), shape)


@lru_cache(maxsize=8192)
def stress_centres(refname, candname):
    with Image.open(DATA / candname) as im:
        w,h = im.size
    shrink = min(1.0, sqrt(OVERLAY_SPEC["work_pixel_limit"] / (w*h)))
    w,h = max(1, int(w*shrink)),max(1, int(h*shrink))
    ref = scaled(refname,(w,h))
    cand = scaled(candname,(w,h))
    sx,sy = offset_signs(refname,candname)
    values = []
    for percent in LEVELS:
        dx,dy = sx*round(w*percent/100), sy*round(h*percent/100)
        width,height = w-abs(dx),h-abs(dy)
        cx,cy = max(0,-dx),max(0,-dy)
        rx,ry = max(0,dx),max(0,dy)
        # If the candidate moves right, its leftmost pixels meet reference pixels farther right.
        field, _ = prepare_overlay(ref.crop((rx,ry,rx+width,ry+height)),
                                   cand.crop((cx,cy,cx+width,cy+height)))
        assert field.size == (width,height)
        mass = np.asarray(field,dtype=np.float64)
        total = mass.sum()
        if total:
            # Keep measured location in the unshifted candidate coordinates used by the original rule.
            x = np.arange(width) + cx + .5
            y = np.arange(height) + cy + .5
            values.append((float(np.dot(mass.sum(axis=0), x*2/w-1)/total),
                           float(np.dot(mass.sum(axis=1), y*2/h-1)/total)))
        else:
            values.append((0.,0.))
    return values


def describe(rows):
    groups = [r["family"] for r in rows]
    base = [int(r["original_vlm_rank"] == 1) for r in rows]
    aligned = [int(r["position_ranks"]["0"]==1) for r in rows]
    out = {}
    for level in LEVELS:
        ranks = [r["position_ranks"][str(level)] for r in rows]
        hits = [int(rank == 1) for rank in ranks]
        vs_zero = [h-b for h,b in zip(hits,aligned)]
        vs_base = [h-b for h,b in zip(hits,base)]
        out[str(level)] = {
            "R@1":sum(hits), "R@5":sum(r<=5 for r in ranks), "R@10":sum(r<=10 for r in ranks),
            "original_zero_percent_hits_retained":sum(h and b for h,b in zip(hits,aligned)),
            "vs_zero_gains":vs_zero.count(1), "vs_zero_losses":vs_zero.count(-1),
            "vs_raw_vlm_gains":vs_base.count(1),"vs_raw_vlm_losses":vs_base.count(-1),
            "vs_zero":paired_interval(vs_zero,groups), "vs_raw_vlm":paired_interval(vs_base,groups),
        }
    return out


def report(result):
    n, raw = result["queries"], result["original_vlm_R@1"]
    clean = result["levels"]["0"]["R@1"]
    lines = ["# 图像错开几像素之后，方位规则还剩多少收益？", "",
             f"固定 MA-CIR 已观察留出中的 {n} 条方位查询和它们各自原始的十张候选，只给计算像素变化的支路制造位置偏移。原模型的图片、指令和 Yes/No 分差全程复用。原模型有 {raw}/{n} 条指定目标排第一。",
             "", "| 水平、垂直各偏移 | 首位命中 | 对齐时命中的查询仍然命中 | 比对齐新增 / 丢失 | 与原模型差值及 95% 区间（百分点） |",
             "|---|---:|---:|---:|---:|"]
    for s, d in result["levels"].items():
        x = d["vs_raw_vlm"]
        low,high = x["paired_cluster_bootstrap_95_percentile_interval"]
        lines.append(f'| {s}% | {d["R@1"]}/{n}（{100*d["R@1"]/n:.2f}%） | {d["original_zero_percent_hits_retained"]}/{clean} | {d["vs_zero_gains"]} / {d["vs_zero_losses"]} | {x["difference_percentage_points"]:+.2f} [{low:+.2f}, {high:+.2f}] |')
    lines.extend(["", "偏移按工作图宽和高分别取整。例如 400×300 的候选在 2% 档会水平移动 8 像素、垂直移动 6 像素。每对图像用固定哈希产生水平与垂直的正负号，两个强度共用方向。仅在参考与平移候选的共同视野中算差分，并把质心换回候选原坐标，避开补边造成的大面积人工差异。",
                  "",f'0% 的 {n*10:,} 项质心和融合分均与上一轮文件逐项核对。每一强度与原始模型、对齐状态的成对区间按 {result["families"]} 个来源家族重抽样一万次。指令、图库和候选外观来自同一受控编辑数据集，此实验仅衡量固定几何信息通道对两轴同步平移的敏感性。',""])
    return "\n".join(lines)


def main():
    frozen = OUT / "directional_holdout.json"
    baseline_path = OLD / "baselines/macir_heldout/lincir_rankings.json"
    existing = read(frozen)
    assert hashlib.sha256(baseline_path.read_bytes()).hexdigest() == existing["summary"]["source_sha256"]
    originals={r["query_id"]:r for r in read(baseline_path)}
    rows=[]
    for query in (q for q in existing["rows"] if q["direction"]):
        qid = query["qid"]
        base=originals[qid]
        word=query["direction"]
        assert word==direction(base["relative_caption"])
        candidates=query["top10_scores_when_active"]
        assert [x["image"] for x in candidates]==[x["image"] for x in base["top100"][:10]]
        by_level=[{} for _ in LEVELS]
        for entry in candidates:
            centres=stress_centres(base["reference_image"],entry["image"])
            assert np.allclose(centres[0],entry["centroid_xy"],rtol=0,atol=1e-12)
            for i,(x,y) in enumerate(centres):
                geometry={"left":-x,"right":x,"top":-y,"bottom":y}[word]
                adjusted=entry["original"]+COEFFICIENT*geometry
                by_level[i][entry["image"]]=adjusted
                if i==0:
                    assert abs(adjusted-entry["position"])<1e-12
        ranks={}
        for level,table in zip(LEVELS,by_level):
            ordered=sorted(table,key=table.get,reverse=True)
            target=base["target_image"]
            ranks[str(level)]=1+ordered.index(target) if target in table else query["ranks"]["original"]
        assert ranks["0"]==query["ranks"]["position"]
        rows.append({"qid":qid,"family":query["family"],"direction":word,
                     "original_vlm_rank":query["ranks"]["original"],"position_ranks":ranks})
    stats=describe(rows)
    assert len(rows)==413 and stats["0"]["R@1"]==237 and sum(r["original_vlm_rank"]==1 for r in rows)==130
    assert len({s["R@10"] for s in stats.values()})==1
    result={"queries":len(rows),"families":len({x["family"] for x in rows}), "original_vlm_R@1":130,
            "unique_reference_candidate_pairs":stress_centres.cache_info().currsize,
            "changes":"Shift each candidate on both axes by +/-round(pct * dimension / 100). Compute difference only on overlap and report centroid in the original candidate coordinates.",
            "hash_direction":"Low bit of each of first two SHA256 bytes of UTF-8 'MA-CIR geometry stress v1' + NUL + reference filename + NUL + candidate filename. The signs are independent of labels and shared across shift levels.",
            "source_sha256":hashlib.sha256(frozen.read_bytes()).hexdigest(),"levels":stats,"rows":rows}
    (OUT/"方位规则_错位压力.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    (OUT/"方位规则_错位压力.md").write_text(report(result), encoding="utf8")
    print(report(result),flush=True)


if __name__=="__main__":
    main()
