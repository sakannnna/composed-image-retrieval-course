"""Replay only the score-gap limit against the archived automatic-box experiment."""
from collections import Counter
import csv
import json
from math import inf
from pathlib import Path

from evaluate_reference_boxes import review


PHOTO = Path(__file__).resolve().parents[3] / "实拍验证"
OUT = PHOTO / "复核分差"
LIMITS = {"1.0": 1.0, "1.5": 1.5, "2.0": 2.0, "不限": inf}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replay(row, prior):
    records = prior["records"]
    names = row["candidates"]
    assert row["qid"] == prior["qid"] and row["reference"] == prior["reference"]
    assert names == [r["image"] for r in records] and len(names) == len(set(names))
    values = row["values"]["automatic"]
    gaps = [r["fixed_gap"] for r in records]
    scores = [-g for g in gaps]
    scene = [r["scene_margin"] for r in records]
    incumbent = scores.index(max(scores))
    assert gaps[incumbent] == 0 and incumbent == prior["picks"]["fixed"]
    picks = {}
    for label, limit in LIMITS.items():
        allowed = [{"nearby": g <= limit and s >= 0} for g, s in zip(gaps, scene, strict=True)]
        picks[label] = review(allowed, scores, values)
    assert picks["1.0"] == row["picks"]["automatic"]

    target = row["target"]
    gold = names.index(target) if target in names else None
    new_pick = picks["不限"]
    switch_gap = None
    if new_pick != picks["1.0"]:
        # Every newly eligible candidate follows all candidates admitted at 1.0.
        assert picks["1.0"] == incumbent and gaps[new_pick] > 1
        switch_gap = gaps[new_pick]
    if names[picks["1.0"]] == target:
        reason = "原先正确"
    elif gold is None:
        reason = "正确图未进候选"
    elif min(values[gold]) <= 0:
        reason = "正确图未通过三项局部检查"
    elif gold != incumbent and scene[gold] < 0:
        reason = "正确图未通过场景检查"
    elif new_pick != gold:
        reason = "另有排在正确图之前的候选通过检查"
    else:
        assert switch_gap == gaps[gold]
        reason = "仅受分差限制"

    result = {"题号": row["qid"], "参考图": row["reference"], "指令": row["instruction"],
              "指定答案": target, "现规则诊断": reason, "正确图原排序名次": None,
              "正确图分差": None, "正确图场景分": None, "旧物消失": None,
              "新物出现": None, "另一物保留": None, "扩大范围时首次改选的分差": switch_gap}
    if gold is not None:
        result["正确图原排序名次"] = sorted(range(len(scores)), key=gaps.__getitem__).index(gold) + 1
        result["正确图分差"] = gaps[gold]
        result["正确图场景分"] = scene[gold]
        for key, value in zip(("旧物消失", "新物出现", "另一物保留"), values[gold], strict=True):
            result[key] = value
    for label, pick in picks.items():
        result[f"首选_{label}"] = names[pick]
    return result


def main():
    OUT.mkdir(exist_ok=True)
    all_rows = []
    summary = {}
    for split in ("dev", "holdout", "new", "01", "02"):
        archived = load(PHOTO / "自动收紧物体框" / f"audit_{split}.json")
        prior = load(PHOTO / "条件复核" / f"predictions_{split}.json")
        rows = [replay(r, p) for r, p in zip(archived, prior, strict=True)]
        assert len(rows) == len({r["题号"] for r in rows})
        counts = {}
        for label in LIMITS:
            stats = Counter()
            for r in rows:
                base, pick, target = r["首选_1.0"], r[f"首选_{label}"], r["指定答案"]
                stats["正确"] += pick == target
                stats["纠正"] += base != target and pick == target
                stats["误伤"] += base == target and pick != target
                stats["错换成另一错图"] += base != pick and base != target and pick != target
            counts[label] = dict(stats)
        summary[split] = {"题数": len(rows), "结果": counts,
                          "诊断": dict(Counter(r["现规则诊断"] for r in rows))}
        all_rows.extend({"数据": split, **r} for r in rows)
    with (OUT / "逐题记录.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    (OUT / "汇总.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
