"""Use cached, frozen candidates to isolate the geometry term of the existing rule."""
from score_directional_change import OUT, OLD, RESULTS, COEFFICIENT, read, save
from summarize_validation_statistics import paired_interval


def compare(split, ranking_file):
    raw = {r["query_id"]: r for r in read(ranking_file)}
    source = read(OUT / f"directional_{split}.json")["rows"]
    rows = []
    for r in source:
        if not r["direction"]:
            continue
        q = raw[r["qid"]]
        candidates = r["top10_scores_when_active"]
        assert [x["image"] for x in candidates] == [x["image"] for x in q["top100"][:10]]
        def only_position(c):
            x, y = c["centroid_xy"]
            value = {"left":-x, "right":x, "top":-y, "bottom":y}[r["direction"]]
            assert abs(c["original"] + COEFFICIENT * value - c["position"]) < 1e-10
            return value
        order = [c["image"] for c in sorted(candidates, key=only_position, reverse=True)]
        rank = order.index(q["target_image"]) + 1 if q["target_image"] in order else q["target_rank"]
        rows.append({"qid": r["qid"], "family": r["family"], "initial": q["target_rank"], "geometry_only": rank,
                     "original": r["ranks"]["original"], "position": r["ranks"]["position"]})
    counts = {m: {f"R@{k}": sum(row[m] <= k for row in rows) for k in (1,5,10)}
              for m in ("initial", "geometry_only", "original", "position")}
    differences = []
    for row in rows:
        differences.append(int(row["position"] == 1) - int(row["geometry_only"] == 1))
    return {"n": len(rows), "counts": counts,
            "fusion_vs_geometry_only": paired_interval(differences, [r["family"] for r in rows]),
            "gains": differences.count(1), "losses": differences.count(-1), "rows": rows}


if __name__ == "__main__":
    results = {"protocol": "Exploratory component removal on the same active queries. Geometry only sorts the original top ten by signed mask centroid. Equal scores keep original LinCIR order. The fused rule and its coefficient are unchanged."}
    for split, filepath in (("dev", RESULTS / "development/lincir_rankings.json"),
                            ("holdout", OLD / "baselines/macir_heldout/lincir_rankings.json")):
        results[split] = compare(split, filepath)
        print(split, results[split]["counts"])
    save(OUT / "方位子集_单独位置与融合.json", results)
