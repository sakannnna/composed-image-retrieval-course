"""Reconcile saved ranks by query ID, using MA-CIR's original condition labels."""
import json
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
FIXED = RESULTS / "固定验证_20261118"
LOCAL = RESULTS / "语义变化_20261123"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rankings(dataset, method):
    return read(FIXED / dataset / "direct" / "c423d02baa3cd5a3" / f"{method}_rankings.json")


def index(rows, key):
    indexed = {int(row[key]): row for row in rows}
    assert len(indexed) == len(rows)
    return indexed


def main():
    baseline = index(rankings("macir-heldout", "lincir"), "query_id")
    direct = index(rankings("macir-heldout", "direct_pure"), "query_id")
    edge = index(read(RESULTS / "变化定位_20261123" / "edge_holdout.json")["rows"], "qid")
    semantic = read(LOCAL / "score_holdout.json")
    ids = list(map(int, semantic["query_ids"]))
    assert len(ids) == len(set(ids)) == 1621
    assert set(ids) == baseline.keys() == direct.keys() == edge.keys()
    assert all(len(values) == len(ids) for values in semantic["ranks"].values())
    counts = {key: Counter() for key in ("add", "remove", "replace", "all")}
    for i, q in enumerate(ids):
        old, new = baseline[q], direct[q]
        assert old["target_image"] == new["target_image"]
        assert {x["image"] for x in old["top100"][:10]} == {x["image"] for x in new["top100"][:10]}
        steps = edge[q]["ranks"]
        assert new["target_rank"] == steps["original"]
        assert steps["edge"] == semantic["ranks"]["base"][i]
        ranks = dict(initial=old["target_rank"], direct=new["target_rank"],
                     position=steps["position"], geometry=steps["edge"],
                     local=semantic["ranks"]["local"][i], calibrated=semantic["ranks"]["trained"][i])
        covered = ranks["initial"] <= 10
        assert all((rank <= 10) == covered for rank in ranks.values())
        for group in (old["condition_type"], "all"):
            counts[group].update(n=1, top10=int(covered))
            counts[group].update(k for k, rank in ranks.items() if rank == 1)
    print("原始操作标签    题数    前十    初检    核验    加方位  加轮廓  加局部  校准版")
    for label, row in counts.items():
        print(f"{label:12}", *(f"{row[k]:7}" for k in
              ("n", "top10", "initial", "direct", "position", "geometry", "local", "calibrated")))
    for method in ("lincir", "direct_pure"):
        dog = index(rankings("circo-val", method), "id")[1]
        assert dog["reference_img_id"] == 283001
        print("CIRCO #1", method, "标注图排名", sorted(dog["positive_ranks"]),
              "前五图片", dog["top100"][:5])


if __name__ == "__main__":
    main()
