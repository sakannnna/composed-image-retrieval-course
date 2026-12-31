"""Apply the pilot's unweighted object rule to actual retrieved top tens on MA-CIR."""
import numpy as np
import torch
import torch.nn.functional as F

from evaluate_new_edit_pilot import OUT
from train_lincir_adapter import HOLD, ROOT, gallery_data, read, save


def run():
    rows = read(HOLD / "lincir_rankings.json")
    folder = ROOT / "results/语义变化_20261123"
    parsed = {r["qid"]:r for r in read(folder / "parsed_holdout.json")}
    names, raw = gallery_data()
    gallery = F.normalize(raw, dim=-1).numpy()
    lookup = {n:i for i,n in enumerate(names)}
    with np.load(folder / "text_holdout.npz",allow_pickle=False) as data:
        embeddings = F.normalize(torch.from_numpy(data["features"].astype(np.float32)),dim=-1).numpy()
        text = dict(zip(data["prompts"].tolist(),embeddings))
    ranks = np.array([r["target_rank"] for r in rows])
    updated = {key:ranks.copy() for key in ("presence","disappearance","replace_only_posthoc")}
    eligible_indices = {"add": [], "replace": []}
    covered = 0
    for i,row in enumerate(rows):
        phrase = parsed[row["query_id"]]
        op = phrase["operation"]
        if op not in ("add","replace") or not phrase["new"] or (op=="replace" and not phrase["old"]):
            continue
        covered += 1
        eligible_indices[op].append(i)
        candidates = [c["image"] for c in row["top100"][:10]]
        images = gallery[[lookup[n] for n in candidates]]
        scores = images @ text[phrase["new"]]
        if op == "add":
            scores = scores + images @ gallery[lookup[row["reference_image"]]]
        signed = scores if op == "add" else scores - images @ text[phrase["old"]]
        for k,score in (("presence",scores),("disappearance",signed)):
            order = np.argsort(-score,kind="stable")
            if row["target_image"] in candidates:
                actual = candidates.index(row["target_image"])
                assert actual+1==ranks[i]
                updated[k][i] = 1+int(np.flatnonzero(order==actual)[0])
        if op == "replace":
            updated["replace_only_posthoc"][i] = updated["disappearance"][i]
    summary = {}
    for k, rank in {"baseline":ranks,**updated}.items():
        summary[k] = {f"r{n}":int((rank<=n).sum()) for n in (1,5,10)}
        summary[k].update(gains=int(((ranks>1)&(rank==1)).sum()),losses=int(((ranks==1)&(rank>1)).sum()))
        assert summary[k]["r10"] == int((ranks<=10).sum())
    subgroups = {op:dict(n=len(ix),baseline_r1=int((ranks[ix]==1).sum()),
                         signed_r1=int((updated["disappearance"][ix]==1).sum())) for op,ix in eligible_indices.items()}
    save(OUT / "原图库前十重排.json", {"queries":len(rows),"eligible":covered,"summary":summary,"eligible_by_operation":subgroups,
         "qids":[r["query_id"] for r in rows],"ranks":{k:v.tolist() for k,v in updated.items()}})
    print(covered,summary)


if __name__=="__main__":
    run()
