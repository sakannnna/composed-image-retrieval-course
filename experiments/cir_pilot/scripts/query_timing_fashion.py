"""Transfer frozen query-compression heads to the full FashionIQ dress gallery."""
import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from broad_edit_probe import ROOT, read, write
from summarize_validation_statistics import components, paired_interval

FASHION = ROOT / "data/fashioniq_dress_val"
OUT = ROOT / "results/query_timing_ab"


def load_gallery():
    manifest_path = FASHION / "manifest.json"
    manifest = read(manifest_path)
    cache = torch.load(ROOT / "cache/fashioniq_dress_val_vitl14.pt", map_location="cpu", weights_only=True)
    assert cache["manifest"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert manifest["ids"] == cache["ids"] and len(set(cache["ids"])) == 3817
    source = read(FASHION / "cap.dress.val.json")
    rows = [source[i] for i in manifest["query_indices"]]
    assert len(rows) == 2017 and all(r["candidate"] != r["target"] for r in rows)
    texts = [" and ".join(c.strip().rstrip(" .,!?:;").strip() for c in r["captions"]) for r in rows]
    return manifest, rows, texts, F.normalize(cache["raw"].float(), dim=-1)


def target_ranks(query, gallery, refs, targets):
    ranks = []
    for start in range(0, len(query), 128):
        scores = (query[start:start + 128] @ gallery.T).cpu().numpy()
        assert np.isfinite(scores).all()
        end = start + len(scores)
        scores[np.arange(len(scores)), refs[start:end]] = -np.inf
        order = np.argsort(-scores, axis=1, kind="stable")
        ranks.extend((1 + np.argmax(order == targets[start:end, None], axis=1)).tolist())
    return ranks


def summarize(all_ranks, rows, qids, seeds):
    groups = components([dict(reference_img_id=r["candidate"], gt_img_ids=[r["target"]]) for r in rows], "fashion")
    stats = {}
    for k in (1, 10, 50):
        hit = {m: (np.array([all_ranks[str(s)][m] for s in seeds]) <= k) for m in ("A", "B")}
        differences = hit["B"].astype(int) - hit["A"].astype(int)
        stats[str(k)] = dict(A=hit["A"].sum(axis=1).tolist(), B=hit["B"].sum(axis=1).tolist(),
                             interval=paired_interval(differences.mean(axis=0), groups))
    write(OUT / "fashion_ranks.json", dict(query_indices=qids, ranks=all_ranks))
    write(OUT / "fashion_summary.json", dict(seeds=list(seeds), n=len(qids), metrics=stats))
    lines = ["# 把同一组压缩模块移到真实商品图库", "",
             "直接使用在第一批合成场景学到的参数，在 FashionIQ 连衣裙验证集的 2,017 条原始查询上检索 3,817 件商品。每题采用两条原始描述合成的整句，排除参考商品，按指定商品编号计分。本数据集此前用过，本次迁移没有使用商品标签来拟合参数。", "",
             "|指标|A 各种子命中数|B 各种子命中数|B 减 A 的平均差（百分点）|配对 95% 区间|",
             "|---|---|---|---:|---|"]
    for k, entry in stats.items():
        interval = entry["interval"]
        lo, hi = interval["paired_cluster_bootstrap_95_percentile_interval"]
        count_a = "、".join(map(str, entry["A"]))
        count_b = "、".join(map(str, entry["B"]))
        lines.append(f"|前{k}|{count_a}|{count_b}|{interval['difference_percentage_points']:+.2f}|[{lo:+.2f}, {hi:+.2f}]|")
    lines += ["", "先在每题上平均各训练种子的差，再按共享参考或目标商品的连通组配对重采样。区间描述查询组抽样波动。两个版本都只使用一个 768 维商品向量做全库匹配，无候选复核。", "",
              "[合成场景对照](实验结果.md) · [逐题商品名次](fashion_ranks.json)"]
    (OUT / "真实商品迁移.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


@torch.inference_mode()
def transfer():
    from query_timing_ab import FrozenFeatures, Head

    seeds = (0, 1, 2)
    manifest, rows, texts, gallery = load_gallery()
    loc = {n: j for j, n in enumerate(manifest["ids"])}
    refs = np.array([loc[r["candidate"]] for r in rows])
    targets = np.array([loc[r["target"]] for r in rows])
    unique, inverse = np.unique(refs, return_inverse=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = FrozenFeatures(device=device)
    paths = [FASHION / "images" / (manifest["ids"][j] + ".jpg") for j in unique]
    global_ref, patches = extractor.images(paths, batch_size=12)
    assert patches.shape == (len(paths), 16, 768)
    texts = extractor.texts(texts, batch_size=32)
    del extractor
    ref_cosines = F.cosine_similarity(global_ref, gallery[unique])
    min_cosine = float(ref_cosines.min())
    assert min_cosine > 0.999, min_cosine
    print("Checked", len(paths), "reference encodings; minimum cosine", min_cosine, flush=True)
    gallery = gallery.to(device)
    query_input = (global_ref[inverse].to(device), patches[inverse].to(device), texts.to(device))
    weights = torch.load(OUT / "heads.pt", weights_only=True, map_location="cpu")
    ranks = {}
    for seed in seeds:
        ranks[str(seed)] = {}
        for arm in ("A", "B"):
            head = Head().to(device).eval()
            head.load_state_dict(weights[str(seed)][arm])
            query = torch.cat([head(*(x[start:start + 128] for x in query_input), arm)
                               for start in range(0, len(rows), 128)])
            assert query.shape == (len(rows), 768) and torch.isfinite(query).all()
            ranks[str(seed)][arm] = target_ranks(query, gallery, refs, targets)
    summarize(ranks, rows, manifest["query_indices"], seeds)
    write(OUT / "fashion_run.json", dict(
        checkpoint_sha256=hashlib.sha256((OUT / "heads.pt").read_bytes()).hexdigest(),
        gallery_sha256=hashlib.sha256((FASHION / "manifest.json").read_bytes()).hexdigest(),
        refs=len(unique), min_gallery_reference_cosine=min_cosine, gallery_size=len(loc)))


if __name__ == "__main__":
    transfer()
