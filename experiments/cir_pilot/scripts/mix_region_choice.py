"""One secondary calibration: can the whole new signal supplement the old window?"""
import argparse

import numpy as np

from evaluate_semantic_change import ranks
from region_choice import CONTEXT_WEIGHT, OUT, PREVIOUS, SPLITS, digest, freeze
from score_directional_change import read, save
from summarize_validation_statistics import paired_interval


def fit_fraction(pixel, change, target):
    """Minimize the mean ten-candidate negative log likelihood on a closed interval."""
    def derivative(t):
        score = pixel + t * change
        prob = np.exp(score - score.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        return np.mean(np.sum(prob * change, axis=1) - change[np.arange(len(target)), target])
    if derivative(0.) >= 0.:
        return 0.
    if derivative(1.) <= 0.:
        return 1.
    low, high = 0., 1.
    for _ in range(55):
        mid = (low + high) / 2.
        if derivative(mid) < 0.:
            low = mid
        else:
            high = mid
    return (low + high) / 2.


def learn():
    plan = {"parent_sha256": freeze(), "status": "Secondary exploratory control specified after observing the new FISD and development primary counts. MA holdout in earlier work had already been studied.",
            "model": "One scalar t in [0,1]. Score = pixel + t*(noun-plus-outside minus pixel). Optimize ten-candidate cross-entropy on parsed development queries whose annotated target is in the pool; no penalty or rounding.",
            "splits": "Existing five family folds. For each fold both original global/local weights and t see training families only. Fit t once on all eligible development queries with original full-development weights for both MA holdout and FISD. Report regardless of sign."}
    path = OUT / "mixture_protocol.json"
    if path.exists():
        assert read(path) == plan
    else:
        save(path, plan)
    with np.load(OUT / "scores_dev.npz") as s, np.load(OUT / "regions_dev.npz") as f:
        target = s["target_index"]
        keep = f["covered"] & (target >= 0)
        family = s["families"]
        pixel_local = s["pixel_local_delta"]
        difference = np.where(f["choice_noun"] == 0, 0., f["local_noun"] - pixel_local)
        scene = np.where(f["covered"][:, None], CONTEXT_WEIGHT * (f["outside_cos"] - 1.), 0.)
        def train(mask, weights):
            wg, wl = weights
            pixel = s["base"] + wg * s["global_delta"] + wl * pixel_local
            change = wl * difference + scene
            return fit_fraction(pixel[mask], change[mask], target[mask])
        w = read(PREVIOUS / "dev_calibration.json")["weights_global_local"]
        fraction = train(keep, w)
        folds = []
        for fold in read(PREVIOUS / "score_dev.json")["folds"]:
            test = np.isin(family, fold["families"])
            train_rows = keep & ~test
            folds.append({"families": fold["families"], "n_train": int(train_rows.sum()),
                          "fraction": train(train_rows, fold["weights"])})
    config = {"protocol_sha256": digest(path), "development_scores_sha256": digest(OUT / "scores_dev.npz"),
              "n_train": int(keep.sum()), "fraction": fraction, "folds": folds}
    save(OUT / "mixture_fit.json", config)
    print("development mixture fraction", fraction, "train", int(keep.sum()), "folds", [f["fraction"] for f in folds])


def evaluate(split):
    cfg = read(OUT / "mixture_fit.json")
    assert cfg["protocol_sha256"] == digest(OUT / "mixture_protocol.json")
    with np.load(OUT / f"scores_{split}.npz") as s:
        family = s["families"]
        t = np.full((len(family), 1), cfg["fraction"])
        if split == "dev":
            seen = np.zeros(len(t), int)
            for fold in cfg["folds"]:
                mask = np.isin(family, fold["families"])
                t[mask] = fold["fraction"]
                seen += mask
            assert (seen == 1).all()
        pixel, outside = s["score_pixel"], s["score_outside"]
        mix = np.where(t == 1., outside, pixel + t * (outside - pixel))
        target = s["target_index"]
        value = mix[np.arange(len(t)), target] - mix[np.arange(len(t)), 1-target] if split == "fisd" else ranks(mix, target, s["metric_pixel"])
        if split == "fisd":
            correct = value > 0.
            old = s["metric_pixel"] > 0.
            stats = {"strict": int(correct.sum()), "ties": int((value == 0).sum())}
        else:
            correct = value == 1
            old = s["metric_pixel"] == 1
            stats = {f"r{k}": int((value <= k).sum()) for k in (1, 5, 10)}
        d = correct.astype(int) - old.astype(int)
        result = {**stats, "n": len(t), "gains": int((d > 0).sum()), "losses": int((d < 0).sum()),
                  "paired_vs_pixel": paired_interval(d, family), "qids": s["qids"].tolist(), "metric": value.tolist(),
                  "config_sha256": digest(OUT / "mixture_fit.json")}
    save(OUT / f"mixture_{split}.json", result)
    print(split, stats, "gains/losses", result["gains"], result["losses"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("fit", *SPLITS))
    selection = parser.parse_args().action
    if selection == "fit":
        learn()
    else:
        evaluate(selection)
