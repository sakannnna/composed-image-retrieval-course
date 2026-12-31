"""Trace the keep-position task through local or pooled states with identical test folds."""
import numpy as np

from trace_spatial_layers import CACHE, OUT, decoded, digest, pair_metrics, probe, read, save


def main():
    tasks = read(OUT/"tasks.json")
    initial = read(OUT/"per_pair.json")
    manifest = read(OUT/"trace_manifest.json")
    assert digest(CACHE) == manifest["cache_sha256"] and digest(OUT/"tasks.json") == manifest["tasks"]
    results = {}
    with np.load(CACHE,allow_pickle=False) as signals:
        for axis,rows in tasks.items():
            names = {name:(i,j) for i,row in enumerate(rows) for j,name in enumerate(row["gallery"])}
            fold = np.array([r["fold"] for r in rows])
            for held_out in set(fold):
                def subjects(train):
                    return {r[k] for r in rows if (r["fold"] != held_out) == train for k in ("subject","source_subject")}
                assert subjects(True).isdisjoint(subjects(False))
            gallery = {k:probe(signals[f"{axis}/{v}"],fold) for k,v in
                       (("entire","image_vector"),("local","patch_24"))}
            lookup = [[names[n] for n in r["preserve_refs"]] for r in rows]
            assert all(fold[i] == fold[t] for i,twins in enumerate(lookup) for t,_ in twins)
            src = {"composed":np.array(initial[axis]["preserve"]["query_readout"])}
            for kind,g in gallery.items():
                src[kind] = np.array([[g[t,j] for t,j in twins] for twins in lookup])
            pairs = {}
            for source,s in src.items():
                for candidate,g in gallery.items():
                    scores = s[:,:,None]*g[:,None,:]
                    delta = scores[:,:,0]-scores[:,:,1]
                    swapped = scores[:,:,::-1]
                    assert np.array_equal(delta,swapped[:,:,1]-swapped[:,:,0])
                    pairs[source+"_"+candidate] = pair_metrics(delta)
                    if (source,candidate) == ("composed","entire"):
                        np.testing.assert_allclose(delta,initial[axis]["preserve"]["new_scores"],atol=1e-13)
            anchors = np.array([r["anchor"] for r in rows])
            transfer = {}
            for key in ("image_vector","patch_24"):
                g = probe(signals[f"{axis}/{key}"],fold,held_out_anchor=anchors)
                union = np.array([[g[t,j] for t,j in twins] for twins in lookup])
                assert all(anchors[t] == anchors[i] for i,twins in enumerate(lookup) for t,_ in twins)
                d = union * (g[:,0]-g[:,1])[:,None]
                transfer[key] = {"total":pair_metrics(d),
                                 "by_anchor":{a:pair_metrics(d[anchors==a]) for a in sorted(set(anchors))}}
            results[axis] = {"source_position":{k:decoded(s) for k,s in src.items()},"both_query_ranks":pairs,
                             "hold_out_furniture_and_object":transfer}
            print(axis, {k:v["both"] for k,v in pairs.items()},
                  "new furniture", {k:v["total"]["both"] for k,v in transfer.items()}, flush=True)
    save(OUT/"local_routes.json",{"protocol_sha256":digest(OUT/"local_route_protocol.json"),"axes":results})


if __name__ == "__main__":
    main()
