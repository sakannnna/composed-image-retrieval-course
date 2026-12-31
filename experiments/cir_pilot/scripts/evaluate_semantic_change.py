"""Fixed semantic change, within-family out-of-fold calibration, and original-pool controls."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from prepare_semantic_change import OUT, RESULTS, SOURCES
from score_directional_change import read, save
from summarize_validation_statistics import paired_interval


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def semantic_features(split, sources, qids, candidates):
    ix_file = OUT / ("embeddings_index.json" if split=="dev" else f"embeddings_{split}_index.json")
    im_file = OUT / ("embeddings.npz" if split=="dev" else f"embeddings_{split}.npz")
    ix=read(ix_file)
    assert list(map(str,ix["query_ids"]))==list(map(str,qids))
    assert np.array_equal(np.asarray(ix["candidates"]),np.asarray(candidates))
    text_file=OUT/f"text_{split}.npz"
    with np.load(text_file,allow_pickle=False) as a:
        tf={str(name):np.array(e,dtype=np.float32) for name,e in zip(a["prompts"],a["features"])}
    assert set(tf)==set(read(OUT/f"text_prompts_{split}.json"))
    terms=np.zeros((len(qids),len(next(iter(tf.values())))),np.float32)
    role_count=np.zeros(len(qids),int)
    for i,qid in enumerate(qids):
        r=sources[str(qid)]
        for role,sign in (("old",-1),("new",1)):
            if r[role]:
                terms[i]+=sign*tf[r[role]]
                role_count[i]+=1
    terms=terms/np.maximum(role_count[:,None],1).astype(np.float32)
    with np.load(im_file,allow_pickle=False) as im:
        def similarity(key):
            em=im[key].astype(np.float32)
            assert em.shape==(*np.shape(candidates),terms.shape[1])
            assert np.max(np.abs(np.linalg.norm(em,axis=-1)-1))<0.004
            return np.einsum("ij,ikj->ik",terms,em,dtype=np.float32).astype(np.float64)
        global_score=10*(similarity("full_candidate")-similarity("full_ref"))
        after=10*similarity("local_candidate")
        local_score=after-10*similarity("local_ref")
    return global_score,local_score,after,role_count


def inputs(split):
    rows=read(SOURCES[split]);qids=[r["query_id"] for r in rows]
    candidates=[[c["image"] for c in r["top100"][:10]] for r in rows]
    old=RESULTS/"答辩补充_20261123"/f"原前十各方法分数_{split}.npz"
    with np.load(old,allow_pickle=False) as a:
        assert list(a["query_ids"])==qids and a["candidates"].tolist()==candidates
        base=a["scores"][:,:,list(a["methods"]).index("combined")]
    previous=read(RESULTS/"变化定位_20261123"/f"edge_{split}.json")["rows"]
    by_id={str(r["qid"]):r for r in read(OUT/f"parsed_{split}.json")}
    glob,local,after,coverage=semantic_features(split,by_id,qids,candidates)
    target=np.array([pool.index(r["target_image"]) if r["target_image"] in pool else -1 for r,pool in zip(rows,candidates)])
    tail=np.array([r["target_rank"] for r in rows])
    families=np.array([r["family"] for r in previous])
    assert qids==[r["qid"] for r in previous]
    assert np.array_equal(ranks(base,target,tail),[r["ranks"]["edge"] for r in previous])
    return {"qids":qids,"target":target,"tail":tail,"base":base,
            "X":np.stack([glob,local],axis=-1),"after":after,"coverage":coverage,
            "families":families,"operations":np.array([by_id[str(q)]["operation"] for q in qids])}


def fit(base,x,target):
    # Small convex problem: fixed original scores + two learned change scores.
    weights=np.zeros(2)
    def objective(w):
        s=base+x@w
        s=s-s.max(axis=1,keepdims=True)
        exp=np.exp(s); z=exp.sum(axis=1)
        loss=float((np.log(z)-s[np.arange(len(s)),target]).mean()+0.025*w@w)
        grad=(np.einsum("ij,ijk->ik",exp/z[:,None],x)-x[np.arange(len(s)),target]).mean(axis=0)+0.05*w
        return loss,grad
    for _ in range(2000):
        loss,g=objective(weights)
        if np.max(abs(weights-np.clip(weights-g,0,4)))<1.e-7:
            return weights
        step=1.
        for _ in range(30):
            proposed=np.clip(weights-step*g,0,4)
            if objective(proposed)[0]<=loss+0.0001*g@(proposed-weights)+1e-14:
                break
            step/=2
        weights=proposed
    raise RuntimeError("Two-weight calibration did not converge")


def ranks(score,target,tail):
    order=np.argsort(-score,axis=1,kind="stable")
    placed=(order==target[:,None]).argmax(axis=1)+1
    return np.where(target>=0,placed,tail)


def collect(data,weight,split):
    x,b,target=data["X"],data["base"],data["target"]
    learned=b+x@weight
    folds=[]
    if split=="dev":
        families=np.unique(data["families"]); rng=np.random.default_rng(20261123)
        for group in np.array_split(rng.permutation(families),5):
            test=np.isin(data["families"],group)
            train=~test & (data["coverage"]>0) & (target>=0)
            w=fit(b[train],x[train],target[train])
            learned[test]=b[test]+x[test]@w
            folds.append({"families":group.tolist(),"weights":w.tolist()})
    arms={"base":b,"local":b+x[:,:,1],"global":b+x[:,:,0],
          "reverse":b-x[:,:,1],"after":b+data["after"],"trained":learned}
    ranking={method:ranks(scores,target,data["tail"]) for method,scores in arms.items()}
    summary={}
    for group,active in (("all",np.ones(len(target),bool)),("covered",data["coverage"]>0),
                         *((op,(data["coverage"]>0)&(data["operations"]==op)) for op in ("add","remove","replace"))):
        summary[group]={"n":int(active.sum()),"methods":{}}
        for m,r in ranking.items():
            d=(r[active]==1).astype(int)-(ranking["base"][active]==1).astype(int)
            summary[group]["methods"][m]={"r1":int((r[active]==1).sum()),"r5":int((r[active]<=5).sum()),
                "r10":int((r[active]<=10).sum()),"gain":int((d>0).sum()),"loss":int((d<0).sum()),
                "paired_vs_base":paired_interval(d,data["families"][active])}
    summary["local_vs_global_R1"]=paired_interval((ranking["local"]==1).astype(int)-(ranking["global"]==1).astype(int),data["families"])
    summary["local_vs_after_R1"]=paired_interval((ranking["local"]==1).astype(int)-(ranking["after"]==1).astype(int),data["families"])
    save(OUT/f"score_{split}.json",{"summary":summary,"folds":folds,"query_ids":data["qids"],"ranks":{m:r.tolist() for m,r in ranking.items()}})
    print(split,summary["covered"]["n"],{m:s["r1"] for m,s in summary["all"]["methods"].items()},flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("split",choices=("dev","holdout"))
    split=parser.parse_args().split
    data=inputs(split)
    dest=OUT/"dev_calibration.json"
    if split=="dev":
        keep=(data["coverage"]>0)&(data["target"]>=0)
        w=fit(data["base"][keep],data["X"][keep],data["target"][keep])
        result={"weights_global_local":w.tolist(),"training_queries":int(keep.sum()),"n_families":len(np.unique(data["families"][keep])),
                "plan_sha256":file_sha(OUT/"semantics_plan.json"),"method":"Full development fit for transfer. Development learned predictions use 5-fold out-of-family fits."}
        save(dest,result)
    else:
        cfg=read(dest);assert cfg["plan_sha256"]==file_sha(OUT/"semantics_plan.json")
        w=np.array(cfg["weights_global_local"])
    collect(data,w,split)


if __name__=="__main__":
    main()
