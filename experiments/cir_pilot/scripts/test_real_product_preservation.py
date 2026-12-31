"""Frozen real-product transfer of the paired rankers on a previously unused category."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import random
import re

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from pyarrow import parquet
import torch
import torch.nn.functional as F

from broad_edit_probe import ROOT, read, write
from fetch_fashioniq_dress import DEST as DRESS, PARQUET_SHA
from summarize_validation_statistics import components, paired_interval
from train_candidate_ranker import Ranker, make_features, load_tensor, encode_captions, OUT as OLD
from train_paired_preservation import ClauseRanker, OUT as PAIRED


DATA = ROOT / "data/fashioniq_toptee_val"
OUT = ROOT / "results/真实商品多改与漏改_20261126"
ROWS = DATA / "cap.toptee.val.json"
MODEL_NAMES = ("lincir","old","paired","fixed","trained")
SCOPE = re.compile(r"\b(same|unchanged|identical|keep|retains?)\b",re.I)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def prepare():
    archive = DRESS / "archive_val.parquet"
    assert digest(archive)==PARQUET_SHA
    names = read(DATA / "split.toptee.val.json")
    rows = read(ROWS)
    assert len(names)==len(set(names))==5373 and len(rows)==1961
    old_shirt = read(ROOT/"data/fashioniq_shirt_val/manifest.json")
    old_dress = read(DRESS/"manifest.json")
    old_ids=set(old_shirt["ids"]) | set(old_dress["ids"])
    old_hashes=set(old_shirt["image_sha256"].values()) | {x["sha256"] for x in old_dress["photos"].values()}
    folder = DATA / "images"
    folder.mkdir(exist_ok=True)
    hashes={}
    for batch in parquet.ParquetFile(archive).iter_batches(batch_size=128):
        for row in batch.to_pylist():
            if row["category"]!="toptee":
                continue
            n=row["id"]; raw=row["img"]["bytes"]
            assert row["split"]=="val" and n not in hashes and n.isalnum()
            hashes[n]=hashlib.sha256(raw).hexdigest()
            p=folder/(n+".jpg")
            if not p.exists() or digest(p)!=hashes[n]:
                p.write_bytes(raw)
    assert set(hashes)==set(names)
    ids=[n for n in names if n not in old_ids and hashes[n] not in old_hashes]
    allowed=set(ids)
    selected=[i for i,r in enumerate(rows) if r["candidate"] in allowed and r["target"] in allowed]
    assert all(len(rows[i]["captions"])==2 for i in selected)
    rng=random.Random(2026112607)
    random_audit=sorted(rng.sample(selected,48))
    explicit=[i for i in selected if SCOPE.search(" ".join(rows[i]["captions"]))]
    write(OUT/"manifest.json",dict(ids=ids,queries=selected,removed_ids=sorted(set(names)-allowed),
          id_overlap=sorted(set(names)&old_ids),file_overlap=[n for n in names if hashes[n] in old_hashes],
          seed=2026112607,random_audit=random_audit,explicit=explicit,caption_sha256=digest(ROWS),
          archive_sha256=PARQUET_SHA,weights={f.name:digest(f) for f in
          (OLD/"mlp_41.pt",PAIRED/"paired_41.pt",PAIRED/"clauses_41.pt")}))
    print(len(ids),len(selected),len(random_audit),len(explicit),flush=True)


def features():
    from train_synthetic_transfer import encode_photos
    m=read(OUT/"manifest.json")
    x=encode_photos([DATA/"images"/(n+".jpg") for n in m["ids"]])
    torch.save(dict(ids=m["ids"],raw=x),OUT/"gallery.pt")


def request_fields(captions):
    a,b=captions
    def solely_keep(s):
        return bool(SCOPE.search(s)) and not re.search(r"\b(and|but|different|more|less)\b",s,re.I)
    if solely_keep(b):
        return a,b,True
    if solely_keep(a):
        return b,a,True
    return a,b,False


@torch.no_grad()
def rank():
    from train_lincir_adapter import Retriever
    m=read(OUT/"manifest.json")
    g=load_tensor(OUT/"gallery.pt"); ids=m["ids"]; assert ids==g["ids"]
    raw=g["raw"]; lookup={n:i for i,n in enumerate(ids)}
    rows=read(ROWS); qs=[rows[i] for i in m["queries"]]
    refidx=[lookup[r["candidate"]] for r in qs]
    targetidx=[lookup[r["target"]] for r in qs]
    texts=[" ".join(r["captions"]) for r in qs]
    parsed=[request_fields(r["captions"]) for r in qs]
    snippets=sorted(set(texts)|{"a photo of "+s for a,b,k in parsed for s in (a,b)})
    embeddings=dict(zip(snippets,encode_captions(snippets)))
    lin=Retriever()
    vectors=[]
    for i in range(0,len(qs),24):
        x,eos=lin.prefix(raw[refidx[i:i+24]],texts[i:i+24])
        vectors.append(lin.predict(x,eos).cpu())
    q=torch.cat(vectors)
    sim=q @ F.normalize(raw,dim=-1).T
    sim[torch.arange(len(qs)),refidx]=-torch.inf
    full=sim.argsort(dim=1,descending=True,stable=True)
    orig_rank=(full==torch.tensor(targetidx)[:,None]).long().argmax(1)+1
    shortlist=full[:,:10]
    old,paired=Ranker("mlp"),Ranker("mlp")
    trained=ClauseRanker()
    for model,folder,name in ((old,OLD,"mlp_41.pt"),(paired,PAIRED,"paired_41.pt"),(trained,PAIRED,"clauses_41.pt")):
        assert digest(folder/name)==m["weights"][name]
        model.load_state_dict(load_tensor(folder/name)); model.eval()
    pairs=torch.tensor(list(combinations(range(10),2)))
    results=[]
    for i in range(0,len(qs),16):
        end=min(i+16,len(qs)); count=end-i
        r=raw[refidx[i:end]].repeat_interleave(len(pairs),dim=0)
        pairraw=raw[shortlist[i:end][:,pairs]].reshape(-1,2,raw.shape[1])
        def repeat(v):
            return v.repeat_interleave(len(pairs),dim=0)
        whole=make_features(dict(lincir=repeat(q[i:end]),text_only=repeat(torch.stack([embeddings[t] for t in texts[i:end]]))),pairraw,r)
        for_scoring=F.normalize(pairraw,dim=-1)
        def match(col):
            v=torch.stack([embeddings["a photo of "+p[col]] for p in parsed[i:end]])
            return (repeat(v)[:,None]*for_scoring).sum(-1)
        keep=repeat(torch.tensor([p[2] for p in parsed[i:end]]))[:,None].expand(-1,2)
        semantic=torch.stack([match(0),torch.where(keep,whole[:,:,2],match(1))],dim=-1)
        relative=(semantic-semantic.mean(1,keepdim=True))/semantic.std(1,keepdim=True,unbiased=False).clamp_min(.02)
        ext=torch.cat((whole,semantic,relative,keep.unsqueeze(-1)),dim=-1)
        orders={"lincir":torch.arange(10).repeat(count,1)}
        for name,s in (("old",old(whole)),("paired",paired(whole)),("fixed",relative.mean(-1)),("trained",trained(ext))):
            assert torch.isfinite(s).all()
            margins=(s[:,0]-s[:,1]).reshape(count,-1)
            wins=torch.zeros(count,10)
            points=(margins.sign()+1)/2
            wins.index_add_(1,pairs[:,0],points)
            wins.index_add_(1,pairs[:,1],1-points)
            orders[name]=wins.argsort(dim=1,descending=True,stable=True)
        for j in range(count):
            k=i+j; top=[ids[u] for u in shortlist[k]]
            results.append(dict(qid=m["queries"][k],reference=qs[k]["candidate"],target=qs[k]["target"],captions=qs[k]["captions"],
                                initial_rank=int(orig_rank[k]),top10=top,
                                order={name:order[j].tolist() for name,order in orders.items()}))
    write(OUT/"rankings.json",results)


def contact_sheets():
    m=read(OUT/"manifest.json")
    qs=read(ROWS)
    ids=sorted(set(m["random_audit"]+m["explicit"]))
    rng=random.Random(27007)
    rows={r["qid"]:r for r in read(OUT/"rankings.json")}
    mapping={}
    for i in ids:
        r=rows[i]
        outputs=sorted({r["top10"][order[0]] for order in r["order"].values()})
        rng.shuffle(outputs)
        mapping[str(i)]=outputs
    write(OUT/"blind_key.json",mapping)
    def picture(name):
        with Image.open(DATA/"images"/(name+".jpg")) as im:
            return ImageOps.contain(im.convert("RGB"),(155,144),Image.Resampling.LANCZOS)
    from textwrap import wrap
    for start in range(0,len(ids),6):
        chunk=ids[start:start+6]
        board=Image.new("RGB",(1155,len(chunk)*200),"white");draw=ImageDraw.Draw(board)
        for j,i in enumerate(chunk):
            y=j*200;r=qs[i]
            line=f"{i}   {r['captions'][0]}  |  {r['captions'][1]}"
            for k,t in enumerate(wrap(line,width=163)): draw.text((4,y+2+13*k),t,fill="black")
            for c,n in enumerate([r["candidate"],r["target"]]+mapping[str(i)]):
                x=c*165;image=picture(n);board.paste(image,(x+(165-image.width)//2,y+34+(144-image.height)//2))
                draw.text((x+72,y+181),["REF","GT","A","B","C","D","E"][c],fill="black")
            draw.line((0,y+199,1154,y+199),fill="grey")
        board.save(OUT/f"blind_{start//6:02}.jpg",quality=92)


def summarize():
    m=read(OUT/"manifest.json")
    rows=read(OUT/"rankings.json")
    criteria=read(OUT/"visual_criteria.json")
    codes=read(OUT/"blind_marks.json")
    key=read(OUT/"blind_key.json")
    official=read(ROWS)
    assert [r["qid"] for r in rows]==m["queries"]
    assert set(key)==set(codes)==set(criteria)==set(map(str,m["random_audit"]+m["explicit"]))
    ids=[r["qid"] for r in rows]
    by_id={r["qid"]:r for r in rows}
    groups=components([dict(reference_img_id=r["reference"],gt_img_ids=[r["target"]]) for r in rows],"fashion")
    grp=dict(zip(ids,groups))
    metric_names=("over","omit","two_omit","one_guard")
    checks={}
    hits={method:[] for method in MODEL_NAMES}
    for r in rows:
        i=r["qid"]; k=str(i)
        assert r["captions"]==official[i]["captions"] and r["reference"]==official[i]["candidate"] and r["target"]==official[i]["target"]
        assert len(set(r["top10"]))==10 and r["reference"] not in r["top10"]
        assert (r["initial_rank"]<=10)==(r["target"] in r["top10"])
        if r["target"] in r["top10"]:
            assert r["top10"].index(r["target"])+1==r["initial_rank"]
        for method in MODEL_NAMES:
            order=r["order"][method]
            assert sorted(order)==list(range(10))
            ranked=[r["top10"][j] for j in order]
            rank=(ranked.index(r["target"])+1) if r["target"] in ranked else r["initial_rank"]
            hits[method].append(rank)
            if k not in key:
                continue
            a=criteria[k]; n=len(a["changes"]); has_guard=bool(a["guard"])
            assert set(key[k])=={r["top10"][v[0]] for v in r["order"].values()}
            assert len(codes[k])==len(key[k]) and all(len(s)==n+has_guard and set(s)<=set("01?") for s in codes[k])
            code=codes[k][key[k].index(ranked[0])]
            omit=("fail" if "0" in code[:n] else "unknown" if "?" in code[:n] else "pass") if n else None
            over={"0":"fail","1":"pass","?":"unknown"}[code[-1]] if has_guard else None
            checks.setdefault(k,{})[method]=dict(choice=ranked[0],code=code,over=over,omit=omit,
                       two_omit=omit if n==2 else None,one_guard=over if n==1 else None)
    def diff(delta, qids):
        a=np.asarray(delta,int)
        return dict(n=len(a),more=int((a>0).sum()),less=int((a<0).sum()),
                    **paired_interval(a,[grp[i] for i in qids]))
    counts={method:{str(j):int((np.asarray(v)<=j).sum()) for j in (1,5,10)} for method,v in hits.items()}
    summary=dict(gallery=len(m["ids"]),queries=len(ids),recall_counts=counts,rank_deltas={},audit={},audit_deltas={})
    cohorts={"random":m["random_audit"],"explicit":m["explicit"]}
    for title,qids in cohorts.items():
        summary["audit"][title]={name:{met:dict(Counter(checks[str(i)][name][met] for i in qids
            if checks[str(i)][name][met] is not None)) for met in metric_names} for name in MODEL_NAMES}
    summary["all_methods_judgable"]={}
    for metric in metric_names:
        common=[i for i in m["random_audit"] if all(checks[str(i)][name][metric] in ("pass","fail") for name in MODEL_NAMES)]
        summary["all_methods_judgable"][metric]=dict(qids=common,failures={
            name:sum(checks[str(i)][name][metric]=="fail" for i in common) for name in MODEL_NAMES})
    hashes={n:digest(DATA/"images"/(n+".jpg")) for n in m["ids"]}
    same_photo={r["qid"] for r in rows if hashes[r["reference"]]==hashes[r["target"]]}
    summary["within_gallery_duplicates"]=dict(distinct_file_hashes=len(set(hashes.values())),
        identical_reference_and_target=sorted(same_photo),r1_excluding_identical={
            name:sum(h==1 and i not in same_photo for i,h in zip(ids,hits[name])) for name in MODEL_NAMES})
    for primary,base in (("trained","fixed"),("trained","lincir"),("trained","old"),("paired","old"),("paired","lincir")):
        name=primary+" minus "+base
        summary["rank_deltas"][name]=diff((np.asarray(hits[primary])==1).astype(int)-(np.asarray(hits[base])==1),ids)
        sub={}
        for met in metric_names:
            common=[i for i in cohorts["random"] if all(checks[str(i)][model][met] in ("pass","fail") for model in (primary,base))]
            sub[met]=diff([int(checks[str(i)][primary][met]=="fail")-int(checks[str(i)][base][met]=="fail") for i in common],common)
        summary["audit_deltas"][name]=sub
    summary["explicit_independent_sources"]=len({grp[i] for i in m["explicit"]})
    summary["clause_keep_branches"]=sum(request_fields(by_id[i]["captions"])[2] for i in ids)
    write(OUT/"visual_outcomes.json",checks)
    write(OUT/"summary.json",summary)
    print(counts)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["prepare","features","rank","sheets","summarize"])
    stage=parser.parse_args().stage
    torch.set_num_threads(3)
    OUT.mkdir(parents=True,exist_ok=True)
    {"prepare":prepare,"features":features,"rank":rank,"sheets":contact_sheets,"summarize":summarize}[stage]()
