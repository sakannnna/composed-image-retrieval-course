"""Assemble read-only frozen MA-CIR vectors in official order on CPU. No model or answer labels."""
import torch
import torch.nn.functional as F
from prepare import HERE,OLD,RESULTS,read,sha,save

torch.set_num_threads(2)
D=HERE/'macir'
load=lambda p:torch.load(p,map_location='cpu',weights_only=True)
def main():
    ids=read(D/'ids.json')
    qs=read(D/'queries.json')
    assert [q['i'] for q in qs]==list(range(1913))
    dev=RESULTS/'development'
    held=RESULTS/'固定验证_20261118/baselines/macir_heldout'
    src=OLD/'cache'/read(dev/'run.json')['cache_key']/'features.pt'
    photos=load(src)
    assert photos['names']==ids
    raw=photos['features'].float()
    assert raw.shape==(2298,768) and torch.isfinite(raw).all()
    used=[src]
    bank={};texts={};count=0
    checks=[]
    ix={name:i for i,name in enumerate(ids)}
    for folder in [dev,held]:
        path=folder/'query_features.pt'
        old=load(path)
        used.append(path)
        rows=read(folder/'lincir_rankings.json')
        assert old['query_ids']==[r['query_id'] for r in rows]
        features=old['features']
        for j,i in enumerate(old['query_ids']):
            q=qs[i];row=rows[j]
            assert i not in bank and row['reference_image']==q['a'] and row['relative_caption']==q['text']
            bank[i]=features['lincir'][j].float()
            if 'text_only' in features:
                t=features['text_only'][j].float().clone()
                assert abs(float(t.norm())-1)<1e-5 and torch.isfinite(t).all()
                if q['text'] in texts:assert float(t@texts[q['text']])>.9999
                texts[q['text']]=t
                count+=1
        # Validate the original LinCIR top-1 similarity for every query. Target ranks are ignored.
        old_top=torch.tensor([ix[r['top100'][0]['image']] for r in rows])
        old_scores=torch.tensor([r['top100'][0]['score'] for r in rows])
        sims=features['lincir'].float()@F.normalize(raw,dim=-1).T
        sims[torch.arange(len(rows)),[ix[r['reference_image']] for r in rows]]=-torch.inf
        actual=sims[torch.arange(len(rows)),old_top]
        gap=float((old_scores-actual).abs().max())
        max_regret=float((sims.max(1).values-actual).max())
        print(folder.name,'max score error',gap,'max regret',max_regret,flush=True)
        assert gap<.0001 and max_regret<.0001
        checks.append(dict(subset=folder.name,n=len(rows),max_score_error=gap,max_regret=max_regret))
    lin=torch.stack([bank[i] for i in range(len(qs))])
    assert lin.shape==(1913,768) and torch.isfinite(lin).all()
    assert (lin.norm(dim=1)-1).abs().max()<1e-5
    assert len(texts)>0
    info=dict(images=len(ids),queries=len(qs),cached_text_rows=count,cached_unique_texts=len(texts),
              covered_text_rows=sum(q['text'] in texts for q in qs),
              missing_unique_texts=len({q['text'] for q in qs}-set(texts)),checks=checks,
              sources={p.relative_to(OLD).as_posix():sha(p) for p in used})
    out=D/'reused.pt'
    if out.is_file():
        x=load(out)
        assert torch.equal(x['raw'],raw) and torch.equal(x['lin'],lin) and x['text'].keys()==texts.keys()
        assert all(torch.equal(x['text'][k],t) for k,t in texts.items())
    else:
        tmp=out.with_suffix('.tmp')
        torch.save(dict(raw=raw,lin=lin,text=texts),tmp)
        tmp.replace(out)
    info['reused_sha256']=sha(out)
    save(D/'reuse.json',info)
    print(info,flush=True)
if __name__=='__main__':main()
