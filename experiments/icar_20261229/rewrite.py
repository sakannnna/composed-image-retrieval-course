"""Optional end-to-end wording stress test. Run build before accessing evaluation labels."""
from base import *
from score import meanby
from language import parse
import live
from adapt import adapted
import signals
from unittest.mock import patch
W=O/'rewrite'
def items():
    q=read(ROOT/'challenge/rewrites.json')
    assert [r['i'] for r in q]==[1+24*g+3*(g%8)+s for g in range(50) for s in range(3)]
    ps=read(W/'requests.json')
    assert [r['text'] for r in q]==[r['text'] for r in ps]
    return q,ps
def extract():
    q,ps=items()
    original=read(S/'scenes/whatsup/queries.json')
    ids=read(S/'scenes/whatsup/ids.json')
    refs=[ids.index(original[r['i']-1]['a']) for r in q]
    texts=[r['text'] for r in q]
    emb=signals.lookup()
    allp=[r[ver] for ver in ['rule','hybrid'] for r in ps]
    d,new=live.retrieve(ids,refs,texts,emb,allp)
    print('unseen',len(new),flush=True)
    qa,counts=live.update_qa(dict(d,j=d['j'].repeat(2,1)),allp)
    save(C/'rewrites.pt',dict(d=d,extra={w:emb[w] for w in new},qa=qa,stats=counts,requests=sha(W/'requests.json')))
    print(counts,flush=True)
def run():
    q,ps=items();bank=load(C/'rewrites.pt')
    assert bank['requests']==sha(W/'requests.json')
    d=bank['d'];emb=signals.lookup();emb.update(bank['extra']);cfg=read(O/'lock.json')
    output={}
    for version in ['rule','hybrid']:
        parsed=[r[version] for r in ps]
        # Explicitly bind each parsed request to its unique row, including duplicate strings.
        sub=dict(d,texts=list(range(len(q))))
        with patch.object(signals,'parse',lambda i:parsed[i]):
            for seed in SEEDS:
                res=live.scores(sub,parsed,emb,bank['qa'],cfg,seed)
                for k,v in res.items():
                    key=k if k in ('base','direct') else version+'_'+k
                    if (key,seed) in output:
                        prev=output[key,seed]
                        print(key,seed,'max float error',float((prev-v).abs().max()))
                        assert torch.allclose(prev,v,atol=2e-6,rtol=1e-6)
                        assert torch.equal(prev.argsort(stable=True),v.argsort(stable=True))
                        continue
                    output[key,seed]=v
    save(W/'scores.pt',dict(j=d['j'],ref=d['ref'],ids=d['ids'],scores=output,stats=bank['stats']))
def evaluate():
    q,ps=items();old=data('whatsup');pred=load(W/'scores.pt')
    assert old['ids']==pred['ids']
    ids=pred['ids'];js=pred['j'].tolist();rows0=[old['rows'][r['i']-1] for r in q]
    assert [ids[j] for j in pred['ref']]==[r['a'] for r in rows0]
    gold=[ids.index(r['target']) for r in rows0]
    y=torch.tensor([j.index(t) if t in j else -1 for j,t in zip(js,gold)])
    pairs=[]
    for i in range(0,len(q),3):
        j=i+2
        assert rows0[i]['kind']=='object' and rows0[j]['kind']=='both' and rows0[i]['a']==rows0[j]['a']
        pairs.append(dict(i=i,j=j,group=rows0[i]['group'],slots=[js[r].index(gold[t]) if gold[t] in js[r] else -1 for r,t in [(i,i),(i,j),(j,j),(j,i)]]))
    save(W/'pairs.json',pairs)
    audit=[]
    for ver in ['rule','llm','hybrid']:
        for r,z0 in zip(rows0,ps):
            orig=parse(r['text']);x=z0[ver] or {}
            mask=x.get('mode')=='scene' and set(x.get('change',[]))==set(orig['change'])
            audit.append(dict(version=ver,i=r['i'],kind=r['kind'],scene=int(x.get('mode')=='scene'),mask=int(mask),
             exact=int(mask and x['subject']==orig['subject'] and x['relation']==orig['relation'])))
    save(W/'parse.csv',audit)
    metrics=[]
    for (method,seed),score in pred['scores'].items():
        rank0=rank(score,y);g=list(detail(pairs,score,y))
        metrics.append(dict(method=method,seed=seed,hits1=int((rank0<=1).sum()),hits5=int((rank0<=5).sum()),
                          hits20=int((y>=0).sum()),**summary(g)))
    save(W/'seeds.csv',metrics);save(W/'means.csv',meanby(metrics,['method']))
    print(meanby(metrics,['method']))
if __name__=='__main__':
    if '--extract' in sys.argv:extract()
    run();evaluate()

