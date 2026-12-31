"""Diagnostic only. Includes true operation masks / metadata inaccessible to inference."""
from base import *
def probes(d):
    a=load(C/'wu.pt');assert d['ids']==a['ids']
    return torch.stack([z((h@h.T)[indices(d)[:,None],d['j']]) for h in a['h']],-1)
def oracle():
    d=data('whatsup');pairs=[p for p in wu_pairs(d) if p['pair']=='object_both']
    state=read(D/'manifest.json')['images'];fields=['subject','relation','anchor']
    table=torch.tensor([[sorted({x[k] for x in state.values()}).index(state[n][k]) for k in fields] for n in d['ids']])
    ix={n:i for i,n in enumerate(d['ids'])}
    desired=table[[ix[r['target']] for r in d['rows']]]
    ref=table[indices(d)];cand=table[d['j']]
    want_change=ref!=desired
    assert not want_change[:,2].any()
    sign=1.-2.*want_change[:,None,:].float()
    v=probes(d)
    masks=((ref[:,None,:]!=cand)==want_change[:,None,:]).sum(-1)
    perfect=(desired[:,None,:]==cand).sum(-1)
    assert (perfect.eq(3).sum(-1)==(d['y']>=0)).all()
    extra={'old':0,'old_subject_signed':sign[:,:,0]*d['x'][:,:,12],
           'fields_unconditional':v.mean(-1),'fields_signed':(v*sign).mean(-1),
           'position_signed':v[:,:,1]*sign[:,:,1],
           'exact_change_mask':masks*100.,'exact_goal':perfect*100.}
    out=[];raw={}
    for seed in SEEDS:
        b=base(d['x'],d['s'],seed)
        for name,term in extra.items():
            score=b+term
            rr=rank(score,d['y']);raw[name,seed]=score
            out.append(dict(method=name,seed=seed,hits1=int((rr<=1).sum()),hits5=int((rr<=5).sum()),
                   **summary(list(detail(pairs,score,d['y'])))))
    for key in extra:
        print(key,{k:round(np.mean([r[k] for r in out if r['method']==key]),2) for k in ('hits1','hits5','ok','wrong_i','wrong_j','both1')})
    save(O/'oracle.csv',out);save(O/'oracle_scores.pt',raw)
if __name__=='__main__':oracle()
