"""Evaluation boundary: labels and photos' true attributes are joined only here."""
from base import *
from pairs import allpairs
from language import parse

def fetch(name):
    rec=read(O/'predictions.json');assert rec['lock']==sha(O/'lock.json')
    p=O/f'scores/{name}.pt'
    assert sha(p)==rec['records'][name]['output']
    pred=load(p);d=data(name)
    assert pred['ids']==d['ids'] and torch.equal(pred['j'],d['j']) and torch.equal(pred['ref'],indices(d))
    assert SEEDS==pred['seeds']
    return d,pred['scores']
def meanby(records,keys):
    g=defaultdict(list)
    for r in records:g[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,k)) | {m:round(float(np.mean([r[m] for r in rs])),7) for m in rs[0] if m not in [*keys,'seed']} for k,rs in g.items()]
def wu_state(d):
    state=read(D/'manifest.json')['images'];fields=['subject','relation','anchor']
    arr=np.array([[state[n][f] for f in fields] for n in d['ids']])
    ref=arr[indices(d).numpy()];ix={n:i for i,n in enumerate(d['ids'])}
    gold=arr[[ix[r['target']] for r in d['rows']]]
    ps=[parse(r['text']) for r in d['rows']]
    check=[]
    for i,p in enumerate(ps):
        inferred=[p['subject'] or ref[i,0],p['relation'] or ref[i,1],ref[i,2]]
        check.append(dict(i=i,mode=p['mode'],subject=p['subject'],relation=p['relation'],
          object_literal=int(inferred[0]==gold[i,0]),object_ok=int(inferred[0] in (gold[i,0],{'glasses':'eyeglasses','glass':'drinking glass','remote':'remote control','wineglass':'wine glass'}.get(gold[i,0],gold[i,0].replace('-',' ')))),position_ok=int(inferred[1]==gold[i,1]),
          mask_ok=int([x in p['change'] for x in ['subject','position','anchor']]==(gold[i]!=ref[i]).tolist())))
    save(O/'parsed_audit.csv',check)
    return arr,ref,gold
def error_flags(state,top):
    arr,r,g=state;c=arr[top];changed=r!=g
    flags=dict(extra=((~changed)&(c!=r)).any(-1),miss=(changed&(c==r)).any(-1),
           wrong_value=(changed&(c!=r)&(c!=g)).any(-1),wrong_anchor=(c[:,2]!=r[:,2]),
           wrong_object=(c[:,0]!=g[:,0]),wrong_position=(c[:,1]!=g[:,1]))
    assert np.array_equal(flags['extra']|flags['miss']|flags['wrong_value'],(c!=g).any(-1))
    return flags
def common_test(d,scores,pp,filename='common'):
    out=[];j=d['j'].tolist()
    for p in pp:
        if p['pair']!='object_both' or min(p['slots'])<0:continue
        i,l=p['i'],p['j'];a,b,c,e=p['slots']
        common=sorted(set(j[i])&set(j[l]))
        u=[j[i].index(t) for t in common];v=[j[l].index(t) for t in common]
        x,y=common.index(j[i][a]),common.index(j[i][b]);assert x!=y
        def side(tag):return torch.stack([scores[tag][:,i,u],scores[tag][:,l,v]],1)
        old,learned=side('base'),side('learned')
        for method,g in [('base',old),('learned',learned),('swap_increment',old+(learned-old).flip(1))]:
            ok=((g[:,0,x]>g[:,0,y])&(g[:,1,y]>g[:,1,x]))
            top=(g[:,:,x][:,0]>g[:,0,[k for k in range(len(u)) if k!=x]].amax(-1)) & (g[:,:,y][:,1]>g[:,1,[k for k in range(len(u)) if k!=y]].amax(-1))
            for k,seed in enumerate(SEEDS):
                out.append(dict(method=method,seed=seed,i=i,j=l,group=p['group'],size=len(u),ok=int(ok[k]),both1=int(top[k])))
    save(O/(filename+'.csv'),out)
def main():
    results=[];pr=[];by=[];err=[];wud=[]
    for name in TEST:
        d,scores=fetch(name);hist=historical(name)
        assert [(r['a'],r['target']) for r in hist]==[(r['a'],r['target']) for r in d['rows']]
        pp=allpairs(name,d);y=d['y'];nn=len(y)
        labels=np.array([r['kind'] for r in d['rows']])
        save(O/f'pair_sets/{name}.json',pp)
        if name=='whatsup':state=wu_state(d);common_test(d,scores,pp)
        ranks={k:rank(a,y) for k,a in scores.items()}
        assert all(torch.equal(v<=20,(y>=0).expand_as(v)) for v in ranks.values())
        save(O/f'ranks/{name}.pt',ranks)
        for method,zs in scores.items():
            for idx,seed in enumerate(SEEDS):
                score=zs[idx];rr=ranks[method][idx];prev=ranks['base'][idx]
                if method=='base':check_history(hist,d,score,f'human_balanced_{seed}')
                if method=='direct':check_history(hist,d,score,'initial')
                meta=dict(gallery=name,method=method,seed=seed)
                row=dict(**meta,n=nn)
                for k in [1,5,20]:
                    a,b=prev<=k,rr<=k
                    row.update({f'hits{k}':int(b.sum()),f'R{k}':100*int(b.sum())/nn,f'gain{k}':int((b&~a).sum()),f'lost{k}':int((~b&a).sum())})
                results.append(row)
                for lbl in sorted(set(labels)):
                    sel=labels==lbl
                    by.append(dict(**meta,kind=lbl,n=int(sel.sum()),hits1=int((rr[sel]<=1).sum()),hits5=int((rr[sel]<=5).sum()),hits20=int((rr[sel]<=20).sum())))
                if name=='whatsup':
                    top=d['j'].gather(1,score.argmax(-1,keepdim=True)).squeeze(-1).numpy()
                    flags=error_flags(state,top)
                    for lbl in sorted(set(labels)):
                        sel=labels==lbl
                        err.append(dict(**meta,kind=lbl,n=int(sel.sum()),**{k:int(v[sel].sum()) for k,v in flags.items()}))
                if pp:
                    for key,grp in itertools.groupby(detail(pp,score,y),lambda p:p['pair']):
                        g=list(grp);total=summary(g)
                        assert sum(total[k] for k in ['ok','prefer_i','prefer_j','reverse','tie'])==total['eligible']
                        pr.append(dict(**meta,pair=key,n=len(g),**total,pct=100*total['ok']/max(1,total['eligible'])))
                        if name=='whatsup' and key=='object_both':wud.extend(dict(**meta,**p) for p in g)
        print(name,'verified',len(pp),flush=True)
    for key,rs,extra in [('retrieval',results,[]),('pairs',pr,['pair']),('strata',by,['kind']),('errors',err,['kind'])]:
        save(O/f'{key}_seeds.csv',rs);save(O/f'{key}.csv',meanby(rs,['gallery','method']+extra))
    save(O/'primary_pairs.csv',wud)
if __name__=='__main__':main()

