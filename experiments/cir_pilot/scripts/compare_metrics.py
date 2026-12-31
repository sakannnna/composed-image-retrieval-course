"""Separate within-query ranking, answer agreement and readout dynamics."""
from anti_eval import *
from open_attribute import SAME
import numpy as np,re
P=OUT.parent/'单双图机制诊断_20261209'
prot=read(P/'protocol.json')
rows,names,_=inputs()
assert prot['query']==sha(BENCH/'queries.json')
meta=read(D/'manifest.json')['images']
keys=read(BENCH/'answers.json')
cache=read(OUT/'qcache.json')['lookup']
q=read(OUT/'qwen.json')['scores']
def clean(t):
    return re.sub(r'^(a |an |the )','',t.lower().strip(" .\n").replace('-',' '))
def norm(t,f):
    t=clean(t)
    if not f:return t
    for rx,v in [(r'\bleft\b','left_of'),(r'\bright\b','right_of'),(r'\b(under|underneath|below|beneath)\b','under'),(r'\b(on|atop|top)\b','on')]:
        if re.search(rx,t):return v
    return t
def truth(n,f):
    return meta[n]['relation'] if f else clean(meta[n]['subject'])
def rate(x):return round(100*float(np.mean(x)),3) if len(x) else None
z=[np.load(P/f'single{f}.npz') for f in range(2)]
assert all(list(x['names'])==names for x in z)
text=[dict(zip(names,x['texts'].tolist())) for x in z]
save(P/'answers.json',text)
single=[dict(exact=sum(norm(t,f)==truth(n,f) for n,t in text[f].items()),n=len(names)) for f in range(2)]
print('single',single)
# Sparse paired similarities computed by pre-multiplying normalized matrices.
sims=[]
for x in z:
    h=x['h'].transpose(1,0,2)
    v=x['v']
    sims.append((v@v.T,h@h.transpose(0,2,1)))
idx={n:j for j,n in enumerate(names)}
records=[]
for j,r in enumerate(rows):
    k=keys[r['qid']]
    if k['order']:continue
    f=int(k['kind']=='replace')
    a=r['reference'];bs=r['candidates'];p=idx[a];ids=[idx[b] for b in bs]
    lab=np.array([truth(a,f)==truth(b,f) for b in bs])
    assert lab.tolist()==[c in ('correct','no_change','wrong_value') for c in k['errors']]
    same=np.array([sum(cache['|'.join([u,v,SAME.format(prot['fields'][f])])] for u,v in [(a,b),(b,a)])/2 for b in bs])
    strings=[int(clean(text[f][a])==clean(text[f][b])) for b in bs]
    canon=[int(norm(text[f][a],f)==norm(text[f][b],f)) for b in bs]
    prob,h=sims[f]
    sc=np.vstack([same,strings,canon,prob[p,ids],h[:,p,ids]])
    diff=sc[:,lab,None]-sc[:,None,~lab]
    rank=((diff>1e-8)+0.5*(abs(diff)<=1e-8)).mean((1,2))
    margin=sc[:,k['gold']]-sc[:,k['errors'].index('extra')]
    records.append(dict(group=k['group'],qid=r['qid'],cal=(int(k['group'][1:])//8)%2==0,f=f,rank=rank.tolist(),margin=margin.tolist(),scores=sc.tolist()))
assert len(records)==192
save(P/'ranking.json',records)
methods=['A','B','B_canonical','C']+[f'L{i}' for i in range(1,29)]
rank=np.array([r['rank'] for r in records])
margin=np.array([r['margin'] for r in records])
cal=np.array([r['cal'] for r in records]);obj=np.array([r['f']==0 for r in records])
pick=4+int(rank[cal,4:].mean(0).argmax())
summary={}
for i,m in enumerate(methods):
    summary[m]={}
    for key,mask in [('cal',cal),('check',~cal),('all',cal|~cal),('object',obj),('position',~obj)]:
        v=margin[mask,i]
        summary[m][key]=dict(rank=rate(rank[mask,i]),win=int(sum(v>1e-8)),tie=int(sum(abs(v)<=1e-8)),n=len(v))
    if i in [0,1,2,3,pick,31]:print(m,summary[m]['all'],*[v['rank'] for v in summary[m].values()])
print('selected',methods[pick])
# Hold target logits fixed and reproduce original A/C ablation; B and D are ranking-only.
baseline=read(OUT/'preserve_ablation.json')['pred']
samepred=Counter()
for r in records:
    j=next(j for j,x in enumerate(rows) if x['qid']==r['qid'])
    for m,s in [('single',r['scores'][3]),('pair',1/(1+np.exp(-np.array(r['scores'][0]))))]:
        pred=win(np.log(np.clip(s,1e-9,1))-np.logaddexp(0,-np.array(q['target'][j])),range(6))
        samepred[m]+=int(pred==baseline[m][r['qid']])
        samepred[m+'_correct']+=int(pred==keys[r['qid']]['gold'])
print('replay',samepred)
data=dict(single=single,selection=methods[pick],summary=summary,replay=dict(samepred))

# Swap the attribute prompt while preserving the labels, image pairs and depth.
sub=prot['sub']
context={tuple(k):v for k,v in read(P/'context.json')}
joint=read(P/'joint.json')
assert len(joint)==192 and max(abs(r['final']-r['logit'][-1]) for r in joint)<0.51
prompt={tuple(k):v for k,v in read(P/'prompt.json')['values']}
control={}
for f in (0,1):
    context_pairs=[];votes=[];mass=[];logged=[];flips=[];alone_both=[];p_scores=[]
    for i,(a,b,field,role,g) in enumerate(sub):
        if field!=f:continue
        y=role=='correct'
        both=[]
        for j,(u,v) in enumerate([(a,b),(b,a)]):
            one=norm(context[u,f],f);two=norm(context[u,v,f],f);gold=truth(u,f)
            context_pairs.append([one==gold,two==gold,one!=two,two==truth(v,f) and one==gold and not y])
            both.append(one==gold)
            assert joint[2*i+j]['ids']==[u,v]
        pair=joint[2*i:2*i+2]
        mass.extend([r['mass'] for r in pair])
        votes.append(np.mean([r['logit'] for r in pair],0))
        vals=[cache['|'.join([u,v,SAME.format(prot['fields'][f])])] for u,v in [(a,b),(b,a)]]
        logged.append(np.mean(vals))
        flips.append(np.sign(vals[0])!=np.sign(vals[1]))
        if all(both):alone_both.append(int((2*y-1)*np.mean(vals)>0))
        if f:p_scores.append([(-1)**k*np.mean([prompt[k,i,j] for j in (0,1)]) for k in range(4)])
    x=np.array(context_pairs)
    def stats(v):
        d=v[::2]-v[1::2]
        return dict(order=rate((d>0)+.5*(d==0)),same=int(sum(v[::2]>0)),different=int(sum(v[1::2]<0)),tie=int(sum(v==0)))
    a=np.array(votes);mass=np.array(mass)
    assert mass.shape==(96,28,2) and mass.min()>=0 and mass.sum(2).max()<=1
    c=dict(single=int(x[:,0].sum()),joint=int(x[:,1].sum()),changed=int(x[:,2].sum()),lost=int(sum(x[:,0]&~x[:,1])),gain=int(sum(~x[:,0]&x[:,1])),copy=int(sum(x[:,3])),both_correct=[sum(alone_both),len(alone_both)],flip=sum(map(int,flips)),cached=stats(np.array(logged)),attention=mass.mean(0).tolist(),readout=[stats(v) for v in a.T],prompts=[stats(v) for v in np.array(p_scores).T])
    print(f,{k:v for k,v in c.items() if k not in ('readout','attention')},'readout',c['readout'][-1])
    control[str(f)]=c
data['controls']=control
swap=[]
for r in records:
    row=next(x for x in rows if x['qid']==r['qid'])
    f=int(r['f']);p=idx[row['reference']];ids=[idx[b] for b in row['candidates']]
    lab=np.array([e in ('correct','wrong_value','no_change') for e in keys[r['qid']]['errors']])
    s=sims[1-f][1][pick-4,p,ids];diff=s[lab,None]-s[None,~lab]
    swap.append(np.mean((diff>1e-8)+.5*(abs(diff)<=1e-8)))
data['swapped_check']=rate(np.array(swap)[~cal])
data['check_group_diff']={}
for comp in (0,3,31):
    d=np.array([np.mean([r['rank'][pick]-r['rank'][comp] for r in records if r['group']==g]) for g in sorted({r['group'] for r in records if not r['cal']})])
    data['check_group_diff'][methods[comp]]=[int(sum(d>1e-8)),int(sum(abs(d)<=1e-8)),int(sum(d< -1e-8))]
print(data['swapped_check'],data['check_group_diff'])

# Post-hoc end-task test. No scale fitting. Exactly two items meet the requested value by design.
# Rank by target, break ties within the top two via preservation. Boundary ties fail.
down={}
for i in [0,1,3,pick,31]:
    d=Counter();by=Counter()
    for r in records:
        if r['cal']:continue
        j=next(j for j,x in enumerate(rows) if x['qid']==r['qid'])
        k=keys[r['qid']];v=q['target'][j];ids=sorted(range(6),key=lambda l:-v[l])
        p=-1 if v[ids[1]]-v[ids[2]]<=EPS else win(r['scores'][i],ids[:2])
        d[k['errors'][p] if p!=-1 else 'tie']+=1
        d['boundary']+=v[ids[1]]-v[ids[2]]<=EPS
        d['ideal_top2']+=set(ids[:2])=={k['gold'],k['errors'].index('extra')} and v[ids[1]]>v[ids[2]]+EPS
        by[k['group']]+=int(p==k['gold'])
    d['pass4']=sum(v==4 for v in by.values())
    down[methods[i]]=dict(d)
data['top2_check']=down
print(down)
save(P/'metrics.json',data)

