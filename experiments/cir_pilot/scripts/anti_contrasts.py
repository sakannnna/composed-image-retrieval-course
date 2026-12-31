"""Post-hoc paired contrasts. Keep the six-way logits fixed throughout."""
from anti_eval import *
out=read(OUT/'results.json')
groups=out['groups']
def correct(r,m):return r['pred'][m]==r['gold']
data={}
for base in ('fusion','direct','target','magiclens','paired','editclip'):
    rows=[r for g in groups for r in g]
    def diff(rr):
        c=Counter((correct(r,base),correct(r,'explicit')) for r in rr)
        return dict(gain=c[False,True],loss=c[True,False],both=c[True,True],neither=c[False,False])
    by_anchor={a+'-'+b:diff([r for r in rows if r['src']==a and r['dst']==b]) for a,b in sorted(set((r['src'],r['dst']) for r in rows))}
    d=[diff(g)['gain']-diff(g)['loss'] for g in groups]
    data[base]=dict(total=diff(rows),blocks=[sum(v>0 for v in d),d.count(0),sum(v<0 for v in d)],by_anchor=by_anchor)
    print(base,data[base]['total'],data[base]['blocks'],[v['gain']-v['loss'] for v in by_anchor.values()])
q=read(OUT/'qwen.json')['scores']
keys=read(BENCH/'answers.json')
rows=inputs()[0]
checks=Counter()
for j,r in enumerate(rows):
    a=keys[r['qid']];gold=a['gold']
    for m in ('target','keep','direct','fusion','explicit'):
        v=q[m][j]
        for role in ('wrong_value','no_change','extra'):
            checks[m+' vs '+role]+=v[gold]>v[a['errors'].index(role)]+EPS
    checks['target clears four non-targets']+=all(q['target'][j][gold]>q['target'][j][k]+EPS for k,role in enumerate(a['errors']) if role not in ['correct','extra'])
for m in ('fusion','target','explicit','keep'):
    for g in groups:
        assert all(g[i]['pred'][m]==g[i+1]['pred'][m] for i in range(0,8,2))
        if m in ('fusion','keep'):assert all(g[i]['pred'][m]==g[i+2]['pred'][m] for i in (0,1,4,5))
        if m=='target':assert all(g[i]['pred'][m]==g[i+4]['pred'][m] for i in range(4))
print(checks)
save(OUT/'contrasts.json',dict(explicit_vs=data,paired_checks=dict(checks)))
# Additional descriptive ablation, after looking at the primary results. No fitted parameters.
from open_attribute import SAME
import numpy as np
lookup=read(OUT/'qcache.json')['lookup']
raw={}
for j,r in enumerate(rows):
    a=r['reference']
    f='type of the small object' if 'Place it ' in r['instruction'] else 'position of the small object relative to the furniture'
    same=[sum(lookup['|'.join([u,v,SAME.format(f)])] for u,v in [(a,b),(b,a)])/2 for b in r['candidates']]
    sc=-np.logaddexp(0,-np.array(same))-np.logaddexp(0,-np.array(q['target'][j]))
    raw[r['qid']]=win(sc,range(6))
cnt=Counter()
for g in groups:
    cnt['pass8']+=all(raw[r['qid']]==r['gold'] for r in g)
    for r in g:
        p=raw[r['qid']]
        cnt[r['errors'][p] if p>=0 else 'tie']+=1
        cnt['gain']+=p!=r['gold'] and correct(r,'explicit')
        cnt['loss']+=p==r['gold'] and not correct(r,'explicit')
print('raw preservation + target',cnt)
save(OUT/'raw_control.json',dict(summary=dict(cnt),pred=raw))
