"""Independent key reconstruction, shortcut bounds, per-item margins and crossed accuracy."""
from anti_set import *
from collections import Counter,defaultdict
import math,statistics
EPS=1e-8
def win(s,ids):
    order=sorted(ids,key=lambda j:-s[j])
    return order[0] if s[order[0]]-s[order[1]]>EPS else -1

def audit(rows,keys):
    meta=read(D/'manifest.json')['images']
    blocks=defaultdict(list)
    for r in rows:
        q=keys[r['qid']]
        a=meta[r['reference']]
        t=r['instruction'];move='Place it ' in t
        assert move==(q['kind']=='move')
        preserve,change=('subject','relation') if move else ('relation','subject')
        clause=next(x for x in t.rstrip('.').split('. ') if not x.startswith('Keep '))
        if move:
            goal=next(k for k,v in R.items() if clause==f"Place it {v} the {q['dst']}")
        else:
            import re
            goal=re.sub(r'^(a |an )','',clause.removeprefix('Change the small object to ')).replace(' ','-')
        cats=[];pairs=set()
        for name in r['candidates']:
            b=meta[name]
            assert b['anchor']==q['dst'] and a['anchor']==q['src'] and a['anchor']!=b['anchor']
            ok=a[preserve]==b[preserve]
            same=a[change]==b[change]
            correct=b[change]==goal
            assert a[change]!=goal
            cats.append(('correct' if correct else 'no_change' if same else 'wrong_value') if ok
                        else ('extra' if correct else 'wrong_axis' if same else 'both_wrong'))
            pairs.add((b[preserve],b[change]))
        assert len(pairs)==len(set(cats))==6 and cats==q['errors'] and cats.index('correct')==q['gold']
        blocks[q['group']].append(r)
    assert len(blocks)==48
    for group,rr in blocks.items():
        assert len(rr)==8 and len(set(tuple(r['candidates']) for r in rr))==1
        assert len({r['reference'] for r in rr})==2
        assert len({r['instruction'] for r in rr})==4
        assert sorted(Counter(keys[r['qid']]['gold'] for r in rr).values())==[2,2,2,2]
        for f in ['reference','instruction']:
            for x in {r[f] for r in rr}:
                subset=[keys[r['qid']]['gold'] for r in rr if r[f]==x]
                assert len(set(subset))==2 and max(Counter(subset).values())*2==len(subset)
    return blocks

def main(partial=False):
    rows,names,paths=inputs();lock=read(BENCH/'lock.json')
    assert sha(BENCH/'answers.json')==lock['answers']
    keys=read(BENCH/'answers.json')
    blocks=audit(rows,keys)
    methods={}
    for m in ('clip','clip4cir','magiclens','editclip','qwen'):
        path=OUT/(m+'.json')
        if partial and not path.exists():continue
        raw=read(path)
        assert raw['queries']==lock['queries']
        for k,v in raw['scores'].items():
            assert len(v)==len(rows) and all(len(a)==6 and all(math.isfinite(b) for b in a) for a in v)
            assert k not in methods
            methods[k]=v
    summary={}
    for method,scores in methods.items():
        count=Counter();pred={};hit={}
        for r,s in zip(rows,scores):
            uid=r['qid'];a=keys[uid];gold=a['gold'];cats=a['errors']
            got=win(s,range(6));pred[uid]=got;hit[uid]=got==gold
            count[cats[got] if got>=0 else 'tie']+=1
            count['possible']+=s[gold]>=max(s)-EPS
            count[a['kind']]+=hit[uid];count['order'+str(a['order'])]+=hit[uid]
            for cat in cats:
                if cat!='correct':count['vs_'+cat]+=s[gold]-s[cats.index(cat)]>EPS
            count['without_other_goal']+=win(s,[i for i,c in enumerate(cats) if c not in ('wrong_value','both_wrong')])==gold
            count['drop_wrong_value']+=win(s,[i for i,c in enumerate(cats) if c!='wrong_value'])==gold
            count['four']+=win(s,[i for i,c in enumerate(cats) if c not in ('no_change','wrong_axis')])==gold
            count['old3']+=win(s,[i for i,c in enumerate(cats) if c in ('correct','extra','wrong_axis')])==gold
        for rr in blocks.values():
            z={(a['refbit'],a['editbit'],a['order']):r['qid'] for r in rr for a in [keys[r['qid']]]}
            assert len(z)==8
            count['pass8']+=all(hit[n] for n in z.values())
            for w in (0,1):
                count['pass4']+=all(hit[z[u,v,w]] for u,v in itertools.product(range(2),repeat=2))
            for u,v in itertools.product(range(2),repeat=2):
                i,j=z[u,v,0],z[u,v,1]
                count['flip']+=pred[i]!=pred[j]
                count['both']+=hit[i] and hit[j]
                count['one']+=hit[i]!=hit[j]
                count['ref_pair']+=hit[z[0,u,v]] and hit[z[1,u,v]]
                count['text_pair']+=hit[z[u,0,v]] and hit[z[u,1,v]]
        for key in ('correct','tie','no_change','wrong_axis','extra','both_wrong','wrong_value'):count[key]+=0
        assert sum(count[k] for k in ['correct','tie','no_change','wrong_axis','extra','both_wrong','wrong_value'])==384
        if method in ['image','text','single','fusion','pair','target','keep','change','uniform','product']:
            assert count['correct']<=192 and count['pass4']==0,method
        summary[method]=dict(count)
        print(method,*[count[k] for k in ('correct','pass8','old3','move','replace','tie','flip','vs_wrong_value','vs_extra')])
    if partial:return
    assert len(methods)==30, list(methods)
    payload=dict(summary=summary,groups=[],root='../../data/whatsup_paired_transfer_20261126/images/',sig=lock['queries'])
    index={r['qid']:i for i,r in enumerate(rows)}
    for gid,rr in sorted(blocks.items()):
        group=[]
        for r in sorted(rr,key=lambda x:tuple(keys[x['qid']][k] for k in ['refbit','editbit','order'])):
            uid=r['qid'];group.append(dict(**r,**keys[uid],pred={m:win(v[index[uid]],range(6)) for m,v in methods.items()}))
        payload['groups'].append(group)
    save(OUT/'results.json',payload)
    page=Path(__file__).with_name('anti_template.html')
    if page.exists():(OUT/'index.html').write_text(page.read_text(encoding='utf8').replace('__DATA__',json.dumps(payload,ensure_ascii=False)),encoding='utf8')
if __name__=='__main__':main('--partial' in sys.argv)

