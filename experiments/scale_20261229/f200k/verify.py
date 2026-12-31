"""Verify gallery independence, exact single-token edits and raw pair quality statistics."""
from build import HERE, OLD, KIND, read, save, digest, frames, Counter, mentioned
import csv

def check():
    aliases=read(HERE/'aliases_456.json')
    roots=aliases['roots']
    seen=set(aliases['blocked'])
    rejected=set(read(HERE/'pants4/exclude.json'))
    by_source={}
    rows=[]
    for name in ('pants4','skirts'):
        p=HERE/name
        mf=read(p/'manifest.json')
        for n,v in mf['files'].items():
            assert digest((p/(n+'.json')).read_bytes())==v
        qs=read(p/'queries.json');ys=read(p/'labels.json');pairs=read(p/'quality.json')
        products={r['id']:r for r in read(p/'products.json')}
        assert list(products)==read(p/'ids.json')
        assert len({r['title'] for r in products.values()})==len(products)
        assert len({r['pixel_sha256'] for r in products.values()})==len(products)
        assert len(qs)==len(ys)==2*len(pairs)==len({r['a'] for r in qs})==len({r['target'] for r in ys})
        for k,r in products.items():
            assert digest((p/'images'/(k+'.jpg')).read_bytes())==r['digest']
        kept=set(products)-(rejected if name=='pants4' else set())
        c={roots[k] for k in kept}
        assert not c&seen
        assert len(c)==len(kept)
        seen.update(roots[k] for k in products)
        for i,(q,y) in enumerate(zip(qs,ys)):
            j=i^1
            assert q['i']==i==y['i'] and y['pair']==i//2
            assert set(q)=={'i','a','text','guard'}
            assert q['a']==ys[j]['target'] and y['target']==qs[j]['a']
            a,b=q['a'],y['target']
            words=products[a]['title'].split();target=products[b]['title'].split()
            assert len(words)==len(target)
            pos,=[k for k,(s,t) in enumerate(zip(words,target)) if s!=t]
            old,new=words[pos],target[pos]
            assert KIND[old]==KIND[new]==y['kind'] and (pos==0)==(y['kind']=='color')
            assert q['text']==f'replace {old} with {new}'
            assert q['guard']==(0 if pos==0 else 1)
            u=pairs[i//2]
            assert {u['a'],u['b']}=={a,b}
            assert u['support']==int(mentioned(old,products[a]['caption']))+int(mentioned(new,products[b]['caption']))
            assert u['conflict']==(mentioned(old,products[b]['caption']) or mentioned(new,products[a]['caption']))
        valid=[r for r in pairs if {r['a'],r['b']}<=kept]
        by_source[name]=dict(gallery=len(kept),components=len(c),queries=2*len(valid),pairs=len(valid),
                             discarded_pairs=len(pairs)-len(valid),
                             same_frame_as_any_old_title=sum(x['old_frame'] for x in valid))
        for kind in ('all',*sorted({r['kind'] for r in valid})):
            sub=[r for r in valid if kind=='all' or r['kind']==kind]
            rows.append(dict(source=name,kind=kind,pairs=len(sub),queries=2*len(sub),
                support_0=sum(x['support']==0 for x in sub),support_1=sum(x['support']==1 for x in sub),
                support_2=sum(x['support']==2 for x in sub),conflict=sum(x['conflict'] for x in sub),
                support_2_no_conflict=sum(x['support']==2 and not x['conflict'] for x in sub),
                same_subtype=sum(x['same_subtype'] for x in sub),
                old_frame=sum(x['old_frame'] for x in sub)))
    save(HERE/'checked.json',by_source)
    with (HERE/'quality.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    print(by_source)

if __name__=='__main__':check()
