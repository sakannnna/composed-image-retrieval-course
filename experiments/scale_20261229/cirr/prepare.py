"""Make full CIRR validation and training subgalleries split by connected six-image sets."""
from collections import Counter,defaultdict
import re, argparse, time
from fetch import HERE,IMGS,manifest,gitsha,read,write,hashlib

NAMES=['cirr1','cirr2','cirr3','cirrdev']
def key(v):return hashlib.sha256(('cirr-split-v1|'+str(v)).encode()).hexdigest()
def norm(s):return ' '.join(re.findall(r'[a-z0-9]+',s.lower()))
def available(split):
    files=manifest()
    ids=read(HERE/f'split.rc2.{split}.json')
    info=read(HERE/f'{split}_download.json')['photos']
    assert set(info)==set(ids),'download incomplete'
    hashes={}
    for n,r in info.items():
        if 'error' in r:raise ValueError('retry download of '+n)
        b=(IMGS/(n+'.jpg')).read_bytes()
        assert gitsha(b)==files[n]['oid'] and hashlib.sha256(b).hexdigest()==r['sha256'],n
        hashes[n]=r['sha256']
    caps=read(HERE/f'cap.rc2.{split}.json')
    sets={}
    assert len(caps)==len({r['pairid'] for r in caps})=={'train':28225,'val':4181}[split]
    for r in caps:
        assert r['reference']!=r['target_hard'] and r['caption'].strip()
        g=r['img_set'];members=set(g['members'])
        assert len(members)==6 and {r['reference'],r['target_hard']}<=members<=ids.keys()
        assert sets.setdefault(g['id'],members)==members
    return list(ids),caps,sets,hashes

def components(ids,edges):
    parent={n:n for n in ids}
    def find(n):
        while parent[n]!=n:parent[n]=parent[parent[n]];n=parent[n]
        return n
    for edge in edges:
        group=sorted(n for n in edge if n in parent)
        for k in group[1:]:
            x,y=find(group[0]),find(k)
            parent[max(x,y)]=min(x,y)
    groups=defaultdict(list)
    for k in ids:groups[find(k)].append(k)
    return groups

def assign(ids,sets):
    # Keep removed members as graph-only connectors. No published subgallery
    # contains their photos or queries, and a group cannot cross via a removed ID.
    eligible=set(ids)
    graph=components(sorted(set.union(*sets.values())),sets.values())
    groups={g:[n for n in items if n in eligible] for g,items in graph.items()}
    proportions=[.91/3,.91/3,.91/3,.09]
    counts=[0]*4;mapping={}
    for g,items in sorted(groups.items(),key=lambda p:(-len(p[1]),key(p[0]))):
        j=min(range(4),key=lambda i:(counts[i]/proportions[i],i))
        counts[j]+=len(items);mapping.update(dict.fromkeys(items,NAMES[j]))
    assert all(len({mapping[n] for n in edge if n in mapping})<=1 for edge in sets.values())
    assert min(counts)>0
    return mapping

def emit(name,ids,items,hashes,sets):
    out=HERE/name
    rows=[r for i,r in items]
    qs=[dict(i=i,a=r['reference'],text=r['caption'],guard=0) for i,r in items]
    ys=[dict(i=i,target=r['target_hard'],kind='scene',set_id=r['img_set']['id']) for i,r in items]
    paths={n:'cirr/images/'+n+'.jpg' for n in ids}
    pairs=[(r['reference'],r['target_hard']) for r in rows]
    products={s for pair in pairs for s in pair}
    assert products<=set(ids) and len(set(ids))==len(ids) and len(qs)==len(ys)
    assert len({q['i'] for q in qs})==len(qs)
    components6=components(ids,sets.values())
    components2=components([k for k in ids if k in products],pairs)
    meta=dict(gallery=len(ids),queries=len(qs),unique_references=len({q['a'] for q in qs}),
       unique_targets=len({y['target'] for y in ys}),unique_endpoints=len(products),
       unique_ref_text=len({(q['a'],norm(q['text'])) for q in qs}),
       unique_directions=len(set(pairs)),unique_unordered=len({tuple(sorted(pair)) for pair in pairs}),
       distinct_queries_sets=len({y['set_id'] for y in ys}),
       set_components=len(components6),largest_set_component=max(map(len,components6.values())),
       pair_components=len(components2),largest_pair_component=max(map(len,components2.values())),
       unique_photos=len({hashes[k] for k in ids}),kind={'scene':len(qs)},guard={'0':len(qs)})
    out.mkdir(exist_ok=True)
    for k,val in dict(paths=paths,hashes={n:hashes[n] for n in ids},ids=ids,labels=ys,queries=qs,stats=meta).items():
        p=out/(k+'.json')
        if p.exists():assert read(p)==val,'inputs changed, choose a fresh experiment directory'
        else:write(p,val)
    print(name,meta,flush=True)
    return meta

def val():
    ids,caps,sets,h=available('val')
    assert len(ids)==2297 and len(caps)==4181
    emit('cirrval',ids,list(enumerate(caps)),h,sets)

def train():
    ids,caps,sets,h=available('train')
    audit=read(HERE/'dedup.json')
    assert audit['input_train']==len(ids)
    dropped=set(audit['removed'])
    keep=[n for n in ids if n not in dropped]
    mapping=assign(keep,sets)
    outcomes={};retained=defaultdict(list);seen=set()
    prompts=defaultdict(set)
    for r in caps:prompts[r['reference'],norm(r['caption'])].add(r['target_hard'])
    for i,r in enumerate(caps):
        a,b=r['reference'],r['target_hard'];p=(a,norm(r['caption']))
        if a in dropped or b in dropped:outcomes[i]='excluded endpoint'
        elif not p[1]:outcomes[i]='empty after normalization'
        elif len(prompts[p])>1:outcomes[i]='ambiguous normalized query'
        elif (a,b) in seen:outcomes[i]='duplicate direction'
        else:
            assert mapping[a]==mapping[b]
            retained[mapping[a]].append((i,r))
            seen.add((a,b))
    info={}
    for name in NAMES:
        names=[n for n in keep if mapping[n]==name]
        info[name]=emit(name,names,retained[name],h,sets)
    assert len(seen)+len(outcomes)==len(caps)
    write(HERE/'train_filter.json',dict(input_products=len(ids),input_queries=len(caps),
         input_sets=len(sets),gallery=len(keep),dropped=len(dropped),assigned=info,
         removed_counts=dict(Counter(outcomes.values())),removed_queries=outcomes))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['val','train'])
    p.add_argument('--wait',action='store_true')
    opt=p.parse_args()
    if opt.wait:
        ledger=HERE/(opt.split+'_download.json')
        for _ in range(1200):
            if ledger.exists():
                a=read(ledger)
                if len(a['photos'])==a['total']:break
            time.sleep(5)
    (val if opt.split=='val' else train)()
