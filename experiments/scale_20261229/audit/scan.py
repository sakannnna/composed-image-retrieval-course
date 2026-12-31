"""Audit every active gallery including distractors, query endpoints and reverse pairs."""
import argparse
import csv
import re
from collections import Counter, defaultdict
from itertools import combinations
from fingerprints import DATA, HERE, ROOT, RESULTS, scan, pairs
from preflight import old, read, save

def output(name, rows, keys):
    p=HERE/name
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=keys)
        out.writeheader()
        out.writerows(rows)
    tmp.replace(p)

def gather(only):
    paths=old()
    products={}
    rows={}
    hashes={}
    split=read(RESULTS/'双路学习重排_20261209'/'split.json')
    current=read(RESULTS/'全库多路召回_20261209'/'rows.json')
    rows['old']={r['i']:(r['a'],r['target']) for r in current}
    assert set(rows['old'])==set(split['train'])|set(split['dev'])
    assert not set(split['train'])&set(split['dev'])
    dirs={'pants':DATA/'fashion200k_pants'}
    for parent in [ROOT/'fiq',ROOT/'f200k']:
        for f in sorted(parent.glob('*/ids.json')):
            name=f.parent.name
            if only is not None and name not in only:
                continue
            if only is None and name=='pants4' and (parent/'auto'/'ids.json').exists():
                continue
            if name in dirs:
                raise ValueError('duplicate gallery name '+name)
            dirs[name]=f.parent
    if only is not None:
        assert set(only)<=set(dirs)|{'old'}, 'Unknown gallery in --only'
    for name,d in dirs.items():
        ids=read(d/'ids.json')
        assert len(ids)==len(set(ids)),name
        if (d/'paths.json').exists():
            loc=read(d/'paths.json')
            paths[name]={n:ROOT/loc[n] for n in ids}
        else:
            paths[name]={n:d/'images'/(n+'.jpg') for n in ids}
        if (d/'products.json').exists():
            info={r['id']:r for r in read(d/'products.json')}
            products[name]={n:' '.join(info[n]['title'].casefold().split()) for n in ids}
            hashes[name]={n:info[n]['digest'] for n in ids if 'digest' in info[n]}
        elif (d/'hashes.json').exists():
            hashes[name]=read(d/'hashes.json')
        q=read(d/'queries.json')
        y=read(d/'labels.json')
        assert [r['i'] for r in q]==[r['i'] for r in y],name
        rows[name]={r['i']:(r['a'],t['target']) for r,t in zip(q,y,strict=True)}
        assert len(rows[name])==len(q),name
        assert all(a in paths[name] and b in paths[name] and a!=b for a,b in rows[name].values()),name
        if name in products:
            by_pair=defaultdict(list)
            for t in y:
                by_pair[t['pair']].append(rows[name][t['i']])
            assert all(len(rr)==2 and rr[0]==rr[1][::-1] for rr in by_pair.values()),name
            assert len(q)==len({a for a,b in rows[name].values()}),name
    return paths,products,rows,hashes,split,current

def norm_pair(a,b):
    return tuple(sorted((a,b)))

def endpoints(rr):
    return {s for pair in rr for s in pair}

def role(gallery):
    if gallery=='old':
        return 'train+dev'
    if gallery in ('pants','shirt','skirts'):
        return 'eval'
    if gallery in ('top1','top2','top3','dress','auto','pants4'):
        return 'train'
    return 'unassigned'

def legacy(fp, split, current, rows):
    q={k:[rows[i] for i in idx] for k,idx in split.items()}
    endpoints_by={k:endpoints(rr) for k,rr in q.items()}
    train,dev=endpoints_by['train'],endpoints_by['dev']
    part=defaultdict(list)
    for r in current:
        if (r['ranks']['equal'] or 101)<=20:
            assert r['target'] in r['top']['equal'][:20]
            part['train' if r['i'] in split['train'] else 'dev'].append(r)
    negatives={s:{n for r in rs for n in r['top']['equal'][:20] if n!=r['target']} for s,rs in part.items()}
    sha=lambda x:fp['old',x][0]
    pix=lambda x:fp['old',x][1]
    texts={r['i']:' '.join(re.findall(r'[a-z0-9]+',' '.join(r['caps']).lower())) for r in current}
    def view(key):
        raw={i:rows[i] for i in split[key]}
        used={r['i']:rows[r['i']] for r in part[key]}
        def stats(d):
            pts=endpoints(d.values())
            prompts=defaultdict(list)
            for i,(a,b) in d.items():
                prompts[a,texts[i]].append(i)
            return dict(n=len(d),products=len(pts),rgb=len({pix(n) for n in pts}),
                        pairs=len({norm_pair(*x) for x in d.values()}),
                        unique_ref_text=len(prompts),duplicate_input_groups=[v for v in prompts.values() if len(v)>1],
                        identical_images=[i for i,(a,b) in d.items() if pix(a)==pix(b)])
        return dict(all=stats(raw),effective=stats(used))
    info=dict(train=view('train'),dev=view('dev'),
        endpoint_id_intersection=len(train&dev),
        endpoint_file_intersection=len(set(map(sha,train))&set(map(sha,dev))),
        endpoint_rgb_intersection=len(set(map(pix,train))&set(map(pix,dev))),
        unordered_pair_intersection=len({norm_pair(*x) for x in q['train']}&{norm_pair(*x) for x in q['dev']}),
        effective_train_negative_ids_in_all_dev_endpoints=len(negatives['train']&dev),
        effective_dev_negative_ids_in_all_train_endpoints=len(negatives['dev']&train))
    assert info['train']['effective']['n']==678 and info['dev']['effective']['n']==157
    return info,train,dev

def run(opt):
    paths,titles,rows,hashes,split,current=gather(opt.only)
    expected={'old','pants','shirt','skirts','auto','dress','top1','top2','top3'}
    if opt.strict and opt.only is None and not expected<=paths.keys():
        raise SystemExit('Missing galleries: '+', '.join(sorted(expected-paths.keys())))
    fp={}
    for s,loc in paths.items():
        fp.update(scan({(s,i):p for i,p in loc.items()}))
        for i,h in hashes.get(s,{}).items():
            assert fp[s,i][0]==h, (s,i)
        print('scanned',s,len(loc),flush=True)
    info,train,dev=legacy(fp,split,current,rows['old'])
    ends={s:endpoints(rr.values()) for s,rr in rows.items()}
    files={s:{fp[s,i][0] for i in ids} for s,ids in paths.items()}
    pix={s:{fp[s,i][1] for i in ids} for s,ids in paths.items()}
    pairs_id={s:{norm_pair(a,b) for a,b in rr.values()} for s,rr in rows.items()}
    pairs_img={s:{norm_pair(fp[s,a][1],fp[s,b][1]) for a,b in rr.values()} for s,rr in rows.items()}
    dataset={s:dict(role=role(s),gallery=len(loc),files=len(files[s]),rgb=len(pix[s]),n=len(rows[s]),products=len(ends[s]),
                 pairs=len(pairs_id[s]),pairs_by_rgb=len(pairs_img[s]),
                 identical_image_questions=sum(fp[s,a][1]==fp[s,b][1] for a,b in rows[s].values()))
             for s,loc in paths.items()}
    detail=[]
    internal=defaultdict(Counter)
    counts=defaultdict(Counter)
    for (s,i),(t,j),tag,ph,dh,rms in pairs(fp):
        edge='cross'
        if s==t:
            internal[s][tag]+=1
            if s=='old' and ((i in train and j in dev) or (i in dev and j in train)):
                edge='train_dev'
            elif tag!='check':
                edge='within'
            else:
                continue
        else:
            counts[s,t][tag]+=1
        detail.append(dict(gallery_1=s,id_1=i,endpoint_1=int(i in ends[s]),gallery_2=t,id_2=j,endpoint_2=int(j in ends[t]),
                           edge=edge,tag=tag,phash=ph,dhash=dh,rgb_rms=rms))
    output('details.csv',detail,['gallery_1','id_1','endpoint_1','gallery_2','id_2','endpoint_2','edge','tag','phash','dhash','rgb_rms'])
    info['endpoint_near_pairs']=[(r['id_1'],r['id_2']) for r in detail if r['edge']=='train_dev' and r['tag']=='near']
    cross=[]
    for s,t in combinations(paths,2):
        shared=set(titles.get(s,{}).values()) & set(titles.get(t,{}).values())
        cross.append(dict(first=s,second=t,role_1=role(s),role_2=role(t),
            ids=len(set(paths[s])&set(paths[t])),files=len(files[s]&files[t]),
            rgb=len(pix[s]&pix[t]),titles=len(shared) if s in titles and t in titles else '',
            endpoint_ids=len(ends[s]&ends[t]),unordered_pairs=len(pairs_id[s]&pairs_id[t]),
            rgb_pairs=len(pairs_img[s]&pairs_img[t]),near_pairs=counts[s,t]['near'],
            other_phash_candidates=counts[s,t]['check']))
    output('cross.csv',cross,list(cross[0]))
    issues=[r for r in cross if any(r[k] for k in ['ids','files','rgb','titles','endpoint_ids','unordered_pairs','rgb_pairs'])
            or (r['near_pairs'] and not (r['role_1']==r['role_2']=='train'))]
    train_near=[r for r in cross if r['near_pairs'] and r['role_1']==r['role_2']=='train']
    result=dict(galleries=dataset,original_split=info,cross_gallery=cross,
                within_gallery_image_pairs=dict(internal),cross_flags=issues,between_train_gallery_near=train_near)
    refs={'old','dress','top1','top2','top3','auto'}
    if 'shirt' in paths and refs<=paths.keys():
        by_gallery={s:set() for s in sorted(refs)}
        for r in detail:
            a,b=r['gallery_1'],r['gallery_2']
            if a=='shirt' and b in refs:
                by_gallery[b].add(r['id_1'])
            if b=='shirt' and a in refs:
                by_gallery[a].add(r['id_2'])
        remove=set.union(*by_gallery.values())
        impacted={qid for qid,(a,b) in rows['shirt'].items() if a in remove or b in remove}
        save(HERE/'shirt_template_ids.json', sorted(remove))
        result['shirt_template_sensitivity']=dict(
            source_ids={k:len(x) for k,x in by_gallery.items()},union=len(remove),
            impacted_queries=len(impacted),remaining=len(rows['shirt'])-len(impacted))
    save(HERE/'summary.json',result)
    print('cross-gallery matches',issues,flush=True)
    if opt.strict and (issues or any(info[k] for k in ['endpoint_id_intersection','endpoint_file_intersection',
                                                       'endpoint_rgb_intersection','unordered_pair_intersection'])):
        raise SystemExit('Review cross-gallery flags in audit/cross.csv and details.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only', nargs='*',help='additional gallery directory names; default: discover galleries')
    p.add_argument('--strict',action='store_true',help='fail on exact cross-gallery matches or near matches involving non-training galleries')
    run(p.parse_args())
