"""Cross-check available non-fashion sources with each other and with all nine fashion galleries."""
import argparse
import csv
from collections import Counter,defaultdict
from itertools import combinations
import re
from fingerprints import HERE,ROOT,scan,pairs
from preflight import read,save
from scan import gather,norm_pair,output,role,endpoints

SCENES={
    'cirr1':('cirr','train'), 'cirr2':('cirr','train'), 'cirr3':('cirr','train'),
    'cirrdev':('cirr','dev'), 'cirrval':('cirr','eval'),
    'macir':('scenes','eval'), 'whatsup':('scenes','eval'),
    **{f'mit{k}':('mit','train') for k in range(1,6)}, 'mitval':('mit','eval'),
    'zapval':('zap','eval')}
FASHION=['old','pants','dress','shirt','top1','top2','top3','auto','skirts']

def norm(s):
    return ' '.join(re.findall('[a-z0-9]+',s.lower()))

def add_scenes(paths,rows,hashes,preview=False,mit_pilot=False):
    missing=[]
    text={}
    for name,(folder,_) in SCENES.items():
        d=ROOT/folder/name
        if preview and name=='zapval':
            d=ROOT/folder/'preview'
        if mit_pilot and folder=='mit':
            d=ROOT/'mit'/'pilot_before_review'/name
        if not all((d/f'{key}.json').is_file() for key in ('ids','paths','queries','labels')):
            missing.append(name)
            continue
        ids=read(d/'ids.json')
        mapping=read(d/'paths.json')
        assert len(set(ids))==len(ids)>0,name
        paths[name]={n:ROOT/mapping[n] for n in ids}
        queries=read(d/'queries.json')
        labels=read(d/'labels.json')
        assert [r['i'] for r in queries]==[r['i'] for r in labels],name
        rows[name]={q['i']:(q['a'],l['target']) for q,l in zip(queries,labels,strict=True)}
        assert len(queries)==len(rows[name])>0,name
        assert all(a in paths[name] and b in paths[name] and a!=b for a,b in rows[name].values()),name
        text[name]={r['i']:r['text'] for r in queries}
        if (d/'hashes.json').exists():
            hashes[name]=read(d/'hashes.json')
    return missing,text

def cirr_source_check(paths,rows,text):
    """Official img_set.id values can collide across official train and validation."""
    groups=defaultdict(set)
    members=defaultdict(set)
    info={}
    for official in ('train','val'):
        selected=[n for n in text if SCENES[n][0]=='cirr' and (n=='cirrval')==(official=='val')]
        if not selected:
            continue
        original=read(ROOT/'cirr'/f'cap.rc2.{official}.json')
        allowed=read(ROOT/'cirr'/f'split.rc2.{official}.json')
        original_sets={}
        for r in original:
            g=r['img_set']
            members_here=set(g['members'])
            assert len(members_here)==6 and original_sets.setdefault(g['id'],members_here)==members_here
        retained=set().union(*(set(paths[k]) for k in selected))
        for name in selected:
            assert set(paths[name])<=set(allowed),name
            qgroups=set()
            labels={r['i']:r for r in read(ROOT/'cirr'/name/'labels.json')}
            for i,(a,b) in rows[name].items():
                r=original[i]
                assert (a,b,text[name][i])==(r['reference'],r['target_hard'],r['caption']),(name,i,'annotation mismatch')
                group=r['img_set']
                assert a in group['members'] and b in group['members'] and labels[i]['set_id']==group['id']
                qgroups.add(group['id'])
            # Check every source group, including groups with no surviving query.
            all_members=set()
            for gid,images in original_sets.items():
                if any(n in paths[name] for n in images):
                    groups[name].add((official,gid))
                    all_members.update(images)
            members[name]=all_members&retained
            info[name]=dict(official=official,matched_queries=len(rows[name]),queried_groups=len(qgroups),
                            all_groups=len(groups[name]),raw_group_members=len(all_members),
                            removed_from_all_galleries=len(all_members-retained),
                            retained_members_outside_gallery=len(members[name]-set(paths[name])))
    return groups,members,info

def mit_source_check(paths,rows,text,mit_pilot=False):
    nouns={}
    semantic={}
    for name in text:
        if SCENES[name][0]!='mit':
            continue
        d=ROOT/'mit'/'pilot_before_review'/name if mit_pilot else ROOT/'mit'/name
        src=read(d/'files.json')
        assert set(src)==set(paths[name])
        classes={n:tuple(p.split('/')[-2].split('_')) for n,p in src.items()}
        assert all(len(c)==2 for c in classes.values())
        nouns[name]={noun for state,noun in classes.values()}
        semantic[name]=set()
        done=set()
        for r in read(d/'labels.json'):
            a,b=rows[name][r['i']]
            noun,old,new=r['noun'],r['old'],r['new']
            assert classes[a]==(old,noun) and classes[b]==(new,noun) and old!=new
            assert text[name][r['i']]==f'make it {new} instead of {old}'
            assert (noun,old,new) not in done
            done.add((noun,old,new))
            semantic[name].add((noun,norm_pair(old,new)))
        assert len(done)==2*len(semantic[name]) and all((n,b,a) in done for n,a,b in done)
    return nouns,semantic

def run(args):
    paths,_,rows,hashes,_,_=gather(FASHION)
    assert set(paths)==set(FASHION)
    missing,text=add_scenes(paths,rows,hashes,args.zap_preview,args.mit_pilot)
    prefix='zap_preview' if args.zap_preview else 'mit_pilot' if args.mit_pilot else 'scenes'
    if args.require and set(args.require)-set(text):
        raise SystemExit('Missing requested galleries: '+', '.join(sorted(set(args.require)-set(text))))
    if not text:
        raise SystemExit('No completed non-fashion galleries yet')
    groups,members,official=cirr_source_check(paths,rows,text)
    nouns,semantic=mit_source_check(paths,rows,text,args.mit_pilot)
    roles={k:SCENES[k][1] if k in SCENES else role(k) for k in paths}
    endpoints_by={s:endpoints(r.values()) for s,r in rows.items()}
    fp={}
    for s,loc in paths.items():
        known={(s,i):h for i,h in hashes.get(s,{}).items()} if args.quick else None
        fp.update(scan({(s,i):p for i,p in loc.items()},known=known))
        for i,h in hashes.get(s,{}).items():
            assert fp[s,i][0]==h,(s,i,'SHA-256 mismatch')
        print('scanned',s,len(loc),flush=True)
    files={s:{fp[s,i][0] for i in ids} for s,ids in paths.items()}
    pixels={s:{fp[s,i][1] for i in ids} for s,ids in paths.items()}
    pairs_id={s:{norm_pair(a,b) for a,b in rr.values()} for s,rr in rows.items()}
    pairs_img={s:{norm_pair(fp[s,a][1],fp[s,b][1]) for a,b in rr.values()} for s,rr in rows.items()}
    names=list(text)
    dataset={s:dict(role=roles[s],gallery=len(paths[s]),files=len(files[s]),rgb=len(pixels[s]),
            n=len(rows[s]),endpoints=len(endpoints_by[s]),pairs=len(pairs_id[s]),
            pairs_by_rgb=len(pairs_img[s]),unique_texts=len({norm(t) for t in text[s].values()}),
            unique_inputs=len({(rows[s][i][0],norm(t)) for i,t in text[s].items()}),
            self_rgb=sum(fp[s,a][1]==fp[s,b][1] for a,b in rows[s].values())) for s in names}
    detail=[]
    counts=defaultdict(Counter)
    query_flags=defaultdict(Counter)
    with (HERE/'manual_review.csv').open('r',encoding='utf-8-sig',newline='') as f:
        reviews={norm_pair((r['gallery_1'],r['id_1']),(r['gallery_2'],r['id_2'])):r for r in csv.DictReader(f)}
    expanded=[]
    for (s,i),(t,j),tag,ph,dh,rms in pairs(fp):
        if s not in text and t not in text:
            continue
        counts[s,t][tag]+=1
        if s==t and tag=='check':
            continue
        same_query=s==t and norm_pair(i,j) in pairs_id[s]
        if same_query:
            query_flags[s][tag]+=1
        if s!=t and ph<=7 and dh<=10 and rms<=24:
            review=reviews.get(norm_pair((s,i),(t,j)),{})
            overlap=roles[s]!=roles[t] or 'train+dev' in (roles[s],roles[t])
            expanded.append(dict(gallery_1=s,id_1=i,gallery_2=t,id_2=j,
                role_1=roles[s],role_2=roles[t],cross_role=overlap,phash=ph,dhash=dh,rgb_rms=rms,
                queries_1=[k for k,ab in rows[s].items() if i in ab],
                queries_2=[k for k,ab in rows[t].items() if j in ab],
                verdict=review.get('verdict','pending'),note=review.get('note','')))
            counts[s,t]['expanded']+=1
        detail.append(dict(gallery_1=s,id_1=i,endpoint_1=int(i in endpoints_by[s]),gallery_2=t,id_2=j,
                           endpoint_2=int(j in endpoints_by[t]),same_query_pair=int(same_query),tag=tag,phash=ph,dhash=dh,rgb_rms=rms))
    output(prefix+'_details.csv',detail,['gallery_1','id_1','endpoint_1','gallery_2','id_2','endpoint_2',
                                      'same_query_pair','tag','phash','dhash','rgb_rms'])
    cross=[]
    for s,t in combinations(paths,2):
        if s not in text and t not in text:
            continue
        cirr=s in official and t in official
        mit=s in nouns and t in nouns
        cross.append(dict(first=s,second=t,role_1=roles[s],role_2=roles[t],
                       ids=len(set(paths[s])&set(paths[t])),files=len(files[s]&files[t]),
                       rgb=len(pixels[s]&pixels[t]),endpoint_ids=len(endpoints_by[s]&endpoints_by[t]),
                       unordered_pairs=len(pairs_id[s]&pairs_id[t]),rgb_pairs=len(pairs_img[s]&pairs_img[t]),
                       near_pairs=counts[s,t]['near'],other_phash_candidates=counts[s,t]['check'],
                       expanded_review=counts[s,t]['expanded'],
                       cirr_sets=len(groups[s]&groups[t]) if cirr else '',
                       cirr_members=len(members[s]&members[t]) if cirr else '',
                       mit_nouns=len(nouns[s]&nouns[t]) if mit else '',
                       mit_semantic_pairs=len(semantic[s]&semantic[t]) if mit else ''))
    output(prefix+'_cross.csv',cross,list(cross[0]))
    issues=[r for r in cross if any(r[k] for k in ['ids','files','rgb','endpoint_ids','unordered_pairs',
                    'rgb_pairs','cirr_sets','cirr_members','mit_semantic_pairs'])
                    or (r['mit_nouns'] and 'mitval' in (r['first'],r['second']))
                    or (r['near_pairs'] and not (r['role_1']==r['role_2']=='train'))]
    broad_flags=[r for r in expanded if r['cross_role'] and r['verdict']!='different']
    result=dict(checked=names,missing=missing,quick=bool(args.quick),fashion={s:len(paths[s]) for s in FASHION},
                mit_noun_count={s:len(v) for s,v in nouns.items()},
                galleries=dataset,cirr_official=official,within_gallery_image_pairs={s:counts[s,s] for s in names},
                within_queried_pairs={s:query_flags[s] for s in names},
                cross_count=len(cross),cross_flags=issues,expanded_review=expanded,
                expanded_cross_role_flags=broad_flags)
    save(HERE/(prefix+'_summary.json'),result)
    print('checked',names,'missing',missing,'flagged comparisons',issues,flush=True)
    if args.strict and (issues or broad_flags):
        raise SystemExit('Review audit/scenes_cross.csv and scenes_details.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--require',nargs='+',choices=sorted(SCENES),help='fail if any listed source is not ready')
    p.add_argument('--strict',action='store_true',help='fail on cross-set matches on available galleries')
    p.add_argument('--quick',action='store_true',help='reuse fingerprints by stored SHA-256 without rereading cached images')
    pilot=p.add_mutually_exclusive_group()
    pilot.add_argument('--zap-preview',action='store_true',help='check pre-freeze zap/preview instead of zap/zapval')
    pilot.add_argument('--mit-pilot',action='store_true',help='compare initial MIT galleries before visual duplicate review')
    run(p.parse_args())
