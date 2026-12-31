"""Independent QA for FashionIQ annotations and frozen initial hit coverage. CPU only."""
import argparse,csv,itertools,re,statistics
from collections import Counter
from pathlib import Path
import torch
from prepare import HERE,ROOT,DATA,PILOT,read,parse,attr_type,components
torch.set_num_threads(2)
CACHE=ROOT/'cache'
# These are lexical indicators; no text is altered for inference.
RX={
    'color':r'colou?rs?|colou?red|blacks?|whites?|reds?|blues?|greys?|grays?|greens?|pinks?|purples?|yellows?|orange|browns?|beige|cream|ivory|teal|navy|maroon|aqua|gold|silver|peach|darker|lighter|turquoise|lavender|coral|magenta|burgundy|tan',
    'sleeve':r'sleev\w*|straps?|strapless|tanks?|halter|spaghetti|camisoles?|cami',
    'graphic':r'prints?|printed|patterns?|patterned|designs?|graphics?|logos?|strip(?:e|es|ed)|pictures?|floral|letters?|lettering|plain|solid|text|words?|images?|writing|flowers?|dots?|dotted|artwork|drawings?',
    'neck':r'neck\w*|collars?|collared|scoop|vneck|turtleneck|backless|lowcut|crewneck',
    'length':r'lengths?|long|short|longer|shorter|mini|midi|maxi|cropped|crop|knees?',
    'fit':r'fit|fits|fitted|loose|looser|tight|tighter|larger|smaller|flowy|flared|baggy|slim|wider',
    'fabric':r'fabric|materials?|cotton|silk|lace|lacy|linen|jeans?|denim|satin|knit|knitted|chiffon|sheer|leather|wool|velvet|stretchy'
}
PAT={k:re.compile(r'\b(?:'+v+r')\b',re.I) for k,v in RX.items()}

def write(name,rows):
    path=HERE/(name+'.csv')
    temp=path.with_suffix('.tmp')
    with temp.open('w',newline='',encoding='utf-8-sig') as f:
        out=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        out.writeheader();out.writerows(rows)
    temp.replace(path)

def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def normalize(s):
    return ' '.join(re.findall(r'[a-z0-9]+',s.lower()))

def one(source,i,a,t,caps,guard,rank):
    p=parse(caps)
    assert p['guard']==guard and a!=t
    c,d=[normalize(x) for x in caps]
    edits=' '.join(p['edits'])
    tags={k:int(bool(rx.search(edits))) for k,rx in PAT.items()}
    return dict(source=source,i=i,a=a,target=t,rank=rank,guard=str(guard),mode=p['mode'],kind=attr_type(p['edits']),
                text=c+' '+d,words=len(c.split())+len(d.split()),same_captions=int(c==d),
                short_caption=int(min(len(c.split()),len(d.split()))<2),
                lexical_classes=sum(tags.values()),**{'lex_'+k:v for k,v in tags.items()})

def get_pool(name,require):
    if name.startswith('old_'):
        data=load(CACHE/'old.pt')
        caps=read(DATA/'fashioniq_toptee_val/cap.toptee.val.json')
        rs=[one(name,r['i'],r['a'],r['target'],caps[r['i']]['captions'],r['guard'],r['initial']) for r in data['rows'] if r['split']==name[4:]]
        return rs,data['ids']
    folder=HERE/name
    ids=read(folder/'ids.json')
    questions=read(folder/'queries.json')
    labels=read(folder/'labels.json')
    assert len(labels)==len(questions)
    p=CACHE/name/'natural.pt'
    if require and not p.exists():raise FileNotFoundError(p)
    if p.exists() and (name!='shirt' or (CACHE/'shirt.pt').exists()):
        d=load(p)
        assert d['ids']==ids and len(d['j'])==len(questions)
        ranks=d['j'].tolist()
        info=read(CACHE/name/'input.json')
        assert info['queries']==questions and info['ids']==ids
    else:ranks=[None]*len(questions)
    rs=[]
    for q,l,h in zip(questions,labels,ranks):
        assert q['i']==l['i']
        if h is None:rank=None
        else:
            order=[ids[k] for k in h]
            assert len(set(order))==20 and q['a'] not in order
            rank=order.index(l['target'])+1 if l['target'] in order else 21
        r=one(name,q['i'],q['a'],l['target'],q['caps'],q['guard'],rank)
        assert r['kind']==l['kind']
        rs.append(r)
    assert len({r['target'] for r in rs})==len(rs)
    return rs,ids

def stats(name,rs,ids,stage):
    refs={r['a'] for r in rs};tar={r['target'] for r in rs}
    pairs={(r['a'],r['target']) for r in rs}
    unordered={tuple(sorted(p)) for p in pairs}
    products=refs|tar
    groups=components(products,[(0,r['a'],r['target'],None,None) for r in rs])
    have=all(r['rank'] is not None for r in rs)
    rr=[r['rank'] for r in rs] if have else []
    gate={f'hits{k}':sum(y<=k for y in rr) if have else '' for k in [1,5,10,20]}
    return dict(pool=name,stage=stage,gallery=len(ids),queries=len(rs),**gate,
                references=len(refs),targets=len(tar),products=len(products),ordered_pairs=len(pairs),
                unordered_pairs=len(unordered),both_directions=len(pairs)-len(unordered),active_components=len(groups),
                unique_texts=len({r['text'] for r in rs}),unique_ref_text=len({(r['a'],r['text']) for r in rs}),
                avg_words=round(statistics.mean(r['words'] for r in rs),3),
                same_two_captions=sum(r['same_captions'] for r in rs),lt2_words_some_caption=sum(r['short_caption'] for r in rs),
                no_lexical_class=sum(r['lexical_classes']==0 for r in rs),
                multiple_lexical_classes=sum(r['lexical_classes']>=2 for r in rs),
                **{'lex_'+k:sum(r['lex_'+k] for r in rs) for k in PAT},
                **{'guard_'+k:sum(r['guard']==k for r in rs) for k in ['0','1','2','None']})

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--complete',action='store_true',help='require all three toptee.train pools and all frozen retrievals')
    args=parser.parse_args()
    names=['old_train','old_dev','dress','shirt','top1','top2','top3']
    data={n:get_pool(n,args.complete) for n in names if n.startswith('old_') or args.complete or (HERE/n/'ids.json').exists()}
    flat=[r for rs,_ in data.values() for r in rs]
    for i,j in itertools.combinations(data,2):
        if i.startswith('old_') and j.startswith('old_'): continue
        assert not (set(data[i][1])&set(data[j][1])),(i,j)
    if args.complete:assert (CACHE/'shirt.pt').exists(),'Freeze the training plan and score shirt first'
    if 'top3' in data:
        data['new_toptee']=([r for r in flat if r['source'].startswith('top')],sum([data[n][1] for n in names if n.startswith('top')],[]))
        data['toptee_train_pool']=(data['old_train'][0]+data['new_toptee'][0],data['old_train'][1]+data['new_toptee'][1])
        data['added_train']=(data['dress'][0]+data['new_toptee'][0],data['dress'][1]+data['new_toptee'][1])
        data['combined_train']=(data['old_train'][0]+data['added_train'][0],data['old_train'][1]+data['added_train'][1])
    rows=[];bytype=[]
    for name,(rs,ids) in data.items():
        rows.append(stats(name,rs,ids,'all'))
        have=all(r['rank'] is not None for r in rs)
        if have:rows.append(stats(name,[r for r in rs if r['rank']<=20],ids,'in20'))
        for attr in ['kind','guard','mode','same_captions','short_caption','lexical_classes']+['lex_'+k for k in PAT]:
            for val in sorted(set(r[attr] for r in rs)):
                s=[r for r in rs if r[attr]==val]
                good=sum(r['rank']<=20 for r in s) if have else None
                bytype.append(dict(pool=name,feature=attr,value=val,n=len(s),in20=good,percent_in20=round(100*good/len(s),3) if have else None))
        print(name,len(rs),sum(r['rank']<=20 for r in rs) if have else 'pending')
    write('quality',rows);write('quality_by_type',bytype);write('quality_rows',flat)
if __name__=='__main__':main()
