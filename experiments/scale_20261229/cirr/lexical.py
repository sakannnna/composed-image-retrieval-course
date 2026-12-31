"""Overlapping word indicators for English CIRR text. No model scores enter the indicators."""
import csv,argparse
from collections import Counter
from prepare import HERE, NAMES, read, re, norm
LEX={
 'color':r'colou?rs?|colou?red|black|white|red|blue|gr[ae]y|green|pink|purple|yellow|orange|brown|beige|cream|ivory|teal|navy|maroon|aqua|gold|silver|peach|darker|lighter|turquoise|lavender|coral|magenta|burgundy|tan',
 'position':r'left|right|top|bottom|middle|cent(?:er|re)|central|above|below|under(?:neath)?|over|beside|behind|in front of|on (?:the )?side|on top of|next to|alongside|between|among|across|near|horizontal\w*|vertical\w*|upside down|foreground|back side',
 'count':r'\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|single|double|triple|pair|couple|group|many|multiple|several|extra|fewer|more than|less than|number|both|dozen',
 'action':r'(?:sit|sitt|stand|run|runn|jump|walk|lie|ly|lay|lean|hold|carry|eat|drink|play|fly|swim|swimm|ride|rid|drive|driv|sleep|look|fac|turn|wear|open|clos|smil|rest|point|catch|throw|read|feed|hang|push|pull|climb|lift|kneel|hug|hugg|bend|mov|stretch|chase|chas|reach|watch|talk|cook|danc)(?:s|ing|es|ed)?|lying|facing|running|standing|sitting|walking|smiling|holding|worn|flying|open|closed',
 'environment':r'background|backdrop|scene|setting|indoor\w*|outdoor\w*|inside|outside|sky|grass|field|forest|tree\w*|snow\w*|garden|beach|sea|ocean|lake|river|water|park|street|road|sidewalk|room|living room|bedroom|kitchen|floor|wall|ground|yard|city|mountains?|rocks?|sand|sunset|night|daytime|daylight',
 'view':r'angle|perspective|view|shot|shot from|camera|focus\w*|zoom\w*|close up|closeup|closer|farther|further|far away|distance|aerial|frontal|profile|portrait|cropped|panoram\w*|blurr\w*',
 'add_remove':r'add(?:s|ed|ing)?|remov(?:e|es|ing|ed)|tak(?:e|ing) away|take out|delete\w*|without|no|none|missing|not|absent|minus|exclude\w*|eliminat\w*|get rid of',
 'size_shape':r'siz\w*|shape\w*|big(?:ger|gest)?|small(?:er|est)?|little|large(?:r|st)?|tiny|tall(?:er|est)?|short(?:er|est)?|long(?:er|est)?|wide(?:r|st)?|huge|thin(?:ner)?|thick(?:er)?|rectangular|round|circle|square|flat|curved',
 'human':r'man|men|woman|women|lad(?:y|ies)|guy\w*|boy\w*|girl\w*|child(?:ren)?|kid\w*|people|persons?|humans?|male|female|adults?|bab(?:y|ies)|players?|riders?|family|crowd|faces?|hands?',
 'animal':r'animals?|dogs?|pupp(?:y|ies)|cats?|kittens?|birds?|horses?|cows?|sheep|goats?|pigs?|fish|elephants?|bears?|lions?|tigers?|zebras?|giraffes?|pandas?|monkeys?|penguins?|rabbits?|ducks?|geese|chickens?|fox(?:es)?|deer|snakes?|butterfl(?:y|ies)|insects?|pet\w*|breed|species',
 'vehicle':r'cars?|vehicles?|trucks?|bus(?:es)?|trains?|motor(?:cycles?|bikes?)|bikes?|bicycles?|planes?|airplanes?|aircraft|helicopters?|boats?|ships?|vans?|taxis?|scooters?',
 'food':r'food|fruits?|apples?|bananas?|lemons?|pizza\w*|cake\w*|bread|burgers?|sandwich\w*|cookies?|donuts?|meals?|breakfast|lunch|dinner|plates?|bowls?|cups?|bottles?|drinks?|coffee|beer|wine|soda',
 'built':r'buildings?|houses?|homes?|castles?|towers?|church\w*|bridges?|doors?|windows?|furniture|chairs?|tables?|beds?|sofas?|couches|couch|lamps?|desks?|shelves|shelf|walls?|rooms?',
}
EDIT=list(LEX)[:8]
SUBJECT=list(LEX)[8:]
PAT={k:re.compile(r'\b(?:'+v+r')\b') for k,v in LEX.items()}
def classify(text):
    words=norm(text)
    flags={k:int(bool(p.search(words))) for k,p in PAT.items()}
    n=sum(flags[k] for k in EDIT)
    return dict(words=len(words.split()),**flags,edit_classes=n,compound=int(n>=2),
                no_edit_keyword=int(n==0),no_subject_keyword=int(not any(flags[k] for k in SUBJECT)))
def save(name,rows):
    p=HERE/name;t=p.with_suffix('.tmp')
    with t.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    t.replace(p)
def report(coverage=False):
    dataset={}
    for name in NAMES+['cirrval']:
        p=HERE/name
        if not (p/'stats.json').exists():
            if coverage:raise FileNotFoundError(p)
            continue
        qs=read(p/'queries.json');labs=read(p/'labels.json')
        rank={}
        if coverage:
            import torch
            d=torch.load(HERE.parent/'cache'/(name+'.pt'),map_location='cpu',weights_only=True)
            assert [r['i'] for r in qs]==[r['i'] for r in d['rows']]
            rank={r['i']:r['initial'] for r in d['rows']}
            del d
        data=[]
        for q,y in zip(qs,labs,strict=True):
            i=q['i'];assert i==y['i']
            data.append(dict(source=name,i=i,**classify(q['text']),initial=rank.get(i,''),
                         eligible=int(rank[i]<=20) if rank else ''))
        dataset[name]=data
    save('lexical_rows.csv',[x for rows in dataset.values() for x in rows])
    if all(n in dataset for n in NAMES[:3]):dataset['train']=sum([dataset[n] for n in NAMES[:3]],[])
    summary=[]
    for name,rs in dataset.items():
        for k in ['all',*LEX,'compound','no_edit_keyword','no_subject_keyword']:
            sub=rs if k=='all' else [r for r in rs if r[k]]
            n=len(sub)
            hits=sum(r['eligible'] for r in sub) if coverage else ''
            summary.append(dict(source=name,indicator=k,family='edit' if k in EDIT else 'subject' if k in SUBJECT else 'summary',
                 total=len(rs),queries=n,share_pct=round(100*n/len(rs),3),eligible=hits,
                 R20=round(100*hits/n,3) if coverage and n else ''))
    save('lexical.csv',summary)
    print({s:len(rs) for s,rs in dataset.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--coverage',action='store_true')
    report(p.parse_args().coverage)
