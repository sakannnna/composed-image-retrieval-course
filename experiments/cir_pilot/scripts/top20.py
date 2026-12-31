"""Original FashionIQ toptee descriptions, frozen rule parser, natural shortlist."""
from pathlib import Path
import hashlib,json,re,time,sys
ROOT=Path(__file__).resolve().parents[1]
PRE=ROOT/'results/真实商品多改与漏改_20261126'
DATA=ROOT/'data/fashioniq_toptee_val'
O=ROOT/'results/自然召回与属性重排_20261209'
O.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_bytes().decode('utf-8-sig'))
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
FIELDS=['sleeve length of the garment','main color of the garment','presence of a large printed graphic on the front of the garment']
rx=[r'sleev|slev|sl[e]*ve|strap|tank|halter|long arm|short arm|spaghetti|cami',r'colou?r|black|white|red\b|blue|grey|gray|green|pink|purple|yellow|orange|brown|beige|cream|ivory|teal|navy|maroon|aqua|gold|silver|peach|dark|light|turquoi|bright|lavender|coral|magenta|burgundy|tan\b',r'print|pattern|design|graphic|logo|strip|picture|floral|letter|plain|solid|text|word|image|writing|front|flower|dot|artwork|embellish|draw']
keep=r'\b(same|unchanged|identical|keep|retains?)\b'
def parse(caps):
    edits=[];explicit=[];touched=set()
    for cap in caps:
        for s in re.split(r'\s+but\s+|[;,]',cap.lower()):
            if not s.strip():continue
            fields=[j for j,x in enumerate(rx) if re.search(x,s)]
            if re.search(keep,s) and not re.search(r'\b(and|different|more|less)\b',s):explicit+=fields
            else:edits.append(s.strip());touched.update(fields)
    guard=next((i for i in explicit if i not in touched),None)
    mode='explicit' if guard is not None else 'inferred'
    if guard is None:guard=next((i for i in range(3) if i not in touched),None)
    if guard is None:mode='none'
    return dict(edits=edits,guard=guard,mode=mode)
def build():
    import torch
    import torch.nn.functional as F
    from train_lincir_adapter import Retriever
    from train_candidate_ranker import encode_captions,make_features,load_tensor
    from train_paired_preservation import OUT as paired,Ranker
    torch.set_num_threads(4)
    m=read(PRE/'manifest.json');ids=m['ids'];ix={n:i for i,n in enumerate(ids)}
    g=load_tensor(PRE/'gallery.pt');assert ids==g['ids'] and len(ids)==5241
    raw=g['raw'];gs=F.normalize(raw,dim=-1)
    assert sha(DATA/'cap.toptee.val.json')==m['caption_sha256']
    caps=read(DATA/'cap.toptee.val.json')
    rs=[dict(i=i,a=caps[i]['candidate'],caps=caps[i]['captions']) for i in m['queries']]
    assert len(rs)==1851
    t0=time.perf_counter()
    for r in rs:r.update(parse(r['caps']))
    elapsed={'parser':time.perf_counter()-t0}
    refs=torch.tensor([ix[r['a']] for r in rs]);txt=[' '.join(r['caps']) for r in rs]
    with torch.no_grad():
        lin=Retriever()
        torch.cuda.synchronize();t0=time.perf_counter()
        q=torch.cat([lin.predict(*lin.prefix(raw[refs[i:i+24]],txt[i:i+24])).cpu() for i in range(0,len(rs),24)])
        sim=q@gs.T;sim[torch.arange(len(rs)),refs]=-torch.inf
        short=sim.argsort(dim=1,descending=True,stable=True)[:,:20]
        elapsed['lincir']=time.perf_counter()-t0
        del lin;torch.cuda.empty_cache()
        t0=time.perf_counter()
        sentences=sorted(set(txt)|{'a photo of '+s for r in rs for s in r['edits']})
        emb=dict(zip(sentences,encode_captions(sentences)))
        elapsed['text']=time.perf_counter()-t0
        model=Ranker('mlp');ck=paired/'paired_41.pt';assert sha(ck)==m['weights'][ck.name]
        model.load_state_dict(load_tensor(ck));model.eval()
        t0=time.perf_counter()
        for i,r in enumerate(rs):
            ind=short[i];r['ids']=[ids[k] for k in ind];r['lin']=sim[i,ind].tolist()
            assert len(set(r['ids']))==20 and r['a'] not in r['ids']
            r['paired']=model(make_features(dict(lincir=q[i:i+1],text_only=emb[txt[i]][None]),raw[ind][None],raw[refs[i:i+1]])).flatten().tolist()
            assert len(r['paired'])==20
            r['goal']=[(gs[ind]@emb['a photo of '+s]).tolist() for s in r['edits']]
        elapsed['score']=time.perf_counter()-t0
    save(O/'shortlist.json',rs)
    jobs=sorted({(n,r['guard']) for r in rs if r['guard'] is not None for n in [r['a'],*r['ids']]})
    save(O/'tasks.json',jobs)
    save(O/'initial.json',dict(seconds=elapsed,sig=sha(O/'shortlist.json'),tasks=sha(O/'tasks.json'),gallery=sha(PRE/'gallery.pt')))
    print(elapsed,len(jobs),flush=True)
if __name__=='__main__':build()
