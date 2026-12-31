"""Build a fixed-value crossed retrieval test from independently photographed states."""
import random,hashlib,json,itertools,sys
from pathlib import Path
from crossed_retrieval import ROOT,read,save
D=ROOT/'data/whatsup_paired_transfer_20261126'
OUT=ROOT/'results/抗捷径检索_20261209'
BENCH=ROOT/'data/anti_shortcut_20261209'
R={'left_of':'to the left of','right_of':'to the right of','on':'on top of','under':'under'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def article(v):
    if v in ('scissors','headphones','shoes','sunglasses','tape'):return ''
    return 'an ' if v[0] in 'aeiou' else 'a '
def build():
    m=read(D/'manifest.json')['images']
    lookup={(x['anchor'],x['subject'],x['relation']):n for n,x in m.items()}
    assert len(lookup)==len(m)==400
    rng=random.Random(20261209)
    questions=[];answers={};used=set()
    for a,b in itertools.permutations(['chair','armchair','table'],2):
        common=sorted({o for f,o,r in lookup if f==a}&{o for f,o,r in lookup if f==b})
        # Exclude ambiguous generic labels before sampling, never use model scores.
        common=[x for x in common if x not in ('bottle','can','cup','cap','knife')]
        rng.shuffle(common)
        targets=sorted({o for f,o,r in lookup if f==b}-{'bottle','can','cup','cap','knife','hat','photograph','painting','glass','glasses','box','pot'})
        rng.shuffle(targets)
        assert len(common)>=8
        for j in range(4):
            for kind in ('move','replace'):
                gid=f'g{len(questions)//8:02}'
                if kind=='move':
                    keep=common[2*j:2*j+2]
                    start=list(R)[j]
                    ends=[list(R)[(j+x)%4] for x in (1,2)]
                    keep_text='Keep the same type of small object'
                    edits=[f'Place it {R[v]} the {b}' for v in ends]
                    def pic(f,k,v):return lookup[f,k,v]
                else:
                    keep=[list(R)[j],list(R)[(j+1)%4]]
                    start=common[j]
                    ends=[v for v in targets if v!=start][2*j:2*j+2]
                    keep_text=f'Keep the same relative position with respect to the {b}'
                    edits=[f'Change the small object to {article(v)}{v.replace("-"," ")}' for v in ends]
                    def pic(f,k,v):return lookup[f,v,k]
                assert len(set(keep))==2 and len(set([start,*ends]))==3
                opts=[pic(b,k,v) for k in keep for v in [start,*ends]]
                rng.shuffle(opts)
                for u,v,w in itertools.product(range(2),repeat=3):
                    ref=pic(a,keep[u],start)
                    req=[keep_text,edits[v]][::1-2*w]
                    text='. '.join(req)+'.'
                    qid=hashlib.sha256((ref+text+gid).encode()).hexdigest()[:16]
                    questions.append(dict(qid=qid,reference=ref,instruction=text,candidates=opts))
                    cats={pic(b,keep[u],ends[v]):'correct',pic(b,keep[u],start):'no_change',
                        pic(b,keep[u],ends[1-v]):'wrong_value',pic(b,keep[1-u],ends[v]):'extra',
                        pic(b,keep[1-u],start):'wrong_axis',pic(b,keep[1-u],ends[1-v]):'both_wrong'}
                    assert len(cats)==6 and set(opts)==set(cats) and ref not in opts
                    answers[qid]=dict(group=gid,kind=kind,src=a,dst=b,refbit=u,editbit=v,order=w,
                                      gold=opts.index(pic(b,keep[u],ends[v])),errors=[cats[n] for n in opts])
                    used.update([ref,*opts])
    assert len(questions)==len(answers)==384
    rng.shuffle(questions)
    assert all(sha(D/'images'/f)==m[f]['sha256'] for f in used)
    BENCH.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    save(BENCH/'queries.json',questions);save(BENCH/'answers.json',answers)
    save(BENCH/'lock.json',dict(queries=sha(BENCH/'queries.json'),answers=sha(BENCH/'answers.json'),
        seed=20261209,files={n:sha(D/'images'/n) for n in sorted(used)},primary='strict top1; ties <=1e-8 fail; both word orders; all eight per block',
        controls='no reference, no text, no requested value, restricted 4, mixed 2, one-axis traps'))
    print(len(questions),len(used),sha(BENCH/'queries.json'))
def inputs():
    lock=read(BENCH/'lock.json')
    assert sha(BENCH/'queries.json')==lock['queries']
    names=sorted(lock['files'])
    paths=[D/'images'/n for n in names]
    assert all(sha(p)==lock['files'][p.name] for p in paths)
    return read(BENCH/'queries.json'),names,paths
if __name__=='__main__':build()

