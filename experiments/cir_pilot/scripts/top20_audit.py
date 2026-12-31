from top20 import *
import random,html
from collections import Counter
methods=['lin','paired','goal','joint']
crit=read(PRE/'visual_criteria.json')
sample=read(PRE/'manifest.json')['random_audit']
rs={r['i']:r for r in read(O/'predictions.json')}
def choices(i):
    r=rs[i]
    return {m:r['ids'][r['order'][m][0]] for m in methods}
def make():
    rng=random.Random(2026120901);key={}
    parts=['''<!doctype html><meta charset="utf-8"><style>body{font:17px Arial;margin:0;width:1020px}section{padding:6px;box-sizing:border-box;border-bottom:2px solid #888;height:222px}img{height:164px;width:190px;object-fit:contain}figure{display:inline-flex;flex-direction:column;align-items:center;margin:2px}b{color:#13447a}span{color:#944814}</style>''']
    for i in sample:
        r=rs[i];c=crit[str(i)]
        ns=sorted(set(choices(i).values()));rng.shuffle(ns);key[str(i)]=ns
        parts.append('<section><b>'+str(i)+'　'+html.escape(' | '.join(c['changes']))+'</b>　<span>keep '+html.escape(c['guard'] or '---')+'</span><br>')
        for k,n in enumerate([r['a'],*ns]):
            parts.append(f'<figure><img src="../../data/fashioniq_toptee_val/images/{n}.jpg"><figcaption>{("REF","A","B","C","D")[k]}</figcaption></figure>')
        parts.append('</section>')
    (O/'blind.html').write_text(''.join(parts),encoding='utf8');save(O/'blind_key.json',key)
def evaluate():
    codes=read(O/'marks.json');key=read(O/'blind_key.json');checks={}
    assert set(key)==set(codes)==set(map(str,sample))
    for i in sample:
        k=str(i);v=codes[k].split();ns=key[k];c=crit[k];n=len(c['changes']);has=bool(c['guard'])
        assert len(ns)==len(v) and set(ns)==set(choices(i).values()) and all(len(s)==n+has and set(s)<=set('01?') for s in v),(k,v,ns,c)
        checks[k]={}
        for m,z in choices(i).items():
            s=v[ns.index(z)]
            checks[k][m]=dict(over=s[-1] if has else None,omit=('0' if '0' in s[:n] else '?' if '?' in s[:n] else '1') if n else None)
    out={}
    for met in ['over','omit']:
        table={m:dict(Counter(x[m][met] for x in checks.values() if x[m][met] is not None)) for m in methods}
        for m in methods[:-1]:
            table[m]['vs_joint']=dict(Counter(x[m][met]+x['joint'][met] for x in checks.values() if x[m][met] is not None))
        out[met]=table
    print(out);save(O/'audit.json',dict(summary=out,checks=checks))
if __name__=='__main__':evaluate() if '--score' in sys.argv else make()
