"""Independent CPU checks for this snapshot. Historical SQLite caches opened immutable."""
from base import *
import sqlite3
from PIL import Image
def collision_test():
    sys.path.insert(0,str(S/'audit'))
    from fingerprints import compute
    fp={}
    for img in (P/'data/paired_preservation_20261126/images').glob('*.png'):
        raw=img.read_bytes();pix,ph,dh,th=compute(raw)
        fp[img.name]=(sha(img),pix,int(ph,16),int(dh,16),th)
    assert len(fp)==80
    errors=[];counts={}
    for path in sorted((S/'audit').glob('thumbs*.sqlite3')):
        db=sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)
        count=0
        for sh,pix,ph,dh,thumb in db.execute('SELECT sha,pix,ph,dh,thumb FROM fp'):
            count+=1
            ph=int(ph,16)
            for n,(h,p,x,y,t) in fp.items():
                if (x^ph).bit_count()>7 and h!=sh and p!=pix:continue
                diff=np.frombuffer(t,np.uint8).astype(float)-np.frombuffer(thumb,np.uint8)
                if h==sh or p==pix or ((y^int(dh,16)).bit_count()<=10 and np.sqrt((diff**2).mean())<=12):
                    errors.append([path.name,n,sh])
        db.close();counts[path.name]=count
    assert not errors and sum(counts.values())>=71545
    return dict(synthetic=len(fp),fingerprints_checked=counts,flags=errors)

def check():
    cfg=read(O/'lock.json');inf=read(O/'predictions.json')
    assert sha(O/'lock.json')==inf['lock']
    for key,digest in {**cfg['code'],**read(O/'post_lock.json')}.items():assert sha(ROOT/key)==digest,key
    for n,h in cfg['inputs'].items():assert sha(C/f'{n}_public.pt')==h
    for k,h in [('phrases.pt',cfg['phrases'])]:assert sha(C/k)==h
    assert cfg['split']==sha(O/'split.csv') and cfg['negatives']==sha(O/'train_pairs.json')
    split=rows(O/'split.csv');train=[r for r in split if r['split']=='train']
    assert len(train)==21944 and len(split)-len(train)==2136
    src={n:data(n) for n in cfg['inputs']}
    endpoints=defaultdict(set);seen=set()
    for name,v in src.items():seen.update(v['ids'])
    for r in split:
        i=int(r['row']);v=src[r['gallery']];s=v['rows'][i]
        assert s['split']==r['split'] and v['y'][i]>=0 and str(s['i'])==r['query']
        endpoints[r['split']].update([s['a'],s['target']])
    assert endpoints['train'].isdisjoint(endpoints['dev'])
    pair=read(O/'train_pairs.json')
    for j in range(0,len(pair),2):
        both=[]
        for i,a,b in pair[j:j+2]:
            r=train[i];v=src[r['gallery']];k=int(r['row']);s=v['rows'][k]
            assert a==v['y'][k] and a!=b
            both.append((s['a'],s['target'],v['ids'][int(v['j'][k,b])]))
        assert both[0]==(both[1][0],both[1][2],both[1][1])
    assert len(pair)==6554
    del src
    allrows=rows(O/'retrieval_seeds.csv')+rows(O/'post_retrieval_seeds.csv')
    key={(r['gallery'],r['method'],int(r['seed'])):r for r in allrows}
    by={(r['method'],int(r['seed'])):r for r in rows(O/'pairs_seeds.csv')+rows(O/'post_pairs_seeds.csv') if r['pair']=='object_both'}
    ntested=0;checked=0;counts={}
    for name in TEST:
        d=data(name);p=O/f'scores/{name}.pt';rec=inf['records'][name]
        assert sha(p)==rec['output'] and sha(C/f'{name}_public.pt')==rec['input']
        if 'qa' in rec:assert sha(C/f'{name}_qa.pt')==rec['qa']
        pred=load(p);s=pred['scores']
        if name in ('whatsup','zapval'):s.update(load(O/f'scores/{name}_post.pt'))
        assert set(d['ids']).isdisjoint(seen)
        seen.update(d['ids'])
        assert pred['ids']==d['ids'] and torch.equal(d['j'],pred['j'])
        ix={n:i for i,n in enumerate(d['ids'])}
        gold=np.array([ix[r['target']] for r in d['rows']]);j=d['j'].numpy()
        assert (np.diff(np.sort(j),axis=1)>0).all() and (j!=indices(d).numpy()[:,None]).all()
        hist=historical(name);ntested+=len(gold)
        if name=='whatsup':
            ref=defaultdict(dict)
            for i,r in enumerate(d['rows']):ref[r['a']][r['kind']]=i
            ij=np.array([(v['object'],v['both']) for v in ref.values()])
            pos=np.full((len(gold),len(ix)),-1)
            pos[np.arange(len(gold))[:,None],j]=np.arange(20)
            i,l=ij.T;mask=(pos[i,gold[i]]>=0)&(pos[i,gold[l]]>=0)&(pos[l,gold[i]]>=0)&(pos[l,gold[l]]>=0)
            assert len(ij)==400 and mask.sum()==268
            i,l=i[mask],l[mask]
        for m,t in s.items():
            a=t.numpy();assert np.isfinite(a).all()
            order=np.argsort(-a,axis=-1,kind='stable')
            top=np.take_along_axis(j[None],order,axis=-1)
            ranks=np.min(np.where(top==gold[None,:,None],np.arange(1,21),21),axis=-1)
            if name=='whatsup':
                wins=((a[:,i,pos[i,gold[i]]]>a[:,i,pos[i,gold[l]]])&(a[:,l,pos[l,gold[l]]]>a[:,l,pos[l,gold[i]]])).sum(1)
                counts[m]=wins.tolist()
            for idx,seed in enumerate(SEEDS):
                row=key[name,m,seed]
                for k in [1,5,20]:assert int(row['hits'+str(k)])==sum(ranks[idx]<=k)
                if m=='base':assert ranks[idx].tolist()==[int(r[f'human_balanced_{seed}']) for r in hist]
                if name=='whatsup':
                    assert wins[idx]==int(by[m,seed]['ok'])
                    assert int(by[m,seed]['both1'])==int((ranks[idx][ij].max(1)==1).sum())
                checked+=1
    assert ntested==11273 and checked==len(key)
    assert counts['base']==[17,12,14,16,15] and counts['learned']==[73,71,62,70,68] and counts['local']==[181,178,173,174,174]
    assert all(int(r['mask_ok'])*int(r['object_ok'])*int(r['position_ok']) for r in rows(O/'parsed_audit.csv'))
    assert sha(ROOT/'challenge/rewrites.json')=='20dde04c5113e3a413b200c303617cd5459c6f9ddf77211a054ea20541fe2b16'
    for item in read(O/'rewrite_plan.json'):assert sha(ROOT/Path(item['Path']).name)==item['Hash'].lower()
    assert len(rows(O/'rewrite/parse.csv'))==450
    out=dict(queries=ntested,seed_metric_rows=checked,trained=len(train),dev=len(split)-len(train),pairs=len(pair)//2,
        cross_role_id_overlap=0,old_toptee_shared_distractors=True,wu_both_order=counts,synthetic_audit=collision_test())
    save(O/'verified.json',out);print(out['queries'],checked,out['synthetic_audit'])
if __name__=='__main__':check()
