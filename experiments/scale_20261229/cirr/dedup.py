"""CPU-only exact and conservative near-duplicate checks. All writes stay under cirr/."""
import sys,sqlite3,argparse,csv,hashlib
from collections import Counter,defaultdict
from prepare import HERE,IMGS,key,read,write
ROOT=HERE.parent
DATA=ROOT.parent/'cir_pilot/data'
sys.path.insert(0,str(ROOT/'audit'))
import fingerprints as fp

def others(mit=False):
    # Include unused files from the downloaded fashion corpora as well as actual distractors.
    for p in sorted(DATA.glob('fashion*/images')):
        yield p.parent.name,{x.stem:x for x in sorted(p.glob('*.jpg'))}
    for name,folder in [('toptee_train',ROOT/'fiq/images'),('pants4',ROOT/'f200k/pants4/images'),
                        ('skirts',ROOT/'f200k/skirts/images')]:
        yield name,{x.stem:x for x in sorted(folder.glob('*.jpg'))}
    for name,d,ext,n in [('macir','MACIR_dataset','jpg',2298),
                         ('whatsup','whatsup_paired_transfer_20261126','jpeg',400)]:
        files={x.name:x for x in sorted((DATA/d/'images').glob('*.'+ext))}
        assert len(files)==n
        yield name,files
    if mit:
        assert (ROOT/'mit/manifest.json').is_file(),'finish MIT-States screening first'
        dirs=sorted([x.parent for x in (ROOT/'mit').glob('mit*/ids.json')])
        assert {'mit1','mit2','mitval'}<={d.name for d in dirs}
        dirs.append(ROOT/'zap/zapval')
        for d in dirs:
            paths=read(d/'paths.json')
            yield d.name,{k:ROOT/paths[k] for k in read(d/'ids.json')}

class Bank:
    def __init__(self):
        self.conn=sqlite3.connect(HERE/'fingerprints.sqlite3',timeout=120)
        self.conn.execute('CREATE TABLE IF NOT EXISTS fp (sha TEXT PRIMARY KEY, pix TEXT, ph TEXT, dh TEXT, thumb BLOB)')
        # Read-only cache reuse. Never open it in write mode.
        prior=ROOT/'audit/thumbs.sqlite3'
        self.old=sqlite3.connect(prior.as_uri()+'?mode=ro',uri=True,timeout=.1) if prior.is_file() else None
        self.data={};self.stats={}
    def add(self,name,paths):
        assert paths,name
        query='SELECT pix, ph, dh, thumb FROM fp WHERE sha=?'
        stat=Counter()
        retry=0
        for i,(k,p) in enumerate(paths.items()):
            b=p.read_bytes();sha=fp.digest(b)
            row=self.conn.execute(query,(sha,)).fetchone()
            if row is None:
                if self.old and i>=retry:
                    try:row=self.old.execute(query,(sha,)).fetchone()
                    except sqlite3.OperationalError:retry=i+500
                if row is None:row=fp.compute(b);stat['computed']+=1
                else:stat['reused']+=1
                self.conn.execute('INSERT OR IGNORE INTO fp VALUES (?,?,?,?,?)',(sha,*row))
            pix,ph,dh,thumb=row
            self.data[name,k]=(sha,pix,int(ph,16),int(dh,16),thumb)
            if i%500==499:self.conn.commit()
        self.conn.commit()
        self.stats[name]=len(paths)
        print(name,len(paths),dict(stat),flush=True)
    def close(self):
        self.conn.close()
        if self.old:self.old.close()

def run(mode,mit):
    bank=Bank()
    try:
        for name,paths in others(mit):bank.add(name,paths)
        if mode=='warm':return
        val=read(HERE/'cirrval/ids.json')
        bank.add('cirrval',{k:IMGS/(k+'.jpg') for k in val})
        if mode=='train':
            ids=read(HERE/'split.rc2.train.json')
            img=read(HERE/'train_download.json')['photos']
            assert set(img)==set(ids) and all('sha256' in img[k] for k in ids)
            bank.add('train',{k:IMGS/(k+'.jpg') for k in ids})
            assert all(bank.data['train',k][0]==img[k]['sha256'] for k in ids)
    finally:bank.close()
    data=bank.data
    prior={k for s,k in data if s not in ('train','cirrval')}
    exact=defaultdict(set);val_flags=Counter()
    for (s,k),(sha,pix,*_) in data.items():
        if s=='train':continue
        if s=='cirrval':
            for a,b in [('id',k),('file',sha),('rgb',pix)]:
                if exact[a,b]-{'cirrval'}:val_flags[a]+=1
        for a,b in [('id',k),('file',sha),('rgb',pix)]:exact[a,b].add(s)
    crossed=set();touch=Counter();rows=[];within=[]
    # All d(pHash)<=7 candidates are recorded and kept out of train, irrespective of RGB.
    # For internal pairs, retain the first by fixed hash, avoiding duplicate graph inflation.
    for (s,i),(t,j),why,ph,dh,rms in fp.pairs(data):
        if t not in ('cirrval','train'):continue
        rows.append(dict(source=s,index=i,other_source=t,other_index=j,match=why,pHash=ph,dHash=dh,rgb_rms=rms))
        if t!='train':continue
        if s=='train':within.append((i,j))
        else:crossed.add(j);touch[s]+=1
    p=HERE/(mode+'_cross.csv')
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['source','index','other_source','other_index','match','pHash','dHash','rgb_rms'])
        w.writeheader();w.writerows(rows)
    if mode=='val':
        write(HERE/'val_audit.json',dict(gallery=bank.stats,matched_prior=dict(val_flags),phash_candidates=len(rows)))
        print('val file/id/RGB flags',dict(val_flags),'including near',len(rows),flush=True);return
    reasons={}
    for k in ids:
        sha,pix,*_=data['train',k]
        v=[a for a,b in [('id',k),('file',sha),('rgb',pix)] if (a,b) in exact]
        if v:reasons[k]=v
    crossed.update(reasons)
    near=defaultdict(set)
    for i,j in within:near[i].add(j);near[j].add(i)
    kept=set();internal={}
    for k in sorted(ids,key=key):
        if k in crossed:continue
        conflicts=sorted(near[k]&kept)
        if conflicts:internal[k]=conflicts
        else:kept.add(k)
    removed=crossed|set(internal)
    assert not any(i in kept and j in kept for i,j in within)
    assert len(kept)==len({data['train',k][0] for k in kept})==len({data['train',k][1] for k in kept})
    summary=dict(galleries=bank.stats,input_train=len(ids),removed_count=len(removed),cross_count=len(crossed),
                 exact_count=len(reasons),internal_count=len(internal),retained=len(kept),
                 validation_prior_flags=dict(val_flags),pairs_to_reference=dict(touch))
    print(summary,flush=True)
    write(HERE/'dedup.json',dict(**summary,exact=reasons,cross=sorted(crossed),internal=internal,removed=sorted(removed)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['warm','val','train'])
    p.add_argument('--mit',action='store_true')
    opt=p.parse_args()
    run(opt.mode,opt.mit)
