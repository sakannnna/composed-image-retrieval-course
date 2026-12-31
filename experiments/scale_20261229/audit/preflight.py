"""Before gallery freeze, identify additional near matches to the historical data."""
from fingerprints import HERE, ROOT, RESULTS, DATA, pairs, scan
import argparse
import csv
import json

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def save(p, obj):
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding='utf-8')
    tmp.replace(p)

def old():
    ids = read(RESULTS/'真实商品多改与漏改_20261126'/'manifest.json')['ids']
    return {'old':{i:DATA/'fashioniq_toptee_val'/'images'/(i+'.jpg') for i in ids},
            'pants':{p.stem:p for p in sorted((DATA/'fashion200k_pants'/'images').glob('*.jpg'))}}

def check(which):
    paths = old()
    if which!='pants4':
        for name in ('dress','shirt'):
            paths[name]={p.stem:p for p in sorted((DATA/f'fashioniq_{name}_val'/'images').glob('*.jpg'))}
    if which=='pants4':
        d=ROOT/'f200k'/'pants4'
        paths['pants4']={n:d/'images'/(n+'.jpg') for n in read(d/'ids.json')}
        targets=['pants4']
        prefix='pants4'
    elif which=='train':
        # Gate against the old and held-out galleries, including all pilot pants
        # even when the final training gallery is a smaller subset.
        for name in ('pants4','skirts'):
            d=ROOT/'f200k'/name
            paths[name]={n:d/'images'/(n+'.jpg') for n in read(d/'ids.json')}
        paths['toptee']={p.stem:p for p in sorted((ROOT/'fiq'/'images').glob('*.jpg'))}
        if not paths['toptee']:
            raise ValueError('No Toptee train images available yet')
        download=read(ROOT/'fiq'/'download.json')['photos']
        ids=read(ROOT/'fiq'/'split.toptee.train.json')
        assert set(ids)==set(download), 'Toptee.train download is not complete'
        assert {k for k,r in download.items() if 'sha256' in r}==set(paths['toptee'])
        targets=['toptee']
        prefix='toptee_train'
    else:
        targets=['dress','shirt']
        prefix='fiq_prelim'
    fp={}
    for source,files in paths.items():
        fp.update(scan({(source,i):p for i,p in files.items()}))
        print(source,len(files),flush=True)
    drop={s:set() for s in targets}
    phash=set()
    duplicates=[]
    with (HERE/(prefix+'_cross.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f)
        out.writerow(['gallery_1','id_1','gallery_2','id_2','decision','pHash','dHash','rgb_rms'])
        for (s,i),(t,j),tag,ph,dh,rms in pairs(fp):
            if which=='pants4' and s=='pants' and t=='pants4':
                phash.add(j)
            if which=='train' and s==t=='toptee' and tag=='near':
                duplicates.append((i,j))
            if s==t or t not in targets or tag=='check':
                continue
            drop[t].add(j)
            out.writerow([s,i,t,j,tag,ph,dh,rms])
    print('additional filter candidates', {k:len(v) for k,v in drop.items()})
    save(HERE/(prefix+'_exclude.json'),{k:sorted(v) for k,v in drop.items()})
    if which=='pants4':
        save(HERE/'pants4_phash.json',sorted(phash))
    if which=='train':
        sequence={n:i for i,n in enumerate(ids)}
        duplicates=[sorted(ab,key=sequence.get) for ab in duplicates]
        save(HERE/'toptee_train_near.json',sorted(duplicates))
    save(HERE/(prefix+'_size.json'),{k:len(v) for k,v in paths.items()})

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('which', choices=['val','train','pants4'])
    check(parser.parse_args().which)
