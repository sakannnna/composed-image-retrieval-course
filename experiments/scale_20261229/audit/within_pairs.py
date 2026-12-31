"""Inspect retrieval endpoints within each Fashion200K pair, independently of ranks."""
from collections import Counter
from fingerprints import HERE,ROOT,DATA,scan,np
from preflight import read,save
from scan import output

def inspect():
    rows=[]
    info={}
    historic_frames=set()
    historic_prompts=set()
    for s,d in [('pants',DATA/'fashion200k_pants'),('auto',ROOT/'f200k/auto'),('skirts',ROOT/'f200k/skirts')]:
        items={r['id']:r['title'] for r in read(d/'products.json')}
        data={}
        directions=set()
        for q,y in zip(read(d/'queries.json'),read(d/'labels.json'),strict=True):
            assert q['i']==y['i']
            a=q['a']
            b=y['target']
            directions.add((a,b))
            if y['pair'] not in data:
                data[y['pair']]=(a,b,y['kind'],q['text'])
            else:
                assert data[y['pair']][:2]==(b,a)
                data[y['pair']]+=q['text'],
        assert len(directions)==2*len(data)
        active=sorted({a for a,_ in directions})
        if (d/'paths.json').exists():
            paths=read(d/'paths.json')
            loc={n:ROOT/paths[n] for n in active}
        else:
            loc={n:d/'images'/(n+'.jpg') for n in active}
        fp=dict(scan(loc))
        prompts=Counter()
        frames=Counter()
        for pair,(a,b,kind,q,r) in data.items():
            prompts.update([q,r])
            frame=' '.join(x if x==y else '*' for x,y in zip(items[a].split(),items[b].split(),strict=True))
            assert frame.split().count('*')==1
            frames[frame]+=1
            x,y=fp[a],fp[b]
            delta=np.frombuffer(x[-1],np.uint8).astype(np.float32)-np.frombuffer(y[-1],np.uint8)
            rms=float(np.sqrt(np.mean(delta**2)))
            ph=(x[2]^y[2]).bit_count()
            dh=(x[3]^y[3]).bit_count()
            rows.append(dict(gallery=s,pair=pair,a=a,b=b,kind=kind,edit_ab=q,edit_ba=r,
                frame=frame,shared_old_query_frame=int(frame in historic_frames) if s!='pants' else '',
                phash=ph,dhash=dh,rgb_rms=round(rms,4),flag_similar=int(ph<=7 and dh<=10 and rms<=20)))
        info[s]=dict(pairs=len(data),templates=len(frames),edit_texts=len(prompts),
                     flags=[r['pair'] for r in rows if r['gallery']==s and r['flag_similar']])
        if s=='pants':
            historic_frames.update(frames)
            historic_prompts.update(prompts)
        else:
            info[s].update(pairs_sharing_old_query_frame=sum(frames[k] for k in historic_frames),
                           directions_sharing_old_query_wording=sum(prompts[k] for k in historic_prompts))
    output('within_pairs.csv',rows,list(rows[0]))
    save(HERE/'within_pairs.json',info)
    print(info)

if __name__=='__main__':
    inspect()
