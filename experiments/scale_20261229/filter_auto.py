"""Reduce the pilot gallery before standardization. Reuse both frozen scores."""
from encode import *

def filter_auto():
    pilot=folder('pants4');dst=HERE/'f200k/auto'
    bad=set(read(pilot/'exclude.json'))
    ids,q,paths=files('pants4');lab=read(pilot/'labels.json')
    assert bad<=set(ids)
    idx=[i for i,n in enumerate(ids) if n not in bad]
    qp=[i for i,r in enumerate(q) if r['a'] not in bad and lab[i]['target'] not in bad]
    qs=[q[i] for i in qp];labels=[lab[i] for i in qp]
    ids2=[ids[i] for i in idx]
    pairs=set(r['pair'] for r in labels)
    assert len(pairs)*2==len(qs)
    meta=dict(ids=ids2,queries=qs,labels=labels,products=[r for r in read(pilot/'products.json') if r['id'] not in bad],
              quality=[r for r in read(pilot/'quality.json') if r['pair'] in pairs],
              paths={ids[i]:paths[i].relative_to(HERE).as_posix() for i in idx})
    for k,v in meta.items():put(dst/(k+'.json'),v)
    info=dict(name='auto',base='pants4',removed_images=len(bad),removed_queries=len(q)-len(qs),gallery=len(ids2),
              queries=len(qs),pairs=len(pairs),exclude_sha=sha(pilot/'exclude.json'))
    put(dst/'manifest.json',info);print(info,flush=True)
    if not (stage('pants4')/'natural.pt').exists():return
    verify('pants4');verify('auto')
    ext=load(stage('pants4')/'natural.pt');assert ext['ids']==ids
    ext2=dict(ids=ids2,raw=ext['raw'][idx],text=ext['text'][qp],lin=ext['lin'][qp][:,idx],mag=ext['mag'][qp][:,idx])
    ix={n:i for i,n in enumerate(ids2)}
    refs=torch.tensor([ix[r['a']] for r in qs])
    ext2['j']=rank((z(ext2['lin'],refs)+z(ext2['mag'],refs))/2,refs)[0][:,:20].clone()
    path=stage('auto')/'natural.pt'
    if path.exists():
        old=load(path)
        for k in ['lin','mag','raw','text','j']:assert torch.equal(ext2[k],old[k])
    else:put(path,ext2)
    schedule('auto')
if __name__=='__main__':filter_auto()
