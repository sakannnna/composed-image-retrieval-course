from probe_next import *
from open_attribute import FIELDS
import io,zipfile
def dataset():
    pics={};qs=[]
    def add(domain,k,a,bs,lab,f):
        assert len(bs)==len(lab) and len(set(lab))==2 and a not in bs and len(set(bs))==len(bs)
        qs.append(dict(domain=domain,key=k,a=a,bs=bs,lab=lab,f=f))
    def four(domain,k,ns,fields):
        for i in range(4):
            for j,f in enumerate(fields):
                opts=[v for v in range(4) if v!=i]
                add(domain,k,ns[i],[ns[v] for v in opts],[int(v==i^(2>>j)) for v in opts],f)
    board=Image.open(O/'board.png').convert('RGB')
    for i,fields in enumerate([['number of apples','color of the apples'],['shape on the cover','color of the notebook cover'],['color of the door','color of the roof'],['color of the clock face','color of the clock frame']]):
        ns=[]
        for j in range(4):
            n=f'new{i}_{j}';ns.append(n)
            x,y=board.size
            pics[n]=board.crop((j*x//4+6,i*y//4+6,(j+1)*x//4-6,(i+1)*y//4-6))
        four('new',i,ns,fields)
    old=ROOT/'data/paired_edits_fresh_20261126'
    for (k,v),line in zip(read(old/'manifest.json')['scenes'].items(),FIELDS,strict=True):
        ns=v['state_files']
        for n in ns:pics[n]=Image.open(old/'images'/n).convert('RGB')
        four('old',k,ns,line.split('|'))
    fash=ROOT/'results/真实商品多改与漏改_20261126'
    marks=read(fash/'blind_marks.json');key=read(fash/'blind_key.json')
    refs={str(v['qid']):v['reference'] for v in read(fash/'rankings.json')}
    for k,row in read(fash/'visual_criteria.json').items():
        if not row['guard']:continue
        pairs=[(b,int(c[-1])) for b,c in zip(key[k],marks[k],strict=True) if c[-1]!='?']
        if len(set(v for b,v in pairs))!=2:continue
        bs,labs=zip(*pairs)
        for n in [refs[k],*bs]:pics[n]=Image.open(ROOT/'data/fashioniq_toptee_val/images'/(n+'.jpg')).convert('RGB')
        add('fashion',k,refs[k],list(bs),list(labs),'presence of this clothing feature: '+row['guard'])
    cir=ROOT/'data/circo'
    rows=sorted([r for r in read(cir/'annotations/val.json') if r['shared_concept']],key=lambda x:x['id'])
    with zipfile.ZipFile(cir/'unlabeled2017.zip') as z:
        for i,r in enumerate(rows[:32]):
            a=r['reference_img_id'];bs=[r['target_img_id']]
            for v in rows[i+1:]+rows[:i]:
                b=v['target_img_id']
                if b not in [a,*bs,*r['gt_img_ids']]:bs.append(b)
                if len(bs)==4:break
            for n in [a,*bs]:
                if str(n) not in pics:pics[str(n)]=Image.open(io.BytesIO(z.read(f'unlabeled2017/{n:012d}.jpg'))).convert('RGB')
            add('circo',r['id'],str(a),list(map(str,bs)),[1,0,0,0],'presence of the following concept: '+r['shared_concept'])
    return pics,qs

@torch.inference_mode()
def run():
    pics,qs=dataset()
    save(O/'transfer_set.json',dict(lock=sha(Path(__file__).with_name('next_lock.json')),photos={k:hashlib.sha256(im.tobytes()).hexdigest() for k,im in pics.items()},queries=qs))
    print(len(pics),len(qs),flush=True)
    if '--build' in sys.argv:return
    e=Engine();e.prepare(list(pics.values()))
    tasks={};double={}
    for r in qs:
        a=r['a'];f=r['f']
        for b in r['bs']:
            for u,v in [(a,b),(b,a)]:
                tasks[u,f]=([pics[u]],ASK.format(f))
                double[u,v,f]=([pics[u],pics[v]],SAME.format(f))
    def batches(jobs,n):
        ks=list(jobs)
        for j in range(0,len(ks),n):
            if j%96==0:print('running',j,len(ks),flush=True)
            group=ks[j:j+n]
            yield group,e.pack([jobs[k] for k in group])
    bank={};cross={};feat={}
    def capture(i):
        def hook(m,args,h):feat[i]=torch.nn.functional.normalize(h[:,-1].float(),dim=-1).cpu()
        return hook
    hs=[e.lm.layers[i-1].register_forward_hook(capture(i)) for i in (21,28)]
    for ks,x in batches(tasks,6):
        v=e.logits(e.run(x)).softmax(-1).sqrt()
        for j,k in enumerate(ks):bank[k]=(v[j],feat[21][j],feat[28][j])
    for h in hs:h.remove()
    for ks,x in batches(double,4):
        y=e.run(x)@e.yn.T
        cross.update(zip(ks,(y[:,0]-y[:,1]).tolist()))
    out=[]
    for r in qs:
        a=r['a'];f=r['f'];sc=[]
        for b in r['bs']:
            sc.append([(cross[a,b,f]+cross[b,a,f])/2]+[float(x@y) for x,y in zip(bank[a,f],bank[b,f])])
        out.append(dict(**r,scores=sc))
    save(O/'transfer.json',out)
if __name__=='__main__':
    torch.set_num_threads(4)
    run()
