# Run from project root, using experiments/cir_pilot/.venv/Scripts/python.exe
import sys, csv, statistics, copy
from pathlib import Path
sys.path.insert(0,str(Path('experiments/cir_pilot/scripts').resolve()))
from transfer_rank import *
torch.set_num_threads(2)
here=Path(__file__).resolve().parent
ids,rs=inputs();caps=read(DATA/'cap.toptee.val.json')
g=fetch('queries',ids)
j,s,x=build_x(ids,rs,g['sim'],fetch('magic',ids)['sim'],load_tensor(PRE/'gallery.pt')['raw'],torch.stack([g['emb'][' '.join(r['caps'])] for r in rs]),fetch('qwen',ids)['h'])
assert torch.equal(j,load_tensor(D/'lists.pt')['equal'][:,:20])
for r in rs:r['target']=caps[r['i']]['target']
y=pos(ids,rs,j)
part=read(OUT/'split.json')
tr=torch.tensor([r['i'] in part['train'] for r in rs])&(y>=0)
va=torch.tensor([r['i'] in part['dev'] for r in rs])&(y>=0)
assert tr.sum()==678 and va.sum()==157 and not (tr&va).any()
ext=load_tensor(OUT/'external.pt'); gallery=ext['ids'];ix={n:i for i,n in enumerate(gallery)}
h=torch.full((3,len(ix),2048),float('nan'))
for (n,f),v in load_tensor(OUT/'features.pt')['vectors'].items():h[f,ix[n]]=v
q=read(EXT/'queries.json')
J,S,X=build_x(gallery,q,ext['lin'],ext['mag'],ext['raw'],ext['text'],h)
assert torch.equal(J,ext['j'])
rows=read(OUT/'rows.json')
Y=pos(gallery,rows,J)
def order(a):return a.argsort(dim=1,descending=True,stable=True)
def rr(a):return ranks(Y,order(a))
base=rr(S); assert counts(base)==[34,69,94,120]
print('image alone',counts(rr(X['image'])),flush=True)
class Line(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Linear(d,1,bias=False);nn.init.zeros_(self.net.weight)
    def forward(self,u,v):return 3*v+self.net(u).squeeze(-1)
data=[];res={}
for key in ['full','no_attr','no_gap','scores','no_image','linear','image_linear']:
    cols=load_tensor(OUT/(key+'.pt'))['cols'] if key in ['scores','no_attr','no_gap'] else list(x)
    if key=='no_image':cols.remove('image')
    if key=='image_linear':cols=['image']
    u=features(x,cols);mu=u[tr].mean((0,1));sd=u[tr].std((0,1)).clamp_min(.05)
    u=((u-mu)/sd).clamp(-5,5);U=((features(X,cols)-mu)/sd).clamp(-5,5)
    res[key]=[]
    for seed in range(41,51):
        torch.manual_seed(seed);net=(Line if 'linear' in key else Residual)(len(cols))
        opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.03);best=1e9
        for ep in range(1,41):
            for b in tr.nonzero().flatten()[torch.randperm(int(tr.sum()))].split(64):
                opt.zero_grad();loss=F.cross_entropy(net(u[b],s[b]),y[b]);loss.backward();opt.step()
            with torch.no_grad():
                val=F.cross_entropy(net(u[va],s[va]),y[va]).item()
                if val<best:best=val;epoch=ep;model=copy.deepcopy(net)
        with torch.no_grad():
            V=model(U,S);r=rr(V);res[key].append(r.tolist())
            if seed==41 and key in ['full','no_attr','no_gap','scores']:
                assert r.tolist()==[a['ranks'][key] for a in rows],key
                if key=='full':
                    full=V
                    save(here/'trace.json',dict(ordered_ids=[a['top']['direct'] for a in rows],base=(3*S).tolist(),score=V.tolist(),features={k:v.tolist() for k,v in X.items()}))
            n=counts(r);data.append([key,seed,sum(p.numel() for p in net.parameters()),epoch,best,*n,int(((base>5)&(r<=5)).sum()),int(((base<=5)&(r>5)).sum())])
    a=[v[6] for v in data if v[0]==key];print(key,a,statistics.mean(a),flush=True)
    with open(here/'seeds.csv','w',encoding='utf-8-sig',newline='') as f:
        c=csv.writer(f);c.writerow(['model','seed','params','epoch','dev_loss','hits1','hits5','hits10','hits20','gain5','loss5']);c.writerows(data)
save(here/'ranks.json',res)
