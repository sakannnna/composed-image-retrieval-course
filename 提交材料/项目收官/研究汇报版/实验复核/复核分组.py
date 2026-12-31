"""Reproduce the original held-out Toptee development scores; same exact 20 IDs across methods."""
import sys, csv, json, pathlib
sys.path.insert(0,'experiments/cir_pilot/scripts')
from transfer_rank import *
torch.set_num_threads(3)
ids,rs=inputs()
g=fetch('queries',ids)
j,s,x=build_x(ids,rs,g['sim'],fetch('magic',ids)['sim'],load_tensor(PRE/'gallery.pt')['raw'],torch.stack([g['emb'][' '.join(r['caps'])] for r in rs]),fetch('qwen',ids)['h'])
old=load_tensor(D/'lists.pt')
assert torch.equal(j,old['equal'][:,:20])
assert torch.equal(j.sort(1).values,old['equal_joint'].sort(1).values)
pred=predict(s,x)
dev=set(read(OUT/'split.json')['dev'])
a=read(D/'rows.json')
assert len(a)==len(rs)
ix={n:i for i,n in enumerate(ids)}
records=[]
for i,r in enumerate(rs):
    assert a[i]['i']==r['i']
    if r['i'] not in dev:continue
    prev=a[i]['ranks']; tgt=ix[a[i]['target']]
    def rk(jj):return list(jj.tolist()).index(tgt)+1 if tgt in jj else 21
    def hit(k):return (prev[k] or 9999)<=20
    assert rk(j[i])==min(prev['equal'] or 9999,21)
    assert rk(old['equal_joint'][i])==(prev['equal_joint'] or 21)
    group=('L' if hit('lin') else '')+('M' if hit('magic') else '') or 'none'
    rec=dict(i=r['i'],group=group if rk(j[i])<=20 else 'outside',old=rk(old['equal_joint'][i]))
    rec.update({k:rk(j[i][v[i]]) for k,v in pred.items()})
    records.append(rec)
assert len(records)==354
with open('提交材料/项目收官/研究汇报版/实验复核/开发集同候选排名.csv','w',encoding='utf-8-sig',newline='') as f:
    out=csv.DictWriter(f,fieldnames=records[0]);out.writeheader();out.writerows(records)
for group in ['L','M','LM','none','outside','all']:
    parts=[v for v in records if group=='all' or v['group']==group]
    print(group,len(parts),{k:sum(v[k]<=5 for v in parts) for k in list(records[0])[2:]})


import json,pathlib
def read(f):return json.loads(pathlib.Path(f).read_text(encoding='utf-8-sig'))
a=read('experiments/cir_pilot/results/全库多路召回_20261209/rows.json')
b=read('experiments/cir_pilot/results/双路学习重排_20261209/rows.json')
c=read('提交材料/项目收官/技术答辩版/chain.json')
import csv
d=pathlib.Path('提交材料/项目收官/研究汇报版/实验复核')
def storecsv(name,dct):
 with (d/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  out=csv.DictWriter(f,fieldnames=dct[0]);out.writeheader();out.writerows(dct)
def group(l,m,s):
 if s>20:return 'outside'
 return ('L' if (l or 9999)<=20 else '')+('M' if (m or 9999)<=20 else '') or 'none'
tr=[]
for v in a:
 r=v['ranks']
 tr.append(dict(i=v['i'],group=group(r['lin'],r['magic'],r['equal'] or 101),direct=min(21,r['equal'] or 101),old=r['equal_joint'] or 21))
for i,v in enumerate(b):assert i==v['i'] and c['full'][i]==v['ranks']['full']
te=[dict(i=i,kind=b[i]['kind'],group=group(c['lin'][i],c['mag'][i],c['direct'][i]),direct=c['direct'][i],full=c['full'][i]) for i in range(len(b))]
storecsv('裤装分组',te);storecsv('上衣全量分组',tr)
dv=list(csv.DictReader((d/'开发集同候选排名.csv').open(encoding='utf-8-sig')))
print('example',next(v for v in dv if v['i']=='1670'))
for src,methods in [(tr,['direct','old']),(dv,['direct','old','full']),(te,['direct','full'])]:
 for sub in ['L','M','LM','none','outside','ALL']:
  rows=[v for v in src if v['group']==sub or sub=='ALL']
  print(sub,len(rows),*[sum(int(v[m])<=5 for v in rows) for m in methods])
