from pathlib import Path
import json,hashlib
from PIL import Image
e=Path('../../../experiments')
p=e/'cir_pilot/results'
d=e/'cir_pilot/data'
def read(f):return json.loads(f.read_text('utf-8-sig'))
w=d/'whatsup_controlled_a/images'
pics=dict()
for n,f in zip(['ref','A','B','on','book','bookR','bottleR','bookU','bookL','bottleL','bottleU'],['sunglasses_right_of_armchair','bowl_right_of_armchair','bowl_left_of_armchair','bowl_on_armchair','book_left_of_chair','book_right_of_armchair','beer-bottle_right_of_armchair','book_on_armchair','book_left_of_armchair','beer-bottle_left_of_armchair','beer-bottle_on_armchair']):
 pics[n]=w/(f+'.jpeg')
g=d/'paired_preservation_20261126'
for f,r in read(g/'manifest.json').items():
 if r['scene']=='gramophone':pics['g'+str(r['state'])]=g/'images'/f
for i in (3,1,2):pics['dog'+str(i)]=d/f'MACIR_dataset/images/215155186_5c4ce4fbfc_o_edit_{i}.jpg'
for i,id in enumerate(['B003RKKF2I','B00BT0SHEQ','90417960','90416871']):
 pics[['t1','t2','p1','p2'][i]]=d/('fashioniq_toptee_val' if i<2 else 'fashion200k_pants')/'images'/(id+'.jpg')
k=read(p/'抗捷径检索_20261209/results.json')['groups'][0][0]
h={hashlib.sha256(v.read_bytes()).hexdigest()+'.jpeg':key for key,v in pics.items()}
print([h.get(a) for a in k['candidates']]);print([h.get(a) for a in read(p/'属性干预与迁移_20261209/intervene.json')[0]['ids']])
c=Image.new('RGB',(1100,((len(pics)+4)//5)*165),'#eeeeee')
for i,(n,v) in enumerate(pics.items()):
 s=Image.open(v);print(n,s.size,end=' ');s.thumbnail((220,164));c.paste(s,((i%5)*220,(i//5)*165))
c.save('photos.jpg',quality=94)
m=read(p/'单双图机制诊断_20261209/metrics.json')['summary']
curves=[[m['L'+str(i)][a]['rank']/100 for i in range(1,29)] for a in ['cal','check']]
print('\n',curves[0])
Path('data.json').write_text(json.dumps(dict(pics={k:v.as_posix() for k,v in pics.items()},curves=curves)),'utf8')

