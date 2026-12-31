from pathlib import Path
import json,csv,pypdfium2 as pdf
from PIL import Image
e=Path('../../../experiments')
p=e/'cir_pilot/results'
for f in ['单双图机制诊断_20261209/ranking.json','单双图机制诊断_20261209/metrics.json','属性干预与迁移_20261209/intervene.json','抗捷径检索_20261209/results.json']:
 d=json.loads((p/f).read_text('utf8'))
 print(f,list(d)[:12] if isinstance(d,dict) else '',str(d)[:390])
h=(e/'icar_20261229/实拍逐对核验.html').read_text('utf8')
i=h.find('sunglasses_right_of_armchair');print(h[i-150:i+460])
for r in csv.DictReader(open(e/'icar_20261229/results/paired_audit.csv')):
 if r['seed']=='41' and r['i']=='54' and r['j']=='56':print(r)
pdfdoc=pdf.PdfDocument('../指令响应答辩版/答辩投影版.pdf')
c=Image.new('RGB',(1280,180*5),'white')
for i,pg in enumerate(pdfdoc):
 c.paste(pg.render(scale=320/pg.get_width()).to_pil(),(320*(i%4),180*(i//4)))
c.save('old.jpg',quality=90)
