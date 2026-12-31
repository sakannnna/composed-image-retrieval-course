from pathlib import Path
import json,torch
p=Path('../../../experiments/icar_20261229')
r=json.JSONDecoder().raw_decode((p/'实拍逐对核验.html').read_text('utf8').split('const data=')[1])[0]
d=torch.load(p/'cache/whatsup_public.pt',map_location='cpu',weights_only=True)
print(d['texts'][54],d['texts'][56])
print(d['ids'][d['ref'][54]],r['files'][165])
for i in [54,56]:
 j=d['j'][i];h=d['fields'][1]
 sim=h[j]@h[d['ref'][i]]
 print('scores',sim.mean().item(),sim.std(unbiased=False).item())
 for ix in (324,379,24):
  name=r['files'][ix][0].split('/')[-1]
  pos=d['ids'].index(name)
  if pos in j:
   a=sim[j==pos].item()
   print(ix,r['files'][ix][1],a,(a-sim.mean().item())/0.0911531,(a-sim.mean().item())/sim.std(unbiased=False).item())

