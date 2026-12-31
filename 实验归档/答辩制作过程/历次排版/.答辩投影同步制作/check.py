import csv,json,re,zipfile,hashlib,shutil
from lxml import etree as ET
from pathlib import Path
import pypdfium2 as pdf
from docx import Document
from PIL import ImageChops
from io import BytesIO
from openpyxl import load_workbook
meta=json.loads(Path('meta.json').read_text('utf8'))
data=Path('../../../experiments/icar_20261229/results')
def rows(file):
 with (data/file).open(encoding='utf-8-sig',newline='') as fh:return list(csv.DictReader(fh))
def clean(t):return re.sub(r'\s+','',t)
ppt=Path('out/final.pptx')
assert hashlib.sha256(ppt.read_bytes()).hexdigest()==json.loads(Path('final.json').read_text('utf8'))['finalSha256']
v=pdf.PdfDocument('final.pdf');u=pdf.PdfDocument('../课程答辩修订版/图文组合检索_投影版.pdf')
assert len(v)==len(u)==20
check=[]
t=pdf.PdfDocument('talk.pdf')
assert len(t)==6
def pageText(page):return clean(page.get_textpage().get_text_range())
dt=Document('talk.docx'); paras=[p.text for p in dt.paragraphs]
def texts(e):return e.xpath('//*[local-name()="t"]/text()')
sx=[]
with zipfile.ZipFile(ppt) as z:
 assert z.testzip() is None
 for i,m in enumerate(meta):
  x=i+1
  n=ET.fromstring(z.read(f'ppt/notesSlides/notesSlide{x}.xml'))
  nt=texts(n)
  assert m['say'] in nt and m['say'] in paras,(x,nt[:3])
  assert 'Notes' in nt and 'Sources' in nt and m['extra'] in nt and all(r in nt for r in m['sources'])
  assert len(n.xpath('//*[local-name()="buChar"]'))>=3
  assert len(n.xpath('//*[local-name()="rPr" and @b="1"]'))>=2
  idx=i//3 if i<12 else 4+(i-12)//4
  assert clean(m['say']) in pageText(t[idx]),x
  sp=ET.fromstring(z.read(f'ppt/slides/slide{x}.xml'))
  sx.append(texts(sp))
  assert m['title'] in sx[-1]
  assert clean(m['title']) in pageText(v[i]),(x,pageText(v[i])[:40])
  if ImageChops.difference(u[i].render(scale=4/3).to_pil(),v[i].render(scale=4/3).to_pil()).getbbox():check.append(x)
 for f in z.namelist():
  if f.endswith('.xlsx'):
   sheet=load_workbook(BytesIO(z.read(f))).active
   assert sheet.cell(sheet.max_row,1).value.startswith('来源')
   print(f,sheet.max_row,sheet['B2'].value)
print('20 notes + docx & pdf match. Changed slide renderings vs inspected version',check)
print('Script length',len(re.findall('[一-鿿]',''.join(a['say'] for a in meta[:12]))))
for m in ['base','learned','local']:
 pre='post_' if m=='local' else ''
 r=next(q for q in rows(pre+'pairs.csv') if q['gallery']=='whatsup' and q['pair']=='object_both' and q['method']==m)
 b=next(q for q in rows(pre+'retrieval.csv') if q['gallery']=='whatsup' and q['method']==m)
 assert float(r['eligible'])==268 and float(b['n'])==1200 and float(r['n'])==400
 vals=[f"{float(r['ok'])/268:.2%}",f"{float(b['hits5'])/1200:.2%}"]
 assert all(vv in sx[10] for vv in vals)
 if m=='base':assert f"{(float(r['prefer_i'])+float(r['prefer_j']))/268:.1%}" in sx[8]
 if m=='local':assert float(r['both1'])==69
 print(m,vals,r['both1'])
s=(data.parent/'实拍逐对核验.html').read_text('utf8')
raw=json.JSONDecoder().raw_decode(s.split('const data=')[1])[0]
r=raw['pairs'][18]['metrics'][0]
assert [[[b[1],b[2]] for b in a] for a in r]==[[[11,5],[9,13]],[[2,3],[2,3]],[[1,8],[1,3]]]
assert all(raw['files'][b[0]][1]=='A bowl on a armchair' for b in r[1])
assert all(b[3]>0 for b in r[1]+r[2])
print('ranks verified',r)
assert len(check)>=16,check
dest=Path('../课程答辩投影同步版')
dest.mkdir(exist_ok=True)
files=[(ppt,'图文组合检索_投影同步版.pptx'),(Path('final.pdf'),'图文组合检索_投影版.pdf'),(Path('talk.docx'),'双人现场讲稿.docx'),(Path('talk.pdf'),'双人现场讲稿.pdf')]
for original,name in files:
 file=dest/name
 assert not file.exists() or file.read_bytes()==original.read_bytes()
 shutil.copyfile(original,file)
zpath=dest/'图文组合检索_课程答辩投影同步版.zip'
with zipfile.ZipFile(zpath,'x',zipfile.ZIP_DEFLATED) as z:
 for original,name in files:z.write(dest/name,name)
with zipfile.ZipFile(zpath) as z:
 assert z.testzip() is None and len(z.namelist())==4
 for original,name in files:assert original.read_bytes()==z.read(name)==(dest/name).read_bytes()
print('ZIP OK')





