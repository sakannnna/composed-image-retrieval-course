from zipfile import ZipFile
import re,json,xml.etree.ElementTree as ET
from pypdf import PdfReader
from pathlib import Path
from unicodedata import normalize
def strip(s):return re.sub(r'\s+','',normalize('NFKC',s))
L=json.loads(Path('talk.json').read_text(encoding='utf8'))
T=json.loads(Path('titles.json').read_text(encoding='utf8'))
with ZipFile('out/validated.pptx') as z:
 assert z.testzip() is None
 for n,t in enumerate(T,1):
  v=z.read('ppt/notesSlides/notesSlide%d.xml'%n).decode()
  if n==1: print(v.count('<a:buChar'),v.count('b="1"'),'Notes' in v,'Sources' in v)
  if n<=14:assert strip(L[n-1]['say']) in strip(''.join(ET.fromstring(v).itertext())),n
  assert 'Sources' in v
  if n>1:assert strip(t) in strip(''.join(ET.fromstring(z.read('ppt/slides/slide%d.xml'%n)).itertext())),n
 print('speaker notes OK')
for name in ['final','talk']:
 pdf=PdfReader(name+'.pdf')
 print(name,len(pdf.pages))
 if name=='talk':
  for n,t in enumerate(L):
   if not any(strip(t['say']) in strip(page.extract_text()) for page in pdf.pages): print('review text',n+1)
 else:
  for i,t in enumerate(T):
   if strip(t) not in strip(pdf.pages[i].extract_text()):print('check',i+1)

