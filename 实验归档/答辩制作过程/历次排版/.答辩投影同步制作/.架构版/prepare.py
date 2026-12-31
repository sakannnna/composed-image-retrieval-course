import io,zipfile,re,json
from pathlib import Path
from lxml import etree as ET
from openpyxl import load_workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
from copy import copy
a='{http://schemas.openxmlformats.org/drawingml/2006/main}'
p='{http://schemas.openxmlformats.org/presentationml/2006/main}'
c='{http://schemas.openxmlformats.org/drawingml/2006/chart}'
def dump(x):return ET.tostring(x,encoding='utf-8',xml_declaration=True,standalone=True)
sources=['属性干预与迁移，README.md，第二图视觉位置与提示末位的平均对数概率增量，48 组。','单双图机制诊断，metrics.json，按层汇总的校准及核验胜率。','跨域扩容，results/general/means.csv，CIRR 单域，验证集全量前五命中率。']
meta=json.loads(Path('meta.json').read_text('utf8'))
with zipfile.ZipFile('raw.pptx') as z,zipfile.ZipFile('staged.pptx','w',zipfile.ZIP_DEFLATED) as out:
 for key in z.namelist():
  data=z.read(key)
  if key=='ppt/presentation.xml':
   doc=ET.fromstring(data);doc.set('firstSlideNum','0');data=dump(doc)
  if re.match(r'ppt/slides/_rels/slide(13|22|23).xml.rels$',key):
   doc=ET.fromstring(data)
   for dest in {'13':[22,23],'22':[23],'23':[13]}[re.search(r'slide(\d+)',key)[1]]:
    ET.SubElement(doc,'{http://schemas.openxmlformats.org/package/2006/relationships}Relationship',Id='rIdJump'+str(dest),Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide',Target='slide'+str(dest)+'.xml')
   data=dump(doc)

  if re.match(r'ppt/slides/slide\d+.xml$',key):
   doc=ET.fromstring(data)

   for prop in doc.iter(p+'cNvPr'):
    link=re.match(r'jump(\d+)',prop.get('name',''))
    if link:
     prop.insert(0,ET.Element(a+'hlinkClick',{'{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id':'rIdJump'+link[1],'action':'ppaction://hlinksldjump'}))

   for sp in doc.iter(p+'pic'):
    attr=sp.find('.//'+p+'cNvPr');name=attr.get('descr','');attr.set('name',name.split('.')[0])
    if name.endswith('.jpeg') and 'chair' in name:
     box=sp.find(p+'blipFill')
     crop=ET.Element(a+'srcRect',l='13600',r='13600',t='25000',b='2200')
     if key=='ppt/slides/slide1.xml':crop=ET.Element(a+'srcRect',l='20900',r='16700',t='0',b='0')
     if key=='ppt/slides/slide1.xml':
      xfrm=sp.find('.//'+a+'xfrm')
      xfrm.find(a+'off').set('y','0')
      xfrm.find(a+'ext').set('cy','6858000')
     box.insert(1,crop)
   data=dump(doc)
  elif re.search('/charts/chart[123].xml$',key):
   doc=ET.fromstring(data)
   for tag in doc.iter(c+'numFmt'):tag.set('sourceLinked','0')
   for ser in doc.iter(c+'ser'):
    color=ser.find('.//'+a+'srgbClr').get('val')
    mark=ser.find(c+'marker')
    if mark is not None:
     prop=ET.SubElement(mark,c+'spPr')
     for o in [prop]:
      ET.SubElement(ET.SubElement(o,a+'solidFill'),a+'srgbClr',val=color)
     ET.SubElement(ET.SubElement(ET.SubElement(prop,a+'ln'),a+'solidFill'),a+'srgbClr',val=color)
   data=dump(doc)
  elif key.endswith('.xlsx'):
   no=int(re.findall(r'package(\d*).xlsx',key)[0] or 1)
   wb=load_workbook(io.BytesIO(data));s=wb.active
   for j in range(1,s.max_column+1):
    s.column_dimensions[get_column_letter(j)].width=27
    if j%2:s.cell(1,j).value='训练题数' if no==3 else '解码层'
   for row in s.iter_rows():
    for cell in row:
     cell.font=Font(name='Microsoft YaHei',size=11,bold=cell.row==1)
     if cell.row>1 and cell.column%2==0:cell.number_format='0.000' if no==1 else '0.00%'
   s.cell(s.max_row+2,1).value='来源　'+sources[no-1];s.cell(s.max_row,1).font=Font(name='Microsoft YaHei',size=11)
   b=io.BytesIO();wb.save(b);data=b.getvalue()
  out.writestr(key,data)
print('Ready')




