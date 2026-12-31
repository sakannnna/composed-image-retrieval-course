from docx import Document
from docx.shared import Mm,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH,WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement as E
from docx.oxml.ns import qn
from docx.enum.style import WD_STYLE_TYPE
import json
from pathlib import Path
d=Document()
a=json.loads(Path('meta.json').read_text('utf8'))
sec=d.sections[0]
sec.page_width=Mm(210);sec.page_height=Mm(297)
sec.left_margin=sec.right_margin=Mm(21)
sec.top_margin=Mm(21);sec.bottom_margin=Mm(20);sec.header_distance=Mm(10);sec.footer_distance=Mm(9)
ink='10243D';blue='1749B1';gray='485B72';warm='9B3F1D'
def font(r,sz,col=ink,b=False):
 r.font.name='Microsoft YaHei';r.font.size=Pt(sz);r.font.bold=b;r.font.color.rgb=RGBColor.from_string(col)
 rp=r._element.get_or_add_rPr()
 f=rp.rFonts
 for c in list(f.attrib):
  if 'theme' in c.lower():del f.attrib[c]
 f.set(qn('w:eastAsia'),'Microsoft YaHei')
def style(key,size,lh,bef,aft,col=ink,b=False):
 s=d.styles[key] if key in d.styles else d.styles.add_style(key,WD_STYLE_TYPE.PARAGRAPH)
 font(s,size,col,b)
 p=s.paragraph_format;p.line_spacing=Pt(lh);p.space_before=Pt(bef);p.space_after=Pt(aft)
 for t in s.element.xpath('./w:pPr/w:pBdr'):t.getparent().remove(t)
 for t in s.element.xpath('./w:rPr/w:spacing'):t.getparent().remove(t)
 ls=s.element.get_or_add_pPr()
 off=E('w:snapToGrid');off.set(qn('w:val'),'0');ls.append(off)
style('Normal',14.5,25,0,0)
style('Title',20,33,0,5,ink,True)
style('Heading 1',16,28,13,3,ink,True)
style('动作提示',11,18,0,5,gray)
style('答疑',14,24,0,1)
style('页眉页脚',10,17,0,0,gray)
def running(line,left,right,number=False):
 line.style='页眉页脚'
 line.paragraph_format.tab_stops.add_tab_stop(Mm(167),WD_TAB_ALIGNMENT.RIGHT)
 line.add_run(left);line.add_run('\t'+right)
 if number:
  f=E('w:fldSimple');f.set(qn('w:instr'),'PAGE');line._p.append(f)
running(sec.header.paragraphs[0],'计算机视觉课程答辩','图文组合检索　双人讲稿')
running(sec.footer.paragraphs[0],'主讲 0:00–7:50　　3:57 换人　　第 12 页结束','讲稿　',True)
stamps=["0:00","0:30","1:12","1:55","2:32","3:13","3:57","4:35","5:21","5:56","6:36","7:19","7:50"]
spans=[(0,3,'第一位同学　检索结果和修改要求','0:00–1:55'),(3,6,'第一位同学　物品和位置的比较','1:55–3:57'),(6,9,'第二位同学　服装检索和排序网络','3:57–5:56'),(9,12,'第二位同学　位置要求和检索结果','5:56–7:50'),(12,16,'答疑　对照题和视觉属性','第 13–16 页'),(16,20,'答疑　训练、迁移和方法边界','第 17–20 页')]
focus=["把碗移到左边","正确的图片还是第二名","两次都选对才算通过","后来分开问","其他位置的向量保持不变","仍然按物品种类评分","取前二十名就找不到了","只训练一个小网络","模型却始终把 B 排在前面","只看这一项","第一行只比较 A 和 B","正确图片都排第二"]
for ix,(start,end,title,time) in enumerate(spans):
 t=d.add_paragraph(style='Title')
 if ix:t.paragraph_format.page_break_before=True
 t.paragraph_format.tab_stops.add_tab_stop(Mm(167),WD_TAB_ALIGNMENT.RIGHT)
 font(t.add_run(title),17 if len(title)>19 else 18,ink,True)
 font(t.add_run('\t'+time),13,blue,True)
 if ix==0:d.add_paragraph('按两位同学合计 7 分 50 秒排练。蓝色为页码和时间，灰色和橙色是动作提示，不用念。','动作提示')
 if ix in [4,5]:d.add_paragraph('以下不计入八分钟主讲。按提问跳到对应的投影页，再看图回答。','动作提示')
 for i in range(start,end):
  r=a[i];hd=d.add_paragraph(style='Heading 1')
  hd.paragraph_format.tab_stops.add_tab_stop(Mm(167),WD_TAB_ALIGNMENT.RIGHT)
  font(hd.add_run(f'{i+1:02}　'),15,blue,True)
  hd.add_run(r['brief'])
  if i<12:
   font(hd.add_run('\t'+stamps[i]+'–'+stamps[i+1]),12.5,blue,True)
   cue=d.add_paragraph(style='动作提示');cue.paragraph_format.keep_with_next=True
   font(cue.add_run(r['cue']),11,warm if i in (5,6,11) else gray,i in (5,6,11))
  para=d.add_paragraph(style='Normal' if i<12 else '答疑')
  if i<12 and focus[i] in r['say']:
   before,after=r['say'].split(focus[i],1)
   para.add_run(before);para.add_run(focus[i]).bold=True;para.add_run(after)
  else:para.add_run(r['say'])
  if i==9:
   for run in para.runs:
    gap=E('w:spacing');gap.set(qn('w:val'),'-4');run._element.get_or_add_rPr().append(gap)
d.core_properties.title='图文组合检索　八分钟双人现场讲稿'
d.core_properties.author='成员　成员　成员　成员'
d.save('talk.docx')






