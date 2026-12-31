from docx import Document
from docx.shared import Pt,Mm,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as align
from pathlib import Path
import json
talk=json.loads(Path('talk.json').read_text('utf8'))
D=Document();sec=D.sections[0];sec.page_width=Mm(210);sec.page_height=Mm(297);sec.left_margin=sec.right_margin=Mm(17);sec.top_margin=Mm(17);sec.bottom_margin=Mm(15);sec.footer_distance=Mm(8);sec.header_distance=Mm(7)
normal=D.styles['Normal'];normal.font.name='Microsoft YaHei';normal.font.size=Pt(12);normal.element.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑')
ink='142F35';green='006959';muted='486064'
def run(p,v,pt=12,co=ink,bold=False):
 r=p.add_run(v);r.font.name='Microsoft YaHei';r.font.size=Pt(pt);r.font.bold=bold;r.font.color.rgb=RGBColor.from_string(co);r._r.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑');return r
def pf(p,L=17,b=0,a=0):
 f=p.paragraph_format;f.line_spacing=Pt(L);f.space_before=Pt(b);f.space_after=Pt(a);f.widow_control=False
 pr=p._p.get_or_add_pPr();e=OxmlElement('w:snapToGrid');e.set(qn('w:val'),'0');pr.append(e)
 return p
def para(L=17,b=0,a=0):return pf(D.add_paragraph(),L,b,a)
q=pf(sec.footer.paragraphs[0]);q.paragraph_format.tab_stops.add_tab_stop(Mm(155));run(q,'图文组合检索中的指令响应与属性约束重排　　　　　现场讲稿\t',9,muted);field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');q._p.append(field);run(q,' / 6',9,muted)
div=[[1,2,3],[4,5],[6,7],[8,9,10],[11,12],[13,14]]
heads=['检索任务与基线复现','设计能区分指令的题目','读取属性与商品迁移','候选检索和跨域扩容','属性约束与实拍结果','修正分对照与结论']
for j,rows in enumerate(div):
 short=len(rows)==3
 hd=para(21,0,2)
 if j:hd.paragraph_format.page_break_before=True
 run(hd,('第一位同学' if j<3 else '第二位同学')+'　　　　第 '+str(rows[0])+' 至 '+str(rows[-1])+' 页　　　　'+talk[rows[0]-1]['t'].split(' – ')[0]+' 至 '+talk[rows[-1]-1]['t'].split(' – ')[1],11,green,True)
 run(para(33,0,6),heads[j],19,ink,True)
 for idx in rows:
  v=talk[idx-1];tb=D.add_table(1,2);tb.alignment=WD_TABLE_ALIGNMENT.CENTER;tb.autofit=False
  wid=59 if short else 74
  for c,wid0 in enumerate([wid+4,172-wid]):
   tb.columns[c].width=Mm(wid0);tb.cell(0,c).width=Mm(wid0);tb.cell(0,c).vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'EFF5F2');tb.cell(0,c)._tc.get_or_add_tcPr().append(shade)
  pg=pf(tb.cell(0,0).paragraphs[0],(wid-2)*1.6+4,2,2);pg.add_run().add_picture('pg%d.png'%idx,width=Mm(wid-2))
  cell=tb.cell(0,1)
  run(pf(cell.paragraphs[0],18,1),f'{idx:02}      '+v['t'],10.5,green,True)
  run(pf(cell.add_paragraph(),21,1,1),v['title'],12.5,ink,True)
  run(pf(cell.add_paragraph(),15),v['cue'],9.5,muted)
  run(para(21 if short else 24,6,10 if short else 16),v['say'],12.5 if short else 13.5)
D.core_properties.title='图文组合检索　双人现场讲稿';D.core_properties.author='计算机视觉与多媒体信息处理课程项目组';D.save('talk.docx')
Path('旁白.txt').write_text('\n\n'.join(('第一位同学\n' if i==1 else '第二位同学\n' if i==8 else '')+f'第 {i:02} 页　'+v['t']+'　'+v['title']+'\n'+v['say'] for i,v in enumerate(talk,1)),encoding='utf-8-sig')
