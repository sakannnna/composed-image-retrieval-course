from anti_set import *
from PIL import Image,ImageDraw,ImageFont
p=OUT.parent/'单双图机制诊断_20261209'
s=read(p/'metrics.json')['summary']
img=Image.new('RGB',(1200,650),'#fafaf6')
d=ImageDraw.Draw(img)
def txt(x,y,t,size=21,c='#183436',bold=False,anchor='lm'):
    d.text((x,y),str(t),font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size),fill=c,anchor=anchor)
txt(52,52,'问同一个属性，哪一层最能排对候选？',35,bold=True)
txt(52,104,'Qwen3-VL-2B　·　核验半组 96 问　·　每问 3 张保留正确与 3 张保留错误的候选两两比较',20)
x=lambda i:104+(i-1)*38
y=lambda v:540-(v-45)*6.6
for v in (50,60,70,80,90,100):
    d.line((104,y(v),1130,y(v)),fill='#d7dfdc',width=2)
    txt(90,y(v),str(v)+'%',17,anchor='rm')
for k,col,l in [('C','#a9591b','单图回答分布 92.8%'),('A','#685994','双图直问 77.8%')]:
    yy=y(s[k]['check']['rank'])
    for i in range(104,1130,19):d.line((i,yy,i+10,yy),fill=col,width=2)
    txt(119,yy-18,l,19,col)
pts=[(x(i),y(s['L'+str(i)]['check']['rank'])) for i in range(1,29)]
d.line(pts,fill='#067566',width=5)
for i,(u,v) in enumerate(pts,1):
    r=7 if i==21 else 4
    d.ellipse((u-r,v-r,u+r,v+r),fill='#067566')
    if i in (1,4,8,12,16,20,21,24,28):txt(u,556,i,17,anchor='mm')
txt(864,143,'校准组选出第 21 层 · 94.7%',19,'#067566',True,'mm')
d.line((864,161,864,y(94.676)-10),fill='#067566',width=2)
txt(1136,291,'第 28 层 91.9%',18,'#067566',True,'rm')
txt(52,610,'横轴为语言解码层。纵轴为保留属性排序胜率，并列计半分。两半共享 48 张照片，未检验跨图库泛化。',18)
img.save(p/'层间排序.png')
