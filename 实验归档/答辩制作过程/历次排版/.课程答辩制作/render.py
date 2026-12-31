import pypdfium2 as pdf,sys
from PIL import Image
def render(file,pre,w,cols,small):
 d=pdf.PdfDocument(file)
 height=round(small*d[0].get_height()/d[0].get_width())
 print(file,len(d))
 out=Image.new('RGB',(cols*(small+4),((len(d)+cols-1)//cols)*(height+4)),'#B5C4DA')
 for i,page in enumerate(d):
  im=page.render(scale=w/page.get_width()).to_pil().convert('RGB')
  im.save(f'{pre}{i+1}.png')
  im.thumbnail((small,height),Image.Resampling.LANCZOS);out.paste(im,((i%cols)*(small+4),(i//cols)*(height+4)))
 out.save(f'{pre}grid.png')
if __name__=='__main__':render(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]))
