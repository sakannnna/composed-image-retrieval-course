"""Render an offline interactive page. Pictures are relative to the project data."""
from open_attribute import OUT,read,DATA,REAL,TEST
from pathlib import Path
import os,json
def build(splits):
    payload={}
    for split,folder in [('test',TEST),('real',REAL),('dev',DATA)]:
        if split not in splits:continue
        res=read(OUT/(split+'.json'))
        res['root']=Path(os.path.relpath(folder/'images',OUT)).as_posix()+'/'
        payload[split]=res
    if (OUT/'gallery.json').exists() and 'real' in splits:
        payload['gallery']=read(OUT/'gallery.json')
    for key in ['chinese','audit','order']:
        if (OUT/(key+'.json')).exists():payload[key]=read(OUT/(key+'.json'))
    page=Path(__file__).with_name('attribute_template.html').read_text(encoding='utf8')
    (OUT/'index.html').write_text(page.replace('__RESULTS__',json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')),encoding='utf8')
if __name__=='__main__':
    import sys
    build(sys.argv[1:] or ['dev','test','real'])


