"""Score arbitrary local pictures, one reference and an independent shortlist."""
import argparse,json,re
from pathlib import Path
from open_attribute import Probe,OUT,ASK,SAME,DIRECT,roles,read
from attribute_eval import rank

def change_first(request):
    """Exploratory Chinese repair for a parser that tends to copy mention order."""
    parts=re.split(r'[，,。；;]+',request.strip().rstrip('。；;,，'))
    if len(parts)!=2:return False
    keep=r'保持|不变|照旧|不动|别动|别变|原样|原来|原状|还是|不改'
    edit=r'改|换|挪|移|变'
    return bool(re.search(edit,parts[0]) and not re.search(keep,parts[0]) and re.search(keep,parts[1]))

def parse(probe,request):
    try:return roles(request)
    except ValueError:pass
    prompt="""Extract the two visual attributes mentioned in this request. Translate to English.
Return only a JSON array of two short noun phrases. First the attribute to preserve,
then the attribute to change. Do not add attribute values. If unclear return [].
Request: """+request
    text=probe.proc.apply_chat_template([dict(role='user',content=[dict(type='text',text=prompt)])],tokenize=False,add_generation_prompt=True)
    x=probe.proc(text=[text],return_tensors='pt').to('cuda')
    with probe.t.inference_mode():
        y=probe.model.generate(**x,do_sample=False,max_new_tokens=64)
    raw=probe.proc.tokenizer.decode(y[0,x.input_ids.shape[1]:],skip_special_tokens=True)
    fields=json.loads(raw[raw.index('['):raw.rindex(']')+1])
    if not isinstance(fields,list) or len(fields)!=2 or not all(isinstance(f,str) and f.strip() for f in fields) or fields[0]==fields[1]:
        raise ValueError("请明确写出要保留和要改变的两项属性。")
    return fields

def compare(probe,request,ref,candidates,repair=False):
    from PIL import Image,ImageOps
    fields=parse(probe,request)
    if repair and change_first(request): fields=fields[::-1]
    name='Keep the {} the same and change the {}.'.format(*fields)
    def load(p):
        with Image.open(p) as im:return ImageOps.exif_transpose(im).convert('RGB')
    a=load(ref)
    features=[probe.run([a],ASK.format(f)) for f in fields]
    result=[]
    for path in candidates:
        b=load(path)
        d={'dist':{},'same':{},'direct':{'a|b|'+name:probe.run([a,b],DIRECT.format(request))}}
        tokens=[]
        for f,(v,tok) in zip(fields,features):
            u,other=probe.run([b],ASK.format(f))
            key='a|b|'+f
            d['dist'][key]=float(1-v@u)
            d['same'][key]=sum(probe.run(imgs,SAME.format(f)) for imgs in ([a,b],[b,a]))/2
            tokens.append([tok,other])
        scores=rank('a','b',name,d,read(OUT/'model.json'))
        result.append(dict(candidate=str(path),first_tokens=tokens,score=scores['fusion'],direct=scores['direct']))
    return dict(fields=fields,ranking=sorted(result,key=lambda z:-z['score']))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('request')
    p.add_argument('reference',type=Path)
    p.add_argument('candidates',type=Path,nargs='+')
    p.add_argument('--repair-order',action='store_true',help='Experimental Chinese clause order heuristic')
    args=p.parse_args()
    print(json.dumps(compare(Probe(),args.request,args.reference,args.candidates,args.repair_order),ensure_ascii=False,indent=2))

