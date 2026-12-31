"""Optional English fallback, frozen text-only Qwen. No image, labels or vocabulary of possible objects."""
import re
from base import *
from language import parse
PROMPT="""You extract edits to a photo with a small object and furniture. Return ONE line, no explanations:
new object | new position
Object: if replacing, give ONLY the requested new object noun phrase copied from the request (no article). If only moving the existing object, output KEEP even if its name is given. Never output the old object or furniture.
Position: only left, right, on, under or KEEP. KEEP if unchanged, unspecified, or a position just describes the old object. For the left or right use the viewer's perspective. If an end scene states a specific object and a specific location, provide both.
Examples:
Exchange the cup for an orange without moving anything. => orange | KEEP
Leave the book alone except for sliding it beneath the desk. => KEEP | under
I'd like a pillow on the bench instead of a mug. => pillow | on
Put it on the right-hand side of the sofa. => KEEP | right
Keep the same location, but make the toy a red apple. => red apple | KEEP
I would like the shoe to the left of the bed. => shoe | left
Request: """
def interpret(text,reply):
    val=reply.strip().lower().strip(' .`"').split('|')
    if len(val)!=2:return None
    a,b=(v.strip().strip(' .`"') for v in val)
    sub=re.sub('^(a |an |the )','',a) if a!='keep' else ''
    if b not in ('keep','on','under','left','right'):return None
    rel={'keep':'','left':'left_of','right':'right_of'}.get(b,b)
    if not (sub or rel) or len(sub.split())>7:return None
    if sub and sub not in text.lower():return None
    fields=dict(subject=sub,position=rel)
    return dict(mode='scene',subject=sub,relation=rel,positive=' '.join(x for x in (sub,rel.replace('_',' ')) if x),
                negative='',change=[k for k,v in fields.items() if v],keep=[k for k,v in fields.items() if not v]+['anchor'])
@torch.inference_mode()
def generate(texts):
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    p=P/'weights/Qwen3-VL-2B-Instruct'
    proc=AutoProcessor.from_pretrained(p,local_files_only=True)
    tok=proc.tokenizer;tok.padding_side='left'
    m=Qwen3VLForConditionalGeneration.from_pretrained(p,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval().cuda()
    out=[]
    for i in range(0,len(texts),12):
        batch=texts[i:i+12]
        prompts=[tok.apply_chat_template([dict(role='user',content=PROMPT+t+' =>')],tokenize=False,add_generation_prompt=True) for t in batch]
        x=tok(prompts,padding=True,return_tensors='pt').to('cuda')
        ids=m.generate(**x,do_sample=False,max_new_tokens=18,use_cache=True,temperature=None,top_p=None,top_k=None)
        out.extend(tok.batch_decode(ids[:,x.input_ids.shape[1]:],skip_special_tokens=True))
        print(i,len(texts),flush=True)
    return out
def run():
    q=read(ROOT/'challenge/rewrites.json')
    assert len(q)==150 and len({r['i'] for r in q})==150
    texts=[r['text'] for r in q]
    generated=generate(texts)
    records=[]
    for t,reply in zip(texts,generated,strict=True):
        a,b=parse(t),interpret(t,reply)
        records.append(dict(text=t,reply=reply,rule=a,llm=b,hybrid=a if a['mode']=='scene' else b or a))
    save(O/'rewrite/requests.json',records)
if __name__=='__main__':run()
