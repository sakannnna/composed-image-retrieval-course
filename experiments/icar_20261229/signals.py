"""All new score features are query-local. No rows, split, group, kind or target."""
from base import *
from language import parse
from verify_values import goals
def lookup():
    t=load(C/'phrases.pt')
    return dict(zip(t['lex'],t['x'].unbind(0)))
def match(d,words,emb):
    v=d['raw'];zero=v.new_zeros(v.size(1))
    w=torch.stack([emb[s] if s else zero for s in words])
    return torch.cat([(v[j]*t[:,None]).sum(-1) for j,t in zip(d['j'].split(256),w.split(256))])
COLUMNS=['positive','exclude','explicit_positive','guard_preserve','guard_change','guard_position','guard_color','guard_action','guard_background']
def generic(d,emb):
    ps=[parse(t) for t in d['texts']]
    pos=z(match(d,[p['positive'] for p in ps],emb))
    neg=-z(match(d,[p['negative'] for p in ps],emb))
    h=d['x'][:,:,12]
    def flag(f):return torch.tensor([bool(f(p)) for p in ps])[:,None]
    x=[pos,neg,pos*flag(lambda p:p['negative']),h*flag(lambda p:p['keep'])]
    for key in ['subject','position','color','action','background']:
        x.append(h*flag(lambda p:key in p['change']))
    return torch.stack(x,-1)
def centered(x):return x-x.mean(1,keepdim=True)
def field_features(d,emb,qa):
    ps=[parse(t) for t in d['texts']]
    gs=[goals(p) for p in ps]
    ids=d['ids'];j=d['j']
    ns=[[ids[k] for k in row] for row in j.tolist()]
    def targeted(words):
        x=match(d,words,emb)
        y=torch.tensor([[qa[n,w] if w else 0. for n in row] for w,row in zip(words,ns)])
        return centered(x),centered(y)
    if d['profile']=='tabletop':
        assert all(p['mode']=='scene' for p in ps)
        fields=['subject','position','anchor']
        h=centered(torch.stack([(v@v.T)[d['ref'][:,None],j] for v in d['fields']],-1))
        keep=torch.tensor([[f in p['keep'] for f in fields] for p in ps])[:,None,:]
        target=torch.tensor([[f in p['change'] for f in fields] for p in ps])[:,None,:]
        assert (keep^target).all()
        slots=[targeted(list(words)) for words in zip(*gs)]
        zero=torch.zeros_like(h[:,:,0])
        c,y=[torch.stack([*cols,zero],-1) for cols in zip(*slots)]
    else:
        assert d['profile']=='footwear'
        # Common subject representation is the sole available keep cue.
        v=d['subject']
        h1=centered((v@v.T)[d['ref'][:,None],j]);zero=torch.zeros_like(h1)
        h=torch.stack([h1,zero],-1)
        keep=torch.tensor([[bool(p['keep']),False] for p in ps])[:,None,:]
        target=torch.tensor([[False,bool(p['positive'])] for p in ps])[:,None,:]
        u,v=targeted([p['positive'] for p in ps])
        c=torch.stack([zero,u],-1);y=torch.stack([zero,v],-1)
    return h,c,y,keep,target
def columns(h,c,y,k,t,scale):
    # Same normalization and aggregation as synthetic/run.py:variants, 2 -> 20 candidates.
    a,b,e,_=scale
    return torch.stack([(k*h).sum(-1)/a,-(t*h).sum(-1)/(3*a),
        (t*c).sum(-1)/(3*b),(t*y).sum(-1)/(3*e)],-1)
