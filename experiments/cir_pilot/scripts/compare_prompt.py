"""Exploratory controls on the frozen diagnostic subset. No answers passed to the model."""
from compare_trace import *
def main():
    names,paths,sub=design()
    imgs={n:Image.open(p).convert('RGB') for n,p in zip(names,paths)}
    m=Probe()
    prompts=[SAME.format(F[1]),SAME.format(F[1]).replace('the same in both photos','different between the two photos'),
        'In each photo, classify the small object relative to the furniture as left, right, on top, or underneath. Are the two positions the same? Ignore object identity and furniture type. Answer Yes or No only.',
        'In each photo, classify the small object relative to the furniture as left, right, on top, or underneath. Are the two positions different? Ignore object identity and furniture type. Answer Yes or No only.']
    jobs=[((k,i,j),[imgs[u],imgs[v]],t) for k,t in enumerate(prompts) for i,(a,b,f,_,_) in enumerate(sub) if f for j,(u,v) in enumerate([(a,b),(b,a)])]
    vals=list(m.batch(jobs))
    assert len(vals)==384
    save(DEST/'prompt.json',dict(prompts=prompts,values=vals))
if __name__=='__main__':main()
