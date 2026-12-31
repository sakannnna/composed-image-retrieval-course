"""Post-hoc analysis only. Order annotations are not model inputs."""
from open_attribute import read,save,OUT
from attribute_eval import pred
z=read(OUT/'chinese.json')
order='KK CK CC CK CC CC CC KK KC KK KK KK'.replace(' ','')
assert len(z['requests'])==len(order)==24
result={}
for key in 'KC':
    rows=[r for code,q in zip(order,z['requests']) if code==key for r in q['rows']]
    result[key]=dict(n=len(rows),direct=sum(pred(r['direct'])==r['gold'] for r in rows),
                     single=sum(pred(r['single'])==r['gold'] for r in rows),
                     reversed=sum(pred([-v for v in r['single']])==r['gold'] for r in rows))
for m in ['single','direct']:
    assert sum(v[m] for v in result.values())==z['summary'][m]['3']
from attribute_live import change_first
result['exploratory']={}
for n in [2,3]:
    result['exploratory'][str(n)]=sum(pred([(-v if change_first(q['request']) else v) for v in r['single'][:n]])==r['gold'] for q in z['requests'] for r in q['rows'])
result['flipped']=[q['request'] for q in z['requests'] if change_first(q['request'])]
print(result)
save(OUT/'order.json',result)

