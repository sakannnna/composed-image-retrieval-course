"""List pilot products requiring full-component exclusion, without changing the pilot."""
from build import HERE,read,save
from collections import Counter

aliases=read(HERE/'aliases_456.json')
root=aliases['roots'];blocked=set(aliases['blocked'])
p=HERE/'pants4'
ids=read(p/'ids.json')
q=read(p/'queries.json')
counts=Counter(root[k] for k in ids)
preflight=set(read(HERE.parent/'audit/pants4_exclude.json')['pants4'])
assert preflight<=set(ids)
old={k for k in ids if root[k] in blocked}
phash=set(read(HERE.parent/'audit/pants4_phash.json'))
assert preflight<=phash<=set(ids)
preflight_roots={root[j] for j in phash}
cross=old|{k for k in ids if root[k] in preflight_roots}
shared={k for k in ids if counts[root[k]]>1}
within=set()
seen=set()
for k in ids: # ids already sorted by the frozen SKU hash
    if k in cross:continue
    if root[k] in seen:within.add(k)
    seen.add(root[k])
reject=cross|within
save(p/'exclude.json',sorted(reject))
save(p/'within_source.json',sorted(within))
save(p/'exclusion_audit.json',dict(all_views=sorted(old),preflight=sorted(preflight),phash=sorted(phash),
                                   total=sorted(reject),within_source=sorted(within),cross=sorted(cross)))
for name,keys in [('all_views',old),('preflight',preflight),('excluded',reject),('within_pilot_only',within)]:
    print(name,len(keys),'gallery, overlapping queries',len(keys&{r['a'] for r in q}),flush=True)
