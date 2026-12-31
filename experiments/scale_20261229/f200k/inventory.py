"""Read cached one-MiB Parquet footers, without redownloading whole shards."""
import csv
from collections import Counter
import pyarrow.parquet as pq
import requests
from fetch import HERE, FILES, URL, path

def inspect(i):
    info=FILES[i]
    p=path(i)
    if not p.exists():
        p=HERE/f'{i}.footer'
        size=info['size']
        start=size-1048576
        if not p.exists():
            response=requests.get(URL+info['path'],headers={'Range':f'bytes={start}-{size-1}'},timeout=(15,60))
            assert response.status_code==206 and response.headers['Content-Range']==f'bytes {start}-{size-1}/{size}'
            assert len(response.content)==1048576 and response.content.endswith(b'PAR1')
            p.write_bytes(response.content)
        assert p.stat().st_size==1048576
    m=pq.ParquetFile(p).metadata
    counts=Counter()
    for j in range(m.num_row_groups):
        col=m.row_group(j).column(2)
        assert col.path_in_schema=='category1'
        st=col.statistics
        label=st.min if st.min==st.max else st.min+'..'+st.max
        counts[label]+=1
    return dict(shard=i,bytes=info['size'],views=m.num_rows,row_groups=m.num_row_groups,
                row_groups_by_category_range=' | '.join(f'{k} {v}' for k,v in counts.items()))

if __name__=='__main__':
    stats=[inspect(i) for i in range(len(FILES))]
    with (HERE/'inventory.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(stats[0]))
        w.writeheader();w.writerows(stats)
