"""How many of our exact shoe pairs were also human comparison pairs? CPU only."""
from build import *
import numpy as np
import struct

def matlab_ordered(name):
    # Decode the four real-valued MATLAB v5 matrices shipped in this pinned metadata ZIP.
    with zipfile.ZipFile(HERE/'ut-zap50k-data.zip') as z:
        raw=z.read('ut-zap50k-data/'+name)
    assert raw[:6]==b'MATLAB' and raw[126:128]==b'IM'
    typ,n=struct.unpack_from('<II',raw,128)
    assert typ==15
    b=zlib.decompress(raw[136:136+n])
    assert struct.unpack_from('<II',b,32)==(1,4)
    off=48+(struct.unpack_from('<I',b,44)[0]+7)//8*8
    for f in range(1,5):
        typ,size=struct.unpack_from('<II',b,off)
        assert typ==14
        rows,columns=struct.unpack_from('<II',b,off+32)
        typ,length=struct.unpack_from('<II',b,off+48)
        assert columns==6 and typ==9 and length==rows*columns*8
        arr=np.frombuffer(b,dtype='<f8',offset=off+56,count=rows*columns).reshape(columns,rows).T
        assert (arr[:,2]==f).all() and arr[:,:2].min()>=1 and arr[:,:2].max()<=50025
        yield arr
        off+=size+8
    assert off==len(b)

def analyze():
    d=HERE/'zapval'
    data=metadata();order=list(data)
    selected={tuple(sorted((r['a'],t['target']))) for r,t in zip(read(d/'queries.json'),read(d/'labels.json'))}
    info={}
    for file in ['zappos-labels.mat','zappos-labels-fg.mat']:
        labels=np.concatenate(list(matlab_ordered(file)))
        groups={tuple(sorted([order[int(i)-1],order[int(j)-1]])) for i,j in labels[:,:2]}
        same_brand=sum(data[i]['Brand']==data[j]['Brand'] for i,j in groups)
        same_color=sum(signature(data[i],'Closure')==signature(data[j],'Closure') for i,j in groups)
        same_product=sum(data[i]['ProductID']==data[j]['ProductID'] for i,j in groups)
        info[file]=dict(comparison_rows=len(labels),unique_unordered_pairs=len(groups),
                        same_brand=same_brand,same_product_id=same_product,same_B_reference_constraints=same_color,
                        overlap_with_selected=[list(x) for x in sorted(groups&selected)])
    save(d/'relative_annotations.json',info)
    print(info)
if __name__=='__main__':analyze()
