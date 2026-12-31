"""Offline comparison of any two methods. Reuse the prior gallery viewer's CSS."""
from recall_index import *
names={'lin':'LinCIR','magic':'MagicLens','rrf':'双路排名融合','alternate':'交替取图','equal':'标准化分数融合','attr':'只看属性（缺失用 LinCIR）','lin_attr':'LinCIR ＋ 属性','lin_image':'LinCIR ＋ 整图','rrf_attr':'双路 ＋ 属性','rrf_image':'双路 ＋ 整图','rrf_shift':'双路 ＋ 错配属性'}
for k in ['lin','magic','rrf','rrf_attr','equal']:
    for suffix,title in [('paired','配对'),('keep','保留'),('joint','联合')]:
        names[k+'_'+suffix]=names[k]+' → '+title+'重排'
rows=read(D/'rows.json');counts=read(D/'summary.json')['counts']
assert set(names)==set(counts)
base=Path(__file__).with_name('top20_template.html').read_text(encoding='utf-8-sig')
start=base.split('<main>')[0].replace('从 5,241 件上衣里找出那一件','同样 20 个名额，谁能找到目标？')
data=json.dumps(dict(names=names,rows=rows,counts=counts),ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
body=Path(__file__).with_name('recall_view.html').read_text(encoding='utf-8-sig')
(D/'index.html').write_text(start+body.replace('__DATA__',data),encoding='utf8')

