from transfer_rank import *
names={'direct':'直接融合','full':'双路学习重排','no_attr':'去掉属性','no_gap':'去掉显式分歧','scores':'仅用两路分数与排名'}
rows=read(OUT/'rows.json');counts=read(OUT/'summary.json')['counts']
for r in rows:r['caps']=[r['text']]
titles={r['id']:r['title'] for r in read(EXT/'products.json')}
base=Path(__file__).with_name('top20_template.html').read_text(encoding='utf-8-sig')
head=base.split('<main>')[0].replace('从 5,241 件上衣里找出那一件','从上衣到裤装，重排还能胜过直接融合吗？').replace('FashionIQ · 1,851 条原始描述 · 自然召回前 20 名',f'Fashion200K · 3,072 件裤装 · {len(rows)} 条标题替换指令')
body=Path(__file__).with_name('transfer_view.html').read_text(encoding='utf-8-sig')
data=json.dumps(dict(names=names,rows=rows,counts=counts,titles=titles),ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
(OUT/'index.html').write_text(head+body.replace('__N__',str(len(rows))).replace('__DATA__',data),encoding='utf8')
