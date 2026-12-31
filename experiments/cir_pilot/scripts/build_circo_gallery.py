"""Offline gallery of all 220 public queries, including annotated multi-targets."""
import html
import io
import json
import zipfile
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT/'results/circo'
OUT = RESULT/'展示'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'images').mkdir(exist_ok=True)
    labels = {'image_only':'仅参考图片','text_only':'仅修改文字','equal_image_text':'图文等权融合',
              'lincir':'LinCIR','searle_xl':'SEARLE-XL'}
    data = {k:json.loads((RESULT/f'{k}_rankings.json').read_text(encoding='utf-8')) for k in labels}
    queries = data['lincir']
    needed = {q['reference_img_id'] for q in queries}
    for q in queries: needed.update(q['gt_img_ids'])
    for rows in data.values():
        for r in rows: needed.update(r['top100'][:5])
    with zipfile.ZipFile(ROOT/'data/circo/unlabeled2017.zip') as archive:
        for i in sorted(needed):
            path = OUT/'images'/f'{i}.jpg'
            if path.exists(): continue
            with Image.open(io.BytesIO(archive.read(f'unlabeled2017/{i:012d}.jpg'))) as im:
                im = im.convert('RGB')
                im.thumbnail((280,210))
                im.save(path,quality=85)
    payload = []
    for n,q in enumerate(queries):
        payload.append({k:q[k] for k in ('id','relative_caption','shared_concept','reference_img_id','gt_img_ids','semantic_aspects')} |
                       {'methods':{k:{'top5':data[k][n]['top100'][:5],'ap10':data[k][n]['ap']['10'],
                                      'positive_ranks':data[k][n]['positive_ranks']} for k in labels}})
    metrics = json.loads((RESULT/'metrics.json').read_text())
    table = '<table><tr><th>方法</th><th>mAP@5</th><th>mAP@10</th><th>mAP@25</th><th>mAP@50</th></tr>'
    for k,v in labels.items():
        table += '<tr><td>'+v+'</td>'+''.join(f'<td>{metrics[k]["mAP@"+str(t)]:.2f}</td>' for t in (5,10,25,50))+'</tr>'
    table += '</table>'
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>CIRCO 真实检索结果</title>
<style>body{max-width:1280px;margin:28px auto;padding:0 20px;font:16px/1.6 system-ui;background:#f3f5f8;color:#182634}h1{font-size:28px}table{border-collapse:collapse;background:white}td,th{padding:8px 24px;border-bottom:1px solid #ddd}button,select{font:inherit;padding:6px;margin:4px}select{max-width:min(100%,800px)}.grid{display:flex;gap:12px;flex-wrap:wrap}figure{margin:0;width:200px;background:white;padding:8px;border:2px solid transparent;border-radius:8px}figure.hit{border-color:#187c47}img{width:200px;height:150px;object-fit:contain}figcaption{font-size:13px}.note{color:#526174}section{margin-top:22px}</style>
<h1>CIRCO：参考图片 + 修改文字 → 检索图片</h1>
<p>完整 123,403 张候选图库 · 220 条公开验证查询 · 未训练、未调参 · 本机 RTX 4060</p>
<p class="note">统一标准 CLIP 中心裁剪；非 SEARLE targetpad 原论文配置。绿色框代表命中公开标注的正确图片，未标绿不等于人工认定错误。mAP 数值以百分数展示。</p>
TABLE
<p><button id="prev">上一条</button><select id="query"></select><button id="next">下一条</button></p><main id="content"></main>
<script>const data=PAYLOAD,labels=LABELS;const sel=document.getElementById('query');
for(const q of data){const o=document.createElement('option');o.value=q.id;o.textContent=`查询 ${q.id}：${q.relative_caption}`;sel.append(o)}
function card(id,label,hit=false){const f=document.createElement('figure');if(hit)f.className='hit';const im=document.createElement('img');im.src=`images/${id}.jpg`;im.alt=label;const c=document.createElement('figcaption');c.textContent=label;f.append(im,c);return f}
function render(){const q=data[sel.selectedIndex],root=document.getElementById('content');root.replaceChildren();let h=document.createElement('h2');h.textContent=q.relative_caption;root.append(h);let p=document.createElement('p');p.textContent=`共同概念（仅展示，未额外输入模型）：${q.shared_concept}；标注类别：${q.semantic_aspects.join(', ')}`;root.append(p);let grid=document.createElement('div');grid.className='grid';grid.append(card(q.reference_img_id,'参考图片'));for(const g of q.gt_img_ids)grid.append(card(g,`标注正确图片 ${g}`,true));root.append(grid);for(const [k,label]of Object.entries(labels)){const m=q.methods[k],s=document.createElement('section'),h=document.createElement('h3');h.textContent=`${label} · AP@10 ${(m.ap10*100).toFixed(2)} · 正确图片完整排名 ${m.positive_ranks.join(', ')}`;s.append(h);const g=document.createElement('div');g.className='grid';m.top5.forEach((id,i)=>g.append(card(id,`第 ${i+1} 名 · ${id}`,q.gt_img_ids.includes(id))));s.append(g);root.append(s)}}
sel.onchange=render;document.getElementById('prev').onclick=()=>{sel.selectedIndex=(sel.selectedIndex+data.length-1)%data.length;render()};document.getElementById('next').onclick=()=>{sel.selectedIndex=(sel.selectedIndex+1)%data.length;render()};render();</script></html>'''
    page = page.replace('TABLE',table).replace('PAYLOAD',json.dumps(payload,ensure_ascii=False).replace('</','<\\/')).replace('LABELS',json.dumps(labels,ensure_ascii=False))
    (OUT/'index.html').write_text(page,encoding='utf-8')
    print('GALLERY',OUT,'queries',len(payload),'thumbnails',len(needed))


if __name__ == '__main__': main()
