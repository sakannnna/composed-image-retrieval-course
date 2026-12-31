"""Create a self-contained offline results browser with local thumbnails."""
import collections
import hashlib
import html
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
LABELS = {'image_only': '仅参考图片', 'text_only': '仅修改文字', 'equal_image_text': '图文等权融合',
          'lincir': 'LinCIR', 'searle_xl': 'SEARLE-XL'}


def main():
    folder = ROOT/'results/pilot'
    run = json.loads((folder/'run.json').read_text(encoding='utf-8'))
    metrics = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
    audit = json.loads((ROOT/'results/data_audit.json').read_text(encoding='utf-8'))
    root = Path(audit['dataset_root'])
    methods = list(metrics)
    predictions = {m: json.loads((folder/f'{m}_rankings.json').read_text(encoding='utf-8')) for m in methods}
    rows = []
    for i, q in enumerate(predictions[methods[0]]):
        row = {k:q[k] for k in ('query_id','relative_caption','reference_image','target_image','condition_type','composition_type')}
        row['methods'] = {m:{'rank':predictions[m][i]['target_rank'], 'top5':predictions[m][i]['top100'][:5]} for m in methods}
        a, b = row['methods'].get('lincir'), row['methods'].get('searle_xl')
        row['bucket'] = ('both' if a['rank']==1 and b['rank']==1 else 'lincir' if a['rank']==1 else 'searle' if b['rank']==1 else 'neither') if a and b else 'other'
        rows.append(row)
    rows.sort(key=lambda r:r['query_id'])
    selected = []
    for bucket, count in [('both',2), ('lincir',3), ('searle',3), ('neither',4)]:
        selected += [r['query_id'] for r in rows if r['bucket']==bucket][:count]
    for row in rows:
        if len(selected) >= 12:
            break
        if row['query_id'] not in selected:
            selected.append(row['query_id'])
    out = ROOT/'results/展示'
    thumbs = out/'images'
    thumbs.mkdir(parents=True, exist_ok=True)
    images = set()
    for q in rows:
        images.update((q['reference_image'],q['target_image']))
        for m in methods:
            images.update(p['image'] for p in q['methods'][m]['top5'])
    # Stable names prevent an expanded method/image list from reusing a numbered
    # thumbnail belonging to a different source image.
    thumbmap = {name:f'images/{hashlib.sha256(name.encode("utf-8")).hexdigest()[:20]}.jpg'
                for name in sorted(images)}
    for name, relative in thumbmap.items():
        target = out/relative
        if not target.exists():
            with Image.open(root/'images'/name) as im:
                im = im.convert('RGB')
                im.thumbnail((640,480), Image.Resampling.LANCZOS)
                im.save(target,quality=87)
    payload = {'rows':rows,'methods':methods,'labels':LABELS,'metrics':metrics,'run':run,'images':thumbmap,'selected':selected}
    template = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>组合图像检索 · 首次实跑</title>
<style>
:root{font-family:system-ui,"Microsoft YaHei",sans-serif;color:#182838;background:#f1f4f7;font-size:15px}*{box-sizing:border-box}body{margin:0}header{background:#122d42;color:white;padding:28px max(24px,calc((100vw - 1260px)/2));}header small{color:#a6cfdf;letter-spacing:2px}h1{font-size:29px;margin:8px 0}p{line-height:1.7}header p{color:#c6d8e3;margin:6px 0}main{max-width:1300px;margin:auto;padding:24px}.notice{border-left:4px solid #d99d42;background:#fff6e5;padding:12px 16px;margin-bottom:18px;line-height:1.7}.stats{display:grid;grid-template-columns:repeat(5,1fr);gap:12px}.stat{background:#fff;padding:16px;border-radius:10px}.stat b{display:block;font-size:29px;color:#147384;margin-top:8px}.stat small{color:#637587}.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:22px 0}select,button{font:inherit;border:1px solid #cbd4dc;padding:10px;border-radius:6px;background:white}button{cursor:pointer}#query{min-width:340px}.panel{background:white;border-radius:12px;padding:20px;margin-bottom:18px}h2{font-size:20px;margin:0 0 14px}.queryhead{display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap}.tags{color:#516779;font-size:13px}.inputs{display:grid;grid-template-columns:1fr 1fr;gap:20px;max-width:900px;margin:auto}.inputs img{width:100%;height:250px;object-fit:contain;background:#f6f8fa;border-radius:8px}.inputs figcaption{padding:8px 0;color:#516779}.method{display:grid;grid-template-columns:135px repeat(5,minmax(0,1fr));gap:10px;margin:12px 0;align-items:start}.method h3{font-size:16px;margin:8px 0}.method small{color:#5e7283}.candidate{border:2px solid transparent;border-radius:7px;overflow:hidden;background:#f6f8fa}.candidate.hit{border-color:#169c76;background:#e6f7ef}.candidate img{width:100%;height:145px;object-fit:contain;display:block}.candidate span{display:block;padding:6px;font-size:12px;color:#486071}.methodsummary{line-height:1.8}.footer{color:#637587;font-size:13px;line-height:1.7}figure{margin:0}.caption{font-size:18px;color:#0d6176;margin:8px 0 20px}.listnote{color:#637587;font-size:13px}a{color:#147384}@media(max-width:900px){.stats{grid-template-columns:repeat(2,1fr)}.method{grid-template-columns:100px repeat(5,minmax(100px,1fr));overflow:auto}.inputs img{height:180px}#query{min-width:200px;max-width:100%}}
</style>
<header><small>COMPOSED IMAGE RETRIEVAL · DEVELOPMENT PILOT</small><h1>参考图片 + 修改要求，模型找回了什么？</h1><p>MA-CIR 首次实跑 · 100 条固定开发查询 · 完整候选图库 · 公开预训练权重</p></header>
<main><div class="notice"><b>这是本机真实预测的离线回放。</b>分数仅对应预先固定的开发试跑样本，不是全量基准成绩。绿色边框表示命中数据集指定目标，其他图片未在本页面逐一人工判定。SEARLE-XL 使用与 LinCIR 相同的标准 CLIP 预处理。</div><section class="stats" id="stats"></section>
<div class="controls"><label>筛选 <select id="filter"><option value="selected">精选成功与失败案例</option><option value="all">全部 100 条查询</option><option value="both">两种论文方法都命中</option><option value="lincir">仅 LinCIR 命中</option><option value="searle">仅 SEARLE-XL 命中</option><option value="neither">两者都未命中首位</option></select></label><select id="query"></select><button id="prev">上一条</button><button id="next">下一条</button></div>
<section class="panel"><div class="queryhead"><h2 id="title"></h2><span class="tags" id="tags"></span></div><div class="caption" id="caption"></div><div class="inputs"><figure><img id="reference" alt="参考图片"><figcaption>参考图片：需要结合文字理解</figcaption></figure><figure><img id="target" alt="数据集指定目标"><figcaption>数据集指定目标：用于计算排名</figcaption></figure></div></section>
<section class="panel"><h2>各方法前五名</h2><p class="listnote">排名表示指定目标在完整图库中的位置，已排除参考图片本身。模型没有生成新图片。</p><div id="results"></div></section>
<p class="footer" id="footer"></p></main>
<script>const D=__DATA__;
const $=id=>document.getElementById(id);let filtered=[];
const stats=$('stats');D.methods.forEach(m=>{const el=document.createElement('div');el.className='stat';el.innerHTML='<span>'+D.labels[m]+'</span><b>'+D.metrics[m].overall['R@1'].toFixed(1)+'%</b><small>目标排在首位 · R@1</small>';stats.append(el)});
function populate(){const f=$('filter').value;filtered=D.rows.filter(q=>f==='all'||(f==='selected'?D.selected.includes(q.query_id):q.bucket===f));$('query').replaceChildren();filtered.forEach(q=>{let o=document.createElement('option');o.value=q.query_id;o.textContent='#'+q.query_id+' · '+q.condition_type+' · '+q.composition_type;$('query').append(o)});render()}
function render(){const q=filtered.find(q=>q.query_id===Number($('query').value));if(!q){$('title').textContent='此类别暂无查询';$('results').replaceChildren();return}$('title').textContent='查询 #'+q.query_id;$('tags').textContent=q.condition_type+' / '+q.composition_type;$('caption').textContent=q.relative_caption;$('reference').src=D.images[q.reference_image];$('target').src=D.images[q.target_image];$('results').replaceChildren();D.methods.forEach(m=>{let row=document.createElement('div');row.className='method';let info=document.createElement('div');info.className='methodsummary';let h=document.createElement('h3');h.textContent=D.labels[m];info.append(h);let t=document.createElement('small');t.textContent='目标排名：'+q.methods[m].rank;info.append(t);row.append(info);q.methods[m].top5.forEach((p,i)=>{let card=document.createElement('div');card.className='candidate'+(p.image===q.target_image?' hit':'');let img=document.createElement('img');img.src=D.images[p.image];img.alt='第'+(i+1)+'名';img.title=p.image;let label=document.createElement('span');label.textContent='#'+(i+1)+(p.image===q.target_image?' · 标注目标':'');card.append(img,label);row.append(card)});$('results').append(row)})}
$('filter').onchange=populate;$('query').onchange=render;$('prev').onclick=()=>{$('query').selectedIndex=Math.max(0,$('query').selectedIndex-1);render()};$('next').onclick=()=>{$('query').selectedIndex=Math.min(filtered.length-1,$('query').selectedIndex+1);render()};$('footer').textContent='图库 '+D.run.gallery_size+' 张，每条查询排除其参考图后检索 '+D.run.gallery_candidates_per_query+' 张。预留的 '+__HOLDOUT__+' 条查询未用于本轮模型评价。使用 '+D.run.gpu+'，批量 '+D.run.encoding_timing.batch_size+'，首轮图库编码 '+D.run.encoding_timing.gallery_wall_seconds.toFixed(1)+' 秒。';populate();</script></html>'''
    page = template.replace('__DATA__',json.dumps(payload,ensure_ascii=False).replace('</','<\\/')).replace('__HOLDOUT__',str(audit['heldout_queries']))
    (out/'index.html').write_text(page,encoding='utf-8')
    (folder/'selected_cases.json').write_text(json.dumps({'selection':'deterministic query-id order within both-correct / one-correct / neither-correct buckets, then fill to 12','query_ids':selected},indent=2),encoding='utf-8')
    # A static contact sheet makes the same real cases viewable without JavaScript.
    font_path='C:/Windows/Fonts/msyh.ttc'
    font=ImageFont.truetype(font_path,22)
    small=ImageFont.truetype(font_path,17)
    for number,qid in enumerate(selected,1):
        q=next(q for q in rows if q['query_id']==qid)
        width=1500; top=390; row_h=170
        canvas=Image.new('RGB',(width,top+len(methods)*row_h+35),'#f0f4f7')
        draw=ImageDraw.Draw(canvas)
        draw.text((25,18),f"MA-CIR 开发试跑 · 查询 {qid} · {q['condition_type']} / {q['composition_type']}",font=font,fill='#173348')
        # Captions here are short enough to wrap by measured pixel width.
        words=q['relative_caption'].split(); lines=['']
        for word in words:
            attempt=(lines[-1]+' '+word).strip()
            if draw.textlength(attempt,font=font)>1430: lines.append(word)
            else: lines[-1]=attempt
        for i,line in enumerate(lines): draw.text((25,55+i*28),line,font=font,fill='#156479')
        for name,label,x in [(q['reference_image'],'参考图片',320),(q['target_image'],'数据集指定目标',850)]:
            with Image.open(out/thumbmap[name]) as im: tile=ImageOps.contain(im,(380,245))
            canvas.paste(tile,(x+(380-tile.width)//2,115+(245-tile.height)//2))
            draw.text((x,85),label,font=small,fill='#334f62')
        for mi,m in enumerate(methods):
            y=top+mi*row_h
            draw.text((18,y+15),LABELS[m],font=small,fill='#173348')
            draw.text((18,y+45),f"目标排名 {q['methods'][m]['rank']}",font=small,fill='#536d7d')
            for j,p in enumerate(q['methods'][m]['top5']):
                x=180+j*260
                with Image.open(out/thumbmap[p['image']]) as im: tile=ImageOps.contain(im,(244,127))
                canvas.paste(tile,(x+(244-tile.width)//2,y+(127-tile.height)//2))
                if p['image']==q['target_image']:
                    draw.rectangle((x-2,y-2,x+246,y+130),outline='#119974',width=4)
                draw.text((x,y+132),f"#{j+1}"+(' 标注目标' if p['image']==q['target_image'] else ''),font=small,fill='#536d7d')
        draw.text((20,canvas.height-28),'真实预测离线回放；绿色框仅表示命中指定目标；并非全量基准成绩。',font=small,fill='#536d7d')
        canvas.save(out/f'case_{number:02d}_q{qid}.jpg',quality=92)
    print('CREATED',out/'index.html','thumbnails',len(images),'selected',selected,flush=True)


if __name__=='__main__':
    main()
