"""Render the finished 12-scene pilot and release its labelled image triplets."""
import base64
import io
import json
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/new_edit_pilot_12"
OUT = ROOT / "results/新场景12组_20261124"
STATES = ("ref","add","replace_a","replace_b")


def read(p):
    return json.loads(p.read_bytes())


def picture(sid,state):
    return DATA / "images" / f"{sid}_{state}.jpg"


def inline_photo(path,caption):
    with Image.open(path) as im:
        im.thumbnail((450,450),Image.Resampling.LANCZOS)
        buf=io.BytesIO()
        im.save(buf,format="JPEG",quality=85)
    source=base64.b64encode(buf.getvalue()).decode("ascii")
    return f'<figure><img alt="{escape(caption)}" loading="lazy" src="data:image/jpeg;base64,{source}"><figcaption>{escape(caption)}</figcaption></figure>'


def table(headers, body):
    hd="".join("<th>"+escape(str(x))+"</th>" for x in headers)
    rows="".join("<tr>"+"".join("<td>"+escape(str(x))+"</td>" for x in row)+"</tr>" for row in body)
    return f'<div class="scroll"><table><thead><tr>{hd}</tr></thead><tbody>{rows}</tbody></table></div>'


def winner(scores):
    order=sorted(range(len(scores)),key=scores.__getitem__,reverse=True)
    return order[0] if scores[order[0]]>scores[order[1]] else -1


def run():
    scenes=read(DATA/"scenes.json")
    qc=read(DATA/"visual_review.json")
    ret=read(OUT/"模型逐题结果.json")
    probe=read(OUT/"原图库迁移与对象核验.json")
    shortlist=read(OUT/"原图库前十重排.json")
    panels=[]
    manifest=[]
    synthetic={(r["scene"],r["target"]):winner(r["scores"]) for r in ret["rows"] if r["mode"]=="synthetic" and r["phrasing"]==0}
    rules={(r["scene"],r["target"]):r for r in probe["new_object_rule"]}
    for i,s in enumerate(scenes):
        sid=s["id"]
        a,b,c=s["objects_zh"]
        zh=[f"加上{c}，保留{a}和{b}",f"把{a}换成{c}",f"把{b}换成{c}"]
        images=[inline_photo(picture(sid,state),cap) for state,cap in zip(STATES,["参考图",*zh],strict=True)]
        reference=f"images/{sid}_ref.jpg"
        candidates=[f"images/{sid}_{k}.jpg" for k in STATES[1:]]
        for k,z in enumerate(zh):
            manifest.append({"scene":sid,"reference_image":reference,"candidate_images":candidates,"target_image":candidates[k],
                             "instruction_zh":z,"instruction_en":ret["standard_phrases"][3*i+k],
                             "alternate_en":ret["alternate_phrases"][3*i+k]})
        def chosen(k):
            return "并列" if k<0 else ["添加",f"替换{a}",f"替换{b}"][k]
        rows=[]
        for k in range(3):
            w=winner(rules[sid,k]["disappearance"])
            old=synthetic[sid,k]
            rows.append((zh[k],chosen(old)+(" ✓" if old==k else " ×"),chosen(w)+(" ✓" if w==k else " ×")))
        panels.append(f'<section id="{sid}"><h2><small>{sid}</small>{s["scene"]}上的{c}</h2><div class="photos">{"".join(images)}</div>'
                      f'<p>{escape(qc[sid]["note"])}</p><details><summary>三条指令分别选中了哪张图</summary>{table(["指令","加入合成图的微调","对象核验"],rows)}</details></section>')
    (DATA/"样本清单.json").write_text(json.dumps({"origin":"Synthetic four-state contact sheets, split into individual photographs. Visual quality checked by the assistant.",
                     "usage":"Exploratory training pool; this pilot is already observed. No phone-photo final test scenes included.","queries":manifest},
                     ensure_ascii=False,indent=2),encoding="utf8")
    board=Image.new("RGB",(1300,400),"#f6f4ee")
    draw=ImageDraw.Draw(board)
    heading=ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc",34)
    font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",23)
    draw.text((23,11),"同一张书桌，三种不同的修改",font=heading,fill="#20483d")
    for i,(state,label) in enumerate(zip(STATES,["参考图","添加钥匙","用钥匙替换杯子","用钥匙替换书"],strict=True)):
        with Image.open(picture("S01",state)) as im:
            thumb=ImageOps.contain(im,(305,267))
        x=21+i*319
        board.paste(thumb,(x+(305-thumb.width)//2,68))
        draw.text((x+18,348),label,font=font,fill="#233a33")
    board.save(OUT/"书桌与钥匙.jpg",quality=90)
    numbers=[]
    names={"original":"原版 LinCIR","ordinary":"原有普通微调","sibling":"原有同图负例微调","replay":"等量旧题训练","synthetic":"加入合成图训练"}
    for mode,title in names.items():
        r=ret["summary"][mode]["0"]
        numbers.append((title,f'{r["single"]}/36',f'{r["all_three"]}/12',f'{ret["summary"][mode]["1"]["single"]}/36'))
    for method,title in (("presence","只检查新物体¹"),("disappearance","再检查旧物体消失¹")):
        hits=[winner(v[method])==k for (_,k),v in rules.items()]
        groups=sum(all(winner(rules[s["id"],k][method])==k for k in range(3)) for s in scenes)
        numbers.append((title,f'{sum(hits)}/36',f'{groups}/12',"—"))
    sources=probe["macir_object_rule"]
    ma_double={role:sum(r["add"][role][0]>r["add"][role][1] and r["replace"][role][1]>r["replace"][role][0] for r in sources) for role in ("presence","disappearance")}
    old=shortlist["summary"]
    both=probe["transfer"]
    transfer_rows=[
        ("原版 LinCIR","1/79",f'{old["baseline"]["r1"]}/1621',f'{old["baseline"]["r10"]}/1621'),
        ("等量旧题训练",f'{both["replay"]["both"]}/79',f'{both["replay"]["r1"]}/1621',f'{both["replay"]["r10"]}/1621'),
        ("加入全部 12 组合成图训练",f'{both["synthetic"]["both"]}/79',f'{both["synthetic"]["r1"]}/1621',f'{both["synthetic"]["r10"]}/1621'),
        ("只检查新物体¹",f'{ma_double["presence"]}/79',f'{old["presence"]["r1"]}/1621',f'{old["presence"]["r10"]}/1621'),
        ("再检查旧物体消失¹",f'{ma_double["disappearance"]}/79',f'{old["disappearance"]["r1"]}/1621',f'{old["disappearance"]["r10"]}/1621')]
    scores=table(["方法","逐题首选","整组三题全对","换一种说法的逐题首选"],numbers)
    ma_table=table(["方法","两图两题都对","全库检索首位命中","前十命中"],transfer_rows)
    by_op=shortlist["eligible_by_operation"]
    diagnostic=(f'按操作回看，可解析的 {by_op["replace"]["n"]} 条替换题首位命中从 {by_op["replace"]["baseline_r1"]} 升到 {by_op["replace"]["signed_r1"]}，'
                f'而 {by_op["add"]["n"]} 条添加题从 {by_op["add"]["baseline_r1"]} 降到 {by_op["add"]["signed_r1"]}。'
                f'如果只重排替换题、保留其他题的原排名，首位命中为 {old["replace_only_posthoc"]["r1"]}/1621。此分法来自看完结果后的诊断，尚待独立验证。')
    nav=" ".join(f'<a href="#{s["id"]}">{escape(s["scene"])}</a>' for s in scenes)
    html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>新场景试验 · 添加与替换</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#f6f5f0;color:#203d35;font:16px/1.65 "Microsoft YaHei",system-ui,sans-serif}}main{{max-width:1360px;margin:auto;padding:36px clamp(14px,4vw,58px)}}header{{border-top:5px solid #21755d;padding:16px 0 20px}}h1{{font-size:clamp(30px,4vw,50px);margin:4px 0 12px;line-height:1.25}}p{{max-width:92ch;margin:9px 0}}h2{{font-size:25px;margin:4px 0 12px}}h2 small{{font-size:15px;margin-right:12px;color:#4a7667}}section{{border-top:1px solid #bdcac1;padding:24px 0}}.photos{{display:grid;gap:10px;grid-template-columns:repeat(4,1fr)}}figure{{margin:0;border:1px solid #d5ddd4;border-radius:8px;overflow:hidden;background:white}}img{{width:100%;display:block;aspect-ratio:1;object-fit:contain}}figcaption{{padding:7px 10px;font-weight:600}}summary,a{{color:#05644c;cursor:pointer}}nav{{margin-top:15px;display:flex;flex-wrap:wrap;gap:7px}}nav a{{text-decoration:none;background:#e2ece4;border-radius:4px;padding:3px 9px}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;white-space:nowrap}}td,th{{text-align:left;padding:6px 10px;border-bottom:1px solid #d8e0d8}}th{{background:#e6ece5}}details{{margin:10px 0}}.note{{color:#50665b;font-size:14px}}@media(max-width:650px){{.photos{{grid-template-columns:repeat(2,1fr)}}figcaption{{font-size:14px}}}}</style>
<main><header><h1>换一句指令，模型会换一张图吗？</h1><p>12 个新合成场景，每组一张参考图和三张候选。所有候选都含同一种新物体。模型需要判断原来的哪件物品应该保留、哪件应该消失。</p><nav>{nav}</nav></header>
<section><h2>12 组新图上的表现</h2>{scores}
<p>训练对照沿用相同的 292 条 MA-CIR 开发查询、初始化和步数。按场景分三折，各用 8 组的 24 条指令训练、在另外 4 组测试；对照用 24 条相同操作类型的旧题代替，结果合并到 12 个场景。两种英文问法独立打分，只有第一种问法用于训练。实验取一个固定种子。</p>
<p class="note">¹ 两行的添加题都匹配新物体并比较候选与参考图的视觉相似度。替换题先只匹配新物体，再减去候选与待移除物体的匹配分。用冻结的 CLIP 和题目中的物体词，未调整权重。两行只验证了标准问法。S10 的添加图存在位置漂移，去掉该场景后，对象核验在剩余 33 条指令上全对。</p></section>
<section><h2>回到原来的 MA-CIR 图库</h2>{ma_table}
<p>79 对来自此前已观察的 22 个场景，只比较各自两个已知候选，存在重复图对。右两列从 2,298 张图检索，两个核验方法在原版 LinCIR 的前十中对可解析的 {shortlist["eligible"]} 条添加或替换查询重新排序，其余仍按原排名。纯微调两行直接检索全库。正式实拍测试尚待采集。</p><p><strong>误差来自哪类操作？</strong> {diagnostic}</p></section>
<h2>逐组看图</h2>{"".join(panels)}</main></html>'''
    (OUT/"看图与结果.html").write_text(html,encoding="utf8")


if __name__=="__main__":
    run()
