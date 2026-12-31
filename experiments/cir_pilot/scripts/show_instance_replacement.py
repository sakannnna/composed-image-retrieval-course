"""Build a standalone visual readout of the same-category replacement checks."""
import base64
from functools import lru_cache
from html import escape
import io
import json

from PIL import Image, ImageDraw, ImageFont, ImageOps

from instance_edit_data import DATA, OUT, ROOT, load

MA = ROOT/"data/MACIR_dataset/images"
SIDE = {"left":"左","right":"右","top":"上","bottom":"下"}
NAMES = {"strong":"原完整系统","global":"加强全图核验","halves":"按半幅核验","anchored":"按实例位置核验",
         "named_only":"仅对明确方位题启用","wrong_side":"反接两侧窗口"}


@lru_cache(maxsize=512)
def thumbnail(path, boxes=()):
    with Image.open(path) as im:
        view=im.convert("RGB")
    view.thumbnail((465,360),Image.Resampling.LANCZOS)
    if boxes:
        draw=ImageDraw.Draw(view)
        for b,color in zip(boxes,("#0066dd","#ff8b13"),strict=True):
            coords=tuple(round(v*(view.width-1 if i%2==0 else view.height-1)) for i,v in enumerate(b))
            draw.rectangle(coords,outline=color,width=3)
    buf=io.BytesIO()
    view.save(buf,format="JPEG",quality=85,optimize=True)
    return "data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")


def fig(path,caption,boxes=()):
    return f'<figure><img src="{thumbnail(path,boxes)}" alt="{escape(caption)}" loading="lazy"><figcaption>{escape(caption)}</figcaption></figure>'


def table(headers, rows):
    th="".join(f"<th>{escape(str(t))}</th>" for t in headers)
    body="".join("<tr>"+"".join(f"<td>{escape(str(t))}</td>" for t in row)+"</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def example_figure(paths):
    paper=Image.new("RGB",(1280,416),"#f6f5ef")
    draw=ImageDraw.Draw(paper)
    bold=ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc",33)
    regular=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",20)
    draw.text((25,10),"两只纸杯的中心都在右半幅，究竟要换哪一个？",font=bold,fill="#1b3e35")
    draw.text((26,61),"原系统在两条指令下都选了添加图。按两只杯子的相对位置核验后，两条都选对。",font=regular,fill="#4a625a")
    for i,(p,title) in enumerate(zip(paths,("参考图","只加草莓，两个纸杯都在","左边的纸杯换成草莓","右边的纸杯换成草莓"),strict=True)):
        with Image.open(p) as im:
            im=ImageOps.contain(im.convert("RGB"),(296,253))
        x=23+i*313
        paper.paste(im,(x+(296-im.width)//2,104))
        draw.text((x+7,369),title,font=regular,fill="#1b3e35")
    paper.save(OUT/"两个纸杯的替换结果.jpg",quality=93)


def main():
    summary=load(OUT/"summary.json")
    groups=summary["holdout"]["groups"]
    real=groups["all"]["methods"]
    s=summary["new"]
    scenes=load(DATA/"scenes.json")+load(DATA/"offset_scenes.json")
    review=load(DATA/"visual_review.json")
    prov=load(DATA/"board_provenance.json")
    changes=load(OUT/"changes_holdout.json")
    notes=load(OUT/"逐图解读.json")
    assert {str(c["qid"]) for c in changes}==set(notes)
    pick=[DATA/"images"/name for name in prov["I10"]["images_in_board_order"]]
    example_figure(pick)
    synthetic=[]
    for scene in scenes:
        sid=scene["id"];old,new=scene["old_zh"],scene["new_zh"]
        items=s["details"][sid]
        directions=[SIDE[r["side"]] for r in items]
        label=["参考图","仅添加"+new,*[f"{d}边的{old}换成{new}" for d in directions]]
        names=prov[sid]["images_in_board_order"]
        images=[DATA/"images"/n for n in names]
        pic="".join(fig(p,l) for p,l in zip(images,label,strict=True))
        winners=[]
        for i,r in enumerate(items):
            def prediction(k):
                found=r["methods"][k]["winner"]
                return label[names.index(found)] + (" ✓" if found==r["answer"] else " ×") if found else "并列"
            winners.append((label[2+i],prediction("strong"),prediction("halves"),prediction("anchored")))
        bx=tuple(tuple(v) for v in items[0]["boxes"])
        table_new=table(["指令","原系统首选","加半幅核验","加实例位置核验"],winners)
        hit="各自覆盖对应物体的估计中心" if s["centres_separated"][sid] else "至少一个框没有单独覆盖对应中心"
        g="两物体中心同处一侧" if review[sid]["layout"]=="same_frame_half" else "两物体中心分处两侧"
        synthetic.append(f'<article id="{sid}"><h3><small>{sid}</small> {scene["scene_zh"]} · {old}与{new}</h3>'
                         f'<p class="sub">{g}。{escape(review[sid]["note"])}</p><div class="pictures four">{pic}</div>{table_new}'
                         f'<details><summary>看参考图上的两个实际取样窗口</summary><div class="roi">{fig(images[0],hit,bx)}</div>'
                         '<p class="sub">蓝框对应左／上，橙框对应右／下。框由模型对参考图打分选出。近似中心只用于复核框的位置。</p></details></article>')
    audit=[]
    for kind,title in (("loss","原本正确、这次选错"),("gain","这次纠正"),("both_wrong","前后都未选中标注目标")):
        cases=[c for c in changes if c["kind"]==kind]
        cards=[]
        for c in cases:
            info=notes[str(c["qid"])]
            def caption(name,role):
                return role+(" · 标注目标" if name==c["ground_truth"] else "")
            photos=[fig(MA/c["reference"],"参考图"),fig(MA/c["prior_top"],caption(c["prior_top"],"原首位")),
                    fig(MA/c["new_top"],caption(c["new_top"],"新首位"))]
            if kind=="both_wrong":
                photos.append(fig(MA/c["ground_truth"],"标注目标"))
            branch="核验指定位置" if c["side"] else "加强全图对象证据"
            cards.append(f'<details id="q{c["qid"]}"><summary><small>第 {c["qid"]} 题</small> {escape(info["instruction_zh"])} '
                         f'<span class="rank">第 {c["prior_rank"]} → 第 {c["new_rank"]} 名</span></summary>'
                         f'<p class="sub">{escape(c["instruction"])}<br>{branch} · {escape(info["tag"])}</p>'
                         f'<div class="pictures {"four" if len(photos)==4 else "three"}">{"".join(photos)}</div>'
                         f'<p>{escape(info["note"])}</p></details>')
        audit.append(f'<section class="audit" id="{kind}"><h2>{title} <small>{len(cases)} 条</small></h2>{"".join(cards)}</section>')
    methods=("strong","global","halves","anchored","named_only","wrong_side")
    overview=table(["方法","开发首位 / 292","留出首位 / 1,621","留出前五","明确方位题 / 101","79 对双向通过"],
                   [(NAMES[m],summary["dev"]["groups"]["all"]["methods"][m]["r1"],real[m]["r1"],real[m]["r5"],
                     groups["positional"]["methods"][m]["r1"],summary["holdout"]["matched"]["same_new_object"]["methods"][m]["both"]) for m in methods])
    syn=table(["方法","三选一 / 24","两条指令均选对 / 12","两件物品同处半幅 / 8","限两张替换图时均选对 / 12"],
              [(NAMES.get(m,{"word_only":"只按全图对象词","half_only":"只看半幅分","anchor_only":"只看实例位置分","qwen":"只用双图 Qwen"}.get(m,m)),
                s["groups"]["all"]["methods"][m]["correct"],s["groups"]["all"]["methods"][m]["both_top"],
                s["groups"]["same_frame_half"]["methods"][m]["correct"],s["groups"]["all"]["methods"][m]["both_vs_swap"])
               for m in ("strong","global","halves","anchored","wrong_side","qwen","word_only","half_only","anchor_only")])
    hero="".join(fig(p,l) for p,l in zip(pick,("参考图","添加草莓","靠左的纸杯被替换","靠右的纸杯被替换"),strict=True))
    ui=load(OUT/"summary.json")["holdout"]["groups"]["all"]["methods"]["anchored"]["pp_interval"]["paired_cluster_bootstrap_95_percentile_interval"]
    body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>同类物体替换 · 实验与逐题对照</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f6f5f0;color:#203b33;font:16px/1.65 "Microsoft YaHei",system-ui,sans-serif}}main{{max-width:1420px;margin:auto;padding:34px clamp(15px,4vw,60px) 60px}}header{{padding:19px 0;border-top:5px solid #216650}}h1{{font-size:clamp(30px,3.7vw,50px);line-height:1.22;margin:4px 0 12px}}h2{{margin:6px 0 12px;font-size:clamp(22px,2.15vw,30px)}}h3{{margin:8px 0;font-size:21px}}p{{max-width:95ch;margin:8px 0}}nav{{display:flex;flex-wrap:wrap;gap:6px;margin-top:14px}}a,summary{{color:#12654d}}nav a{{background:#e1ebe4;text-decoration:none;padding:5px 11px;border-radius:4px}}a:hover,summary:hover{{color:#11372b}}section{{padding:25px 0;border-top:1px solid #b8c8bc;scroll-margin-top:10px}}article{{padding:13px 0 22px;border-top:1px solid #d9e0d7;scroll-margin-top:10px}}.pictures{{display:grid;gap:9px;margin:12px 0}}.four{{grid-template-columns:repeat(4,1fr)}}.three{{grid-template-columns:repeat(3,1fr)}}figure{{margin:0;border:1px solid #d5ddd2;border-radius:6px;overflow:hidden;background:white}}img{{display:block;width:100%;height:clamp(125px,15vw,214px);object-fit:contain;background:#e6eae4}}figcaption{{padding:6px 10px;font-size:14px;font-weight:600}}.roi{{max-width:315px;margin:10px 0}}.sub,small,.rank{{color:#50665b}}small,.rank{{font-size:14px}}summary{{cursor:pointer;padding:8px 0;font-weight:600}}summary small{{margin-right:6px}}.rank{{float:right;font-weight:400}}details{{margin:5px 0}}.audit details{{padding:5px 12px;border:1px solid #d9dfd7;background:white;border-radius:5px}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;white-space:nowrap}}td,th{{text-align:left;padding:5px 9px;border-bottom:1px solid #d9e0d6}}th{{background:#e8eee6}}.sub{{font-size:14px}}@media(max-width:675px){{.four,.three{{grid-template-columns:repeat(2,1fr)}}.rank{{float:none;display:block}}main{{padding-top:16px}}}}
</style><main><header><h1>要换的是哪一个？</h1><p>同一张参考图、同一种新物体，只改指令里的方位。这里对照了 12 个新合成场景，以及在原 MA-CIR 图库中实际改动首位的全部 34 条查询。</p>
<nav><a href="#synth">12 组新图的成绩</a><a href="#ma">原图库与外部对照</a><a href="#loss">7 条误伤</a><a href="#gain">19 条纠正</a><a href="#both_wrong">8 条前后都错</a><a href="#images">看 12 组原图</a></nav></header>
<section><h2>两只纸杯都靠右</h2><div class="pictures four">{hero}</div><p>两个杯子的中心都在画面右半幅。原系统在两条方位指令下都选了「添加草莓」。按两个参考物体的相对位置核验后，分别选中左杯和右杯被替换的版本。</p></section>
<section id="synth"><h2>替换方向与添加干扰</h2>{syn}<p>每条指令有三张同场景候选。新图只用于评价。两次都选对须两条指令下各自的目标都严格高于另外两图，平局保留在分母里。原系统已在全部 12 组分清两张替换图，失误发生在添加图也能参与竞争时。</p>
<p class="sub">12 个场景里有 7 组的两个模型选框分别包住对应的近似中心。位置分单用的高分来自这批物体分开摆放的生成图；取框仍可能只覆盖局部纹理。半幅法按图像中线切分，实例位置法在参考图中寻找两个与旧对象词匹配的区域。接反两侧只改变新增分数的符号。</p></section>
<section id="ma"><h2>接回完整检索系统</h2>{overview}<p>原系统包括 LinCIR 初检前十、Qwen 双图判断、方位与轮廓分、开发集校准的全图和局部对象变化分。全图对照额外提高已有全图分的权重。两种位置方案在有明确方向的替换题里分别使用半幅或实例窗口，在其余可解析替换题用全图核验。全部版本的留出前十命中均为 1,427。</p>
<p>实例方案共纠正 19 条、误伤 7 条。按 237 个来源家族配对重采样，首位差值为 +0.74 个百分点，95% 描述区间为 {ui[0]:+.2f} 至 {ui[1]:+.2f} 个百分点。79 对中，原系统的添加分支仅在 50 对里选对添加图，本轮保持这个分支不变。两题都对从 26 增到 32，额外全图核验也达到 32。</p>
<p>FISD 的 200 组外部双候选从 181 组严格正确变为 180 组，均有 2 组平局。129 条替换指令可解析，仅 1 条触发方位窗口。MA-CIR 留出与 FISD 均在本项目中过往观察过；20 组计划中的独立实拍尚未纳入。</p></section>
{"".join(audit)}
<section id="images"><h2>新合成的 12 个场景</h2><p>照片按参考、添加、替换第一件、替换第二件排布。实验内部将三张候选随机打乱，两条查询共用同一候选顺序。生成图中个别物体的入射光、支撑关系与尺度略有变化。</p>
{"".join(synthetic)}</section></main></html>'''
    (OUT/"逐题看图与结果.html").write_text(body,encoding="utf8")


if __name__=="__main__":
    main()
