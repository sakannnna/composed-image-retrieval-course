"""All top-one regressions of the fixed geometry rule, with unmodified source photographs."""
from PIL import Image, ImageDraw, ImageFont, ImageOps
from score_directional_change import OUT, OLD, DATA, read


NOTES = {
    39: ("顶部加入动物", "新首位上、下两处都出现动物。上方条件成立，额外改动是否允许会影响判断。","额外改动"),
    47: ("移除右边的动物", "新首位保留右侧原动物，又在右下方多出一只。","添加与移除/替换"),
    74: ("加入垃圾桶", "top 出现在“顶部可开合”的容器描述中，两张候选都加入了垃圾桶。整句没有要求把桶放在画面上部。","词义误触发"),
    389: ("擦掉上面的动物", "新首位保留上方原动物，又在右上方加入海马。","添加与移除/替换"),
    647: ("移除右边的水果", "新首位保留原来的菠萝，又在右侧多出一个。","添加与移除/替换"),
    965: ("把上方飞行器换成导弹", "新首位保留上方原飞行器，另在画面上部出现飞行物和尾迹。","添加与移除/替换"),
    1020: ("把上面的动物换成海马", "两张候选都有海马。新首位仍能看见本应被替换的上方动物。","添加与移除/替换"),
    1161: ("移除叠在上面的水果", "新首位保留小水果，又在左上角放进另一个水果。","添加与移除/替换"),
    1173: ("移除左边的设备", "新首位保留两只原设备，左下角多出另一只。","添加与移除/替换"),
    1493: ("把右边水果换成苹果", "新首位也出现苹果，但右侧原水果仍在。","添加与移除/替换"),
    1681: ("把右边的动物换成大象", "新首位有大象，但被遮挡的右侧原动物仍可辨认。","添加与移除/替换")}


def sheet(items, path):
    w,h = 1240,200
    canvas = Image.new("RGB",(w,95+h*len(items)), "#f8f7f3")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",23)
    small = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",19)
    columns = (245,555,865)
    for x,label in zip((20,*columns),("查询 / 指令","参考图","标注目标（原首位）","方位融合后的首位")):
        draw.text((x,28),label,fill="#263e42",font=font)
    for i,(q, geo, winner) in enumerate(items):
        top = 76+i*h
        draw.line((20,top-2,w-22,top-2), fill="#d6dcd9",width=2)
        qid=q["query_id"]
        draw.text((20,top+22),f"Q{qid}",fill="#13715f",font=font)
        title=NOTES[qid][0]
        draw.multiline_text((20,top+65),title[:10]+"\n"+title[10:],fill="#263e42",font=small,spacing=7)
        draw.text((20,top+141),f"标注目标  1 → {geo['ranks']['position']}",fill="#485b60",font=small)
        for x,name in zip(columns,(q["reference_image"],q["target_image"],winner["image"])):
            with Image.open(DATA/name) as im:
                thumb=ImageOps.contain(im.convert("RGB"), (295,h-18))
            canvas.paste(thumb,(x+(295-thumb.width)//2,top+5+(h-18-thumb.height)//2))
    canvas.save(path, quality=89, optimize=True)


def main():
    base={r["query_id"]:r for r in read(OLD/"baselines/macir_heldout/lincir_rankings.json")}
    edge_file=OUT/"edge_holdout.json"
    combined={r["qid"]:r["ranks"]["edge"] for r in read(edge_file)["rows"]} if edge_file.exists() else {}
    items=[]
    for r in read(OUT/"directional_holdout.json")["rows"]:
        if r["ranks"]["original"]==1 and r["ranks"]["position"]>1:
            q=base[r["qid"]]
            winner=max(r["top10_scores_when_active"], key=lambda c:c["position"])
            assert winner["image"]!=q["target_image"]
            items.append((q,r,winner))
    assert {q["query_id"] for q,_,_ in items}==set(NOTES)
    sheet(items[:6],OUT/"11条误伤_前六条.jpg")
    sheet(items[6:],OUT/"11条误伤_后五条.jpg")
    lines=["# 逐张看完方位融合在留出集上的 11 条首位误伤","",
           "对原先命中首位、融合后掉出首位的全部 11 条查询，核对参考图、标注目标与新首位。9 条呈现相似的视觉现象：原对象还在，另一对象被加在正确的一侧。剩余一条带有额外改动，一条把描述容器的 top 误读成了画面方位。归因来自本轮对原图的复看，未纳入之前的双人独立评审。",
           "","| 查询 | 指令意译 | 原核验 → 加方位 | 再加轮廓增减 | 复看两张图的差异 |","|---:|---|---:|---:|---|"]
    ties=0
    for q,r,winner in items:
        qid=q["query_id"]
        target=next(c for c in r["top10_scores_when_active"] if c["image"]==q["target_image"])
        ties+=target["original"]==winner["original"]
        title,note,_=NOTES[qid]
        lines.append(f"| {qid} | {title} | 1 → {r['ranks']['position']} | {combined.get(qid,'—')} | {note} |")
    if combined:
        restored=sum(combined[q["query_id"]]==1 for q,_,_ in items)
        lines += ["",f"在这些错误上观察到操作混淆后，增加了固定的轮廓增减项。它让 {restored}/11 条重新回到第一，包括菠萝例。这个补充方案由这些失误启发，评价其价值仍要看全体查询。"]
    lines.extend(["",f"有 {ties} 条的标注目标与新首位在原双图分数上持平，最初依靠初检顺序排在前面。样本按退化结果筛出，9/11 描述这批误伤，无法估计模型在所有操作指令上的错误比例。",
                  "","[前六条原图](11条误伤_前六条.jpg) · [后五条原图](11条误伤_后五条.jpg) · [完整逐查询结果](directional_holdout.json)"])
    (OUT/"11条误伤复看.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
