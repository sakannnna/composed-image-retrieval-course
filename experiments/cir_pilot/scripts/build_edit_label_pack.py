"""Render the six worked MA-CIR examples and a separately scored visual spot check."""
import base64
import io
import json
import random
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/MACIR_dataset"
OUT = ROOT / "results/助手看图试标_20261124"

# Letters were committed on shuffled contact sheets before opening the control key.
# The first two sample families illustrate the task; four more were randomly drawn
# from the remaining visually screened development families using seed 20261124.
SAMPLES = [
    ("两只狗与一只猫", "2066042092_26a78de4e9_o", "CDG", [
        ("加一只猫，两只狗都保留。", "Add a cat and keep both dogs.", "两只狗仍在原位，左侧多了一只黑白猫。"),
        ("把左边的狗换成猫。", "Replace the dog on the left with a cat.", "左边的狗消失，右后方的狗仍在。"),
        ("把右边的狗换成猫。", "Replace the dog on the right with a cat.", "前方的狗仍在，右后方变成一只黑猫。")]),
    ("三颗骰子与一个梨", "4857389063_5ea27080bd_o", "CDKB", [
        ("加一个梨，三颗骰子都保留。", "Add a pear and keep all three dice.", "三颗骰子都在，梨出现在红、橙两颗骰子之间的后方。"),
        ("把左边的红骰子换成梨。", "Replace the red die on the left with a pear.", "梨占据红骰子的位置，橙色和深色骰子仍在。"),
        ("把后面的橙色骰子换成梨。", "Replace the orange die at the back with a pear.", "梨在右后方，左边的红骰子和前面的深色骰子仍在。"),
        ("把前面的深色骰子换成梨。", "Replace the dark die in front with a pear.", "前景深色骰子消失，红色和橙色骰子都在。")]),
    ("两匹马的插画与胡萝卜", "3112739384_e026bc5d04_o", "DEB", [
        ("加一根胡萝卜，上下两匹马都保留。", "Add a carrot and keep both horse illustrations.", "两匹马的图案仍完整，可见一根横放的胡萝卜。"),
        ("把上方的马换成胡萝卜。", "Replace the horse at the top with a carrot.", "胡萝卜在上方，下方那匹马保留。"),
        ("把下方的马换成胡萝卜。", "Replace the horse at the bottom with a carrot.", "上方的马保留，胡萝卜占据下方。")]),
    ("弦乐器、杯子与背包", "107705750_4447689a3a_o", "CFG", [
        ("加一个背包，保留弦乐器和杯子。", "Add a backpack and keep the stringed instrument and the mug.", "右上角的杯子和中间的弦乐器都在，左下方多了背包。"),
        ("把弦乐器换成背包。", "Replace the stringed instrument with a backpack.", "地上的弦乐器消失，杯子仍在右上方。"),
        ("把杯子换成背包。", "Replace the mug with a backpack.", "弦乐器仍在，背包占据原来杯子的位置。")]),
    ("两束花与一盏台灯", "13917318906_9c51002d7a_o", "BAE", [
        ("加一盏台灯，两束花都保留。", "Add a table lamp and keep both bouquets.", "灯在两束花之间，两边的花束都在。"),
        ("把左边那束花换成台灯。", "Replace the bouquet on the left with a table lamp.", "白色台灯在左侧，右侧花束保留。"),
        ("把右边那束花换成台灯。", "Replace the bouquet on the right with a table lamp.", "左侧花束保留，右侧变成黄色台灯。")]),
    ("两个金属球与一杯咖啡", "521907607_acea1d92ca_o", "ADF", [
        ("加一个咖啡杯，两个金属球都保留。", "Add a coffee cup and keep both metal spheres.", "杯子在前方，后方两个金属球都在。"),
        ("把左边的金属球换成咖啡杯。", "Replace the metal sphere on the left with a coffee cup.", "左侧变成杯子，右侧的球保留。"),
        ("把右边的金属球换成咖啡杯。", "Replace the metal sphere on the right with a coffee cup.", "左侧的球保留，杯子在右侧。")]),
]

# Official row index, first-pass choice, Chinese gloss, visual uncertainty.
CONTROLS = [
    (1279, "A", "加一名处于防守姿势的人。", "后场人物符合防守站姿。原句对动作的描述略主观。"),
    (978, "G", "把上方的鸟换成香蕉。", ""),
    (559, "E", "加一份黑色冰淇淋。", "图中更接近巧克力棕色。在候选中，它是唯一只增加一份深色冰淇淋的图。"),
    (1641, "A", "把较小的动物换成水獭。", ""),
    (1859, "G", "加一名正在长椅上方腾空做动作的滑板手和他的滑板。", ""),
    (233, "G", "把上方物体换成蛋。", "原图与部分候选的显示朝向有差异，需要按两只鸟的对应位置判断。"),
    (1779, "C", "加一个带龙头的洗手盆。", ""),
    (879, "F", "把站着、侧头看的幼猫换成猴子。", ""),
    (664, "D", "加一辆蓝色摩托车。", ""),
    (889, "C", "把趴在另一只狗身上的狗换成老虎。", "能看清哪只狗消失，但新增的老虎只有部分身体入镜。"),
    (367, "C", "加一台冰箱。", "洗衣机和架上物品均保留。右下角新家电被裁切，单凭外形较难确认是冰箱。"),
    (955, "C", "把灰色头盔改成黄色。", ""),
]


def load(path):
    return json.loads(path.read_bytes())


def family(name):
    return Path(name).stem.split("_edit_")[0]


def image_preview(name):
    with Image.open(DATA / "images" / name) as picture:
        preview = picture.convert("RGB")
        preview.thumbnail((650, 650), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        preview.save(buf, format="JPEG", quality=86, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build():
    OUT.mkdir(exist_ok=True)
    gallery = load(DATA / "meta_data/image_ids.json")
    meta = load(DATA / "meta_data/macir_meta_full.json")
    def families(rows):
        return {family(r[f]) for r in rows for f in ("reference_image", "target_image")}
    dev = families(load(ROOT / "results/development/lincir_rankings.json"))
    heldout = families(load(ROOT / "results/固定验证_20261118/baselines/macir_heldout/lincir_rankings.json"))
    def scene(tag, ref):
        assert family(ref) in dev and family(ref) not in heldout
        choices = [n for n in gallery if family(n) == family(ref) and n != ref]
        random.Random("display-1124" + tag).shuffle(choices)
        return {"id": tag, "reference_image": ref, "candidates": dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", choices, strict=False))}
    samples, checks = [], []
    for i, (title, fam, picks, questions) in enumerate(SAMPLES, 1):
        row = scene(f"S{i:02}", fam + ".jpg")
        row.update(title=title, questions=[])
        for j, (choice, (zh, en, evidence)) in enumerate(zip(picks, questions, strict=True)):
            op = "add" if j == 0 else "replace"
            target = row["candidates"][choice]
            matches = [q["relative_caption"] for q in meta if
                       (q["reference_image"], q["target_image"], q["condition_type"]) == (row["reference_image"], target, op)]
            row["questions"].append(dict(instruction= en, instruction_zh=zh, operation=op, selected=choice,
                                         target_image=target, evidence=evidence, official_same_edge_captions=matches))
        samples.append(row)
    for i, (index, choice, zh, note) in enumerate(CONTROLS, 1):
        official = meta[index]
        row = scene(f"T{i:02}", official["reference_image"])
        row.update(instruction=official["relative_caption"], instruction_zh=zh, operation=official["condition_type"],
                   selected=choice, target_image=row["candidates"][choice], official_target=official["target_image"],
                   correct=row["candidates"][choice] == official["target_image"], note=note)
        checks.append(row)
    assert len({family(r["reference_image"]) for r in samples + checks}) == 18
    manifest = {"annotation_source": "Assistant visual choices; user review pending. MA-CIR development scenes only.",
                "candidate_protocol": "All same-family images except reference, shuffled per scene.",
                "samples": samples, "official_control": checks}
    (OUT / "试标明细.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    photos = {name: image_preview(name) for row in samples + checks for name in [row["reference_image"], *row["candidates"].values()]}
    html = render_page(manifest, photos)
    (OUT / "看图核对.html").write_text(html, encoding="utf8")
    make_strip(samples[0])
    print("scenes", len(samples), "items", sum(len(x["questions"]) for x in samples),
          "official-control", sum(r["correct"] for r in checks), "/", len(checks))


def make_strip(scene):
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 24)
    title = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 34)
    result = Image.new("RGB", (1360, 347), "#f7f5ee")
    pen = ImageDraw.Draw(result)
    pen.text((26, 12), "同一张参考图，三条指令，三个答案", font=title, fill="#173c37")
    labels = ["参考图 · 两只狗", "添加猫，保留两只狗", "左边的狗换成猫", "右边的狗换成猫"]
    paths = [scene["reference_image"]] + [q["target_image"] for q in scene["questions"]]
    for i, (name, label) in enumerate(zip(paths, labels, strict=True)):
        with Image.open(DATA / "images" / name) as image:
            im = ImageOps.contain(image.convert("RGB"), (320, 216))
        x = 21 + i * 335
        result.paste(im, (x + (320 - im.width) // 2, 67 + (216 - im.height) // 2))
        pen.text((x, 294), label, font=font, fill="#193a36")
    result.save(OUT / "两只狗与一只猫.jpg", quality=93)


def render_page(manifest, photos):
    def photo(name, label):
        return f'<img src="{photos[name]}" loading="lazy" alt="{escape(label)}">'
    def all_choices(row):
        entries = "".join(f'<figure>{photo(name, letter)}<figcaption>候选 {letter}</figcaption></figure>'
                          for letter, name in row["candidates"].items())
        return f'<details><summary>对照全部候选图（{len(row["candidates"])} 张）</summary><div class="pool">{entries}</div></details>'
    sections = []
    for row in manifest["samples"]:
        cards = [f'<figure class="ref">{photo(row["reference_image"], "参考图")}<figcaption><small>参考图</small><b>原始场景</b></figcaption></figure>']
        for q in row["questions"]:
            source = "官方有相同图对和操作" if q["official_same_edge_captions"] else "助手补标 · 待核"
            cards.append(f'<figure>{photo(q["target_image"], q["instruction_zh"])}<figcaption><small>我选 {q["selected"]} · {source}</small>'
                         f'<b>{escape(q["instruction_zh"])}</b><p>{escape(q["evidence"])}</p></figcaption></figure>')
        sections.append(f'<section id="{row["id"]}"><h2><em>{row["id"]}</em>{row["title"]}</h2><div class="samples">{"".join(cards)}</div>{all_choices(row)}</section>')
    audits = []
    for row in manifest["official_control"]:
        gold = next(k for k,v in row["candidates"].items() if v == row["official_target"])
        heading = f'{row["id"]}　{row["instruction_zh"]}　｜　我选 {row["selected"]} · 官方 {gold}'
        pair = f'<div class="controlimgs"><figure>{photo(row["reference_image"], "参考图")}<figcaption>参考图</figcaption></figure><figure>{photo(row["target_image"], "我选的结果")}<figcaption>我选 {row["selected"]}</figcaption></figure></div>'
        audits.append(f'<details><summary>{escape(heading)}</summary><p lang="en">{escape(row["instruction"])}</p><p>{escape(row["note"])}</p>{pair}{all_choices(row)}</details>')
    return (Path(__file__).with_name("edit_examples_template.html").read_text(encoding="utf8")
            .replace("<!--SAMPLES-->", "".join(sections)).replace("<!--CHECKS-->", "".join(audits)))


if __name__ == "__main__":
    build()
