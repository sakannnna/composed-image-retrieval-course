"""Exact, fixed-background counterfactuals made from disjoint COCO foreground instances."""
from collections import defaultdict
from pathlib import Path
import argparse
import random

from PIL import Image, ImageDraw, ImageFont, ImageOps

from fiveway_data import DATA, ROLES, annotations, digest, download, load, photo_file, tag, write


TRIPLES = [
    ("apple", "orange", "banana"), ("dog", "cat", "sheep"),
    ("chair", "couch", "bed"), ("bus", "truck", "train"),
    ("cup", "bottle", "wine glass"), ("cat", "dog", "teddy bear"),
    ("cow", "horse", "sheep"), ("bicycle", "motorcycle", "car"),
    ("laptop", "keyboard", "tv"), ("sandwich", "pizza", "donut"),
    ("bird", "giraffe", "zebra"), ("baseball glove", "tennis racket", "baseball bat"),
    ("suitcase", "backpack", "handbag"), ("broccoli", "carrot", "orange"),
    ("clock", "vase", "bottle"), ("truck", "car", "bus"),
    ("elephant", "zebra", "giraffe"), ("donut", "cake", "sandwich"),
    ("teddy bear", "backpack", "suitcase"), ("motorcycle", "bicycle", "car"),
]


def select_objects():
    db = annotations()
    photos = {v["id"]: v for v in db["images"]}
    categories = {v["id"]: v["name"] for v in db["categories"]}
    used = {int(Path(n).stem) for p in load(DATA/"natural_pool.json") for n in p["frames"].values()}
    pool = defaultdict(list)
    for a in db["annotations"]:
        pic = photos[a["image_id"]]
        x, y, w, h = a["bbox"]
        if (a["iscrowd"] or not isinstance(a["segmentation"], list) or not a["segmentation"]
                or min(w, h) < 38 or min(x, y, pic["width"]-x-w, pic["height"]-y-h) < 2
                or a["area"]/(w*h) < .36 or a["area"]/(pic["width"]*pic["height"]) < .018):
            continue
        pool[categories[a["category_id"]]].append(a)
    picks = {}
    scenes = []
    for index, (old, new, foil) in enumerate(TRIPLES):
        sid = f"P{index+1:02d}"
        parts = []
        for j, noun in enumerate((old, old, new, foil)):
            def priority(a):
                pic = photos[a["image_id"]]
                relative = a["area"]/(pic["width"]*pic["height"])
                return (relative < .08, len(a["segmentation"]) > 1, tag(sid, j, a["id"]))
            ordered = sorted(pool[noun],key=priority)
            item = next(a for a in ordered if a["image_id"] not in used)
            picks[sid,j] = ordered
            used.add(item["image_id"])
            parts.append([item])
        scenes.append((sid, old, new, foil, "vertical" if index%2 else "horizontal", parts))
    for sid, *_, parts in scenes:
        for j, options in enumerate(parts):
            for item in picks[sid,j]:
                if item["image_id"] not in used:
                    options.append(item)
                    used.add(item["image_id"])
                    if len(options)==4:
                        break
    return scenes, photos


def cutout(a, pic, limit):
    with Image.open(photo_file(pic["file_name"])) as im:
        rgb = im.convert("RGBA")
    mask = Image.new("L", rgb.size)
    draw = ImageDraw.Draw(mask)
    for polygon in a["segmentation"]:
        draw.polygon(list(zip(polygon[::2], polygon[1::2])), fill=255)
    rgb.putalpha(mask)
    crop = rgb.crop(mask.getbbox())
    return ImageOps.contain(crop, (limit, limit), Image.Resampling.LANCZOS)


def options():
    scenes, photos = select_objects()
    source = [dict(frames={f"{i}-{k}": photos[a["image_id"]]["file_name"] for i, group in enumerate(parts) for k,a in enumerate(group)})
              for *_, parts in scenes]
    download(source, photos, "composite_option_sources.json")
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf",16)
    for start in range(0,len(scenes),4):
        board = Image.new("RGB",(1040,880),(239,239,237))
        draw = ImageDraw.Draw(board)
        for j,(sid,old,new,foil,_,parts) in enumerate(scenes[start:start+4]):
            x,y=j%2*520,j//2*440
            draw.text((x+3,y+1),f"{sid}     0                1                2                3",font=font,fill="black")
            for r,(noun,items) in enumerate(zip((old,old,new,foil),parts,strict=True)):
                yy=y+26+r*102
                draw.text((x+3,yy),noun,font=font,fill="black")
                for k,a in enumerate(items):
                    tile=cutout(a,photos[a["image_id"]],76)
                    board.paste(tile,(x+k*124+9,yy+19),tile)
        board.save(DATA/"audit"/f"cutout_options_{start//4+1}.jpg",quality=93)


def render():
    raw, photos = select_objects()
    choices=load(DATA/"composite_choices.json")
    scenes=[]
    for sid,old,new,foil,axis,parts in raw:
        chosen=[options[k] for options,k in zip(parts,choices[sid],strict=True)]
        scenes.append((sid,old,new,foil,axis,chosen))
    source = [dict(frames={str(i): photos[a["image_id"]]["file_name"] for i, a in enumerate(parts)})
              for *_, parts in scenes]
    download(source, photos, "composite_sources.json")
    (DATA/"composites").mkdir(exist_ok=True)
    states = {"ref0": (0, 1, None), "replace0": (2, 1, None), "replace1": (0, 2, None),
              "add": (0, 1, 2), "decoy0": (3, 1, None), "decoy1": (0, 3, None)}
    plans = []
    catalog = []
    for sid, old, new, foil, axis, parts in scenes:
        rng = random.Random("fiveway-composite-"+sid)
        bg = tuple(rng.randint(189, 223) for _ in range(3))
        locs = [(126,241),(386,241),(256,408)]
        if int(sid[1:])%4 >= 2:
            locs = [(x,512-y) for x,y in locs]
        locs = [(x+rng.randint(-8,8),y+rng.randint(-6,6)) for x,y in locs]
        if axis == "vertical":
            locs = [(y,x) for x,y in locs]
        tiles = [cutout(a, photos[a["image_id"]], rng.randrange(139,167)) for a in parts]
        frames = {}
        for role, assignments in states.items():
            image = Image.new("RGB",(512,512),bg)
            for index, (x,y) in zip(assignments, locs, strict=True):
                if index is not None:
                    item = tiles[index]
                    left,top=x-item.width//2,y-item.height//2
                    assert left>=0 and top>=0 and left+item.width<=image.width and top+item.height<=image.height
                    image.paste(item,(left,top),item)
            name = "p"+tag(sid,role)+".png"
            image.save(photo_file(name))
            frames[role] = name
        plans.append(dict(scene=sid,axis=axis,old=old,new=new,decoy=foil,source="composite",frames=frames))
        catalog.append(dict(scene=sid,background=bg,centers=locs,frames={key:digest(photo_file(n)) for key,n in frames.items()},
                            coco_annotation_ids=[a["id"] for a in parts],coco_image_ids=[a["image_id"] for a in parts]))
    write(DATA/"composite_pool.json",plans)
    write(DATA/"composite_geometry.json",catalog)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf",17)
    for start in range(0,len(plans),10):
        page = Image.new("RGB",(1000,108*((len(plans[start:start+10])+1)//2)),(246,246,244))
        draw = ImageDraw.Draw(page)
        for j,p in enumerate(plans[start:start+10]):
            x,y=(j%2)*500,(j//2)*108
            draw.text((x+3,y),f'{p["scene"]}   {p["old"]}  ->  {p["new"]}    foil: {p["decoy"]}',font=font,fill="black")
            for k,role in enumerate(("ref0",*ROLES)):
                with Image.open(photo_file(p["frames"][role])) as im:
                    page.paste(im.resize((81,81)),(x+1+83*k,y+22))
        page.save(DATA/"audit"/f"composite_{start//10+1}.png")
    print("Rendered",len(plans),"six-state composites from",4*len(plans),"disjoint photo IDs.",flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("options","render"))
    {"options":options,"render":render}[cli.parse_args().stage]()
