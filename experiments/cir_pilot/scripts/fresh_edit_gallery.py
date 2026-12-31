"""Render the new three-choice trials for local, offline inspection."""
from html import escape
from urllib.parse import quote

from score_fresh_paired_edits import DATA, OUT, questions, read


def main():
    rows = questions()
    scenes = read(DATA / "manifest.json")["scenes"]
    models = {"clip4cir": "CLIP4Cir", "magiclens": "MagicLens"}
    predictions = {model: {r["qid"]: r for r in read(OUT / model / "broad_scores.json")}
                   for model in models}
    scene_options = "".join(f'<option value="{escape(key)}">{escape(s["name"])}</option>'
                            for key, s in scenes.items())
    cards = []
    for q in rows:
        qid, scene = q["qid"], q["scene"]
        scene_name = escape(scenes[scene]["name"])
        kind = "双项" if q["mask"] == 3 else "单项"
        edit = "、".join(escape(name) for i, name in enumerate(q["axis_names"]) if q["mask"] & (1 << i))
        tags = {name: [] for name in q["candidates"]}
        tags[q["target"]].append(("truth", "正确目标"))
        for model, label in models.items():
            prediction = predictions[model][qid]
            assert prediction["candidates"] == q["candidates"]
            scores = prediction["scores"]
            picks = [name for name, score in zip(q["candidates"], scores) if score == max(scores)]
            for name in picks:
                tags[name].append(("pick", label + (" 首选" if len(picks) == 1 else " 并列首选")))
        figures = []
        for i, name in enumerate([q["reference"], *q["candidates"]]):
            path = DATA / "images" / name
            assert path.is_file()
            href = f"../../data/{quote(DATA.name)}/images/{quote(name)}"
            label = "参考图" if i == 0 else f"候选 {i}"
            marks = "".join(f'<span class="{cls}">{tag}</span>' for cls, tag in tags.get(name, ()))
            figures.append(f'<figure><a href="{href}"><img src="{href}" alt="{scene_name}，{label}" '
                           f'loading="lazy"></a><figcaption><b>{label}</b>{marks}</figcaption></figure>')
        cards.append(f'<article id="{qid}" data-scene="{escape(scene)}" data-kind="{kind}">'
                     f'<h2>{scene_name} <small>{escape(qid)}</small></h2><p class="edit">{kind}修改 · {edit}</p>'
                     f'<p lang="en">{escape(q["instruction"])}</p><div class="photos">{"".join(figures)}</div></article>')
    html = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>新场景逐题看图</title>
<style>
*{box-sizing:border-box}body{max-width:1180px;margin:auto;padding:24px clamp(12px,3vw,40px);font:16px/1.55 system-ui,sans-serif;color:#232721;background:#f5f4ee}
h1{font-size:clamp(24px,4vw,38px);margin:0 0 12px}h2{font-size:19px;margin:0}h2 small,.edit,output{font-size:14px;color:#525950}
.filters{display:flex;flex-wrap:wrap;align-items:center;gap:8px 18px;margin:12px 0 20px}select{font:inherit;padding:4px}
article{border:1px solid #d4d8ce;border-radius:8px;padding:clamp(12px,2vw,20px);margin:12px 0;background:#fff}p{margin:6px 0 12px}.edit{margin:2px 0 6px}
.photos{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px}figure{margin:0;min-width:0}img{display:block;width:100%;height:auto;aspect-ratio:1;object-fit:contain;background:#f3f3ef}
figcaption{display:flex;gap:4px;flex-wrap:wrap;align-items:center;margin-top:4px;font-size:13px}figcaption span{border-radius:4px;padding:1px 5px}.truth{color:#13502e;background:#dcefdc}.pick{background:#e9edf2;color:#193750}
@media(max-width:680px){.photos{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style></head><body><h1>新场景逐题看图</h1><div class="filters"><label>场景 <select id="scene"><option value="">全部</option>""" + scene_options + """</select></label>
<label>修改项数 <select id="kind"><option value="">全部</option><option value="单项">改一项</option><option value="双项">改两项</option></select></label><output aria-live="polite" id="count"></output></div>
<main>""" + "\n".join(cards) + """</main><script>
const cards=Array.from(document.querySelectorAll('article')),scene=document.querySelector('#scene'),kind=document.querySelector('#kind'),count=document.querySelector('#count');
function filter(){let visible=0;for(const card of cards){card.hidden=Boolean((scene.value&&scene.value!==card.dataset.scene)||(kind.value&&kind.value!==card.dataset.kind));if(!card.hidden)visible++;}count.textContent=visible+' 道题';}
scene.addEventListener('change',filter);kind.addEventListener('change',filter);filter();
</script></body></html>"""
    (OUT / "逐题看图.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
