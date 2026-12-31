"""Extract edit roles using only the instruction; freeze the two-split semantic probe."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from score_change_operation import ADD, REMOVE
from score_directional_change import OLD, RESULTS, read, save

OUT = RESULTS / "语义变化_20261123"
SOURCES = {"dev": RESULTS / "development/lincir_rankings.json",
           "holdout": OLD / "baselines/macir_heldout/lincir_rankings.json"}
LINK = {"reassign":"to", "adjust":"to", "change":"to", "make":"into", "modify":"into",
        "exchange":"for", "swap":"for", "substitute":"with", "displace":"with",
        "alternate":"with", "interchange":"with", "overwrite":"with", "replace":"with"}
COLORS = set("red green blue black white gray grey purple yellow brown orange pink silver golden gold".split())
GENERIC = set("one ones object objects thing things other image part side position area".split())
POSITION = set("left right leftmost rightmost top bottom upper lower smaller larger bigger shorter taller closer farther further nearer farthest nearest closest smallest largest".split())


def phrase(value):
    # Ground nouns/appearance in the crop; separate relative position is scored by the existing geometry cue.
    value = re.split(r"\b(?:that|which|who|located|positioned|from the two|in the|at the|on the|on top|on bottom)\b|[,;.]",value, maxsplit=1)[0]
    words = re.findall(r"[a-z]+", value)
    words = [w for w in words if w not in POSITION | {"the","a","an"}]
    while words and words[-1] in {"in","at","on","of","to","for","from","with"}:
        words.pop()
    if not words or set(words) <= GENERIC:
        return None
    return " ".join("object" if w in {"one","ones"} else w for w in words)


def parse(caption):
    text = re.sub(r"\s+", " ", caption.casefold()).strip().rstrip(".")
    head, _, tail = text.partition(" ")
    if head in ADD | {"with"}:
        return "add", None, phrase(tail)
    if head in REMOVE | {"without"} or text.startswith("get rid of "):
        return "remove", phrase(text.removeprefix("get rid of ") if head=="get" else tail), None
    if head not in LINK:
        return "unparsed",None,None
    # The last connector avoids splitting a noun definition such as 'used to hold'.
    parts = tail.rsplit(" "+LINK[head]+" ",1)
    if len(parts)!=2:
        return "unparsed",None,None
    old, new = phrase(parts[0].removeprefix("the color of ")), phrase(parts[1])
    if new in COLORS and old:
        noun = old.split()[-1]
        if noun not in COLORS and noun != "object":
            new = new+" "+noun
    return "replace",old,new


def prompt(value):
    return None if value is None else f"a photo of {value}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    spec={"input":"Only raw instruction parsed. No composition_type, official label, target ID or GT box provided to feature extraction.",
          "application":"Same original top ten per query. If no valid phrase, leave the existing score and ordering intact.",
          "primary_fixed":"Starting from previous Qwen+position+edge score, add 10 times mean over parsed roles of sign*(cos(candidate_crop,text)-cos(reference_crop,text)); desired object sign +1 and removed object sign -1. No normalization of visual differences, no tuning of 10.",
          "controls":["same formula with full-image embeddings","same local term with sign reversed","same local area with only after-image vs text; before-image omitted"],
          "lightweight_training":"Secondary. Learn nonnegative weights for full-frame and crop changes using only development (5-fold by source family for OOF; refit all development then fix for previously observed holdout). Loss: per-query ten-way softmax on queries with retrieved target and parsed instruction, plus 0.05 * sum(weights^2)/2. The original score always has weight one. Each change feature already times 10. Bounds [0,4].",
          "endpoint":"All-query R@1 primary; R@5 and R@10; coverage, fixed-pool target rank and paired family-bootstrap comparison with existing fusion. All signed results retained, even if worse. Holdout is previously observed.",
          "parser_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    path=OUT/"semantics_plan.json"
    if path.exists():
        assert read(path)==spec
    else:
        save(path,spec)
    for split,file in SOURCES.items():
        output=[]
        for q in read(file):
            op,old,new=parse(q["relative_caption"])
            output.append({"qid":q["query_id"],"instruction":q["relative_caption"],"operation":op,
                           "old":prompt(old),"new":prompt(new)})
        prompts=sorted({r[key] for r in output for key in ("old","new") if r[key]})
        save(OUT/f"parsed_{split}.json",output)
        save(OUT/f"text_prompts_{split}.json",prompts)
        print(split,len(output),len(prompts),Counter(r["operation"] for r in output if r["old"] or r["new"]))


if __name__ == "__main__":
    main()
