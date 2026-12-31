"""Read and intervene on Qwen's final prompt position for the original physical cases."""
from pathlib import Path

import torch
import transformers
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from encode_external_change_pairs import read, rgb
from try_vlm_dev import ROOT, DIRECT_PROMPT, check_ac_power, digest, dump, make_prompt, model_signature

OUT = ROOT / "results/空间关系逐层诊断_20261125"
PHOTOS = ROOT.parents[1] / "实拍验证"


def make_inputs(processor, row, folder, name):
    prompt = make_prompt("direct", row["instruction"], None)
    content = [{"type":"image"}, {"type":"image"}, {"type":"text","text":prompt}]
    rendered = processor.apply_chat_template([{"role":"user","content":content}],
                                             tokenize=False, add_generation_prompt=True)
    images = [rgb(folder / row["reference"]), rgb(folder / name)]
    return processor(text=[rendered], images=images, padding=True, return_tensors="pt").to("cuda")


def bypass(_module, args, result):
    patched = result.clone()
    patched[:, -1] = args[0][:, -1]
    return patched


def unique_winners(values):
    return [i for i,x in enumerate(values) if abs(x-max(values)) < 1e-9]


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    protocol = read(OUT / "qwen_protocol.json")
    path = ROOT / "weights/Qwen3-VL-2B-Instruct"
    config = read(ROOT / "results/固定验证_20261118/macir-heldout/direct/c423d02baa3cd5a3/config.json")
    assert model_signature(path) == config["model"] and transformers.__version__ == config["transformers"]
    assert digest(DIRECT_PROMPT) == config["prompt_sha256"]
    processor = AutoProcessor.from_pretrained(path, local_files_only=True, min_pixels=config["min_pixels"], max_pixels=config["max_pixels"])
    processor.image_processor.size = {"longest_edge":config["max_pixels"],"shortest_edge":config["min_pixels"]}
    ids = [processor.tokenizer.encode(s, add_special_tokens=False) for s in ("Yes","No")]
    assert ids == [[config["direct_choice_tokens"][k]] for k in ("Yes","No")]
    ids = [i[0] for i in ids]
    model = Qwen3VLForConditionalGeneration.from_pretrained(path, torch_dtype=torch.bfloat16,
                        attn_implementation="sdpa", local_files_only=True).eval().cuda()
    language = model.model.language_model
    assert len(language.layers) == 28
    queries = {}
    for scene in ("01","02"):
        folder = PHOTOS / scene
        answers = read(folder / "answers.json")
        pred = {r["qid"]:r for r in read(folder / "scores/predictions.json")}
        for i,row in enumerate(read(folder / "queries.json")):
            qid, names = row["qid"], row["candidates"]
            prior = pred[qid]
            assert names == prior["candidates"]
            cases = []
            for j,name in enumerate(names):
                check_ac_power()
                inputs = make_inputs(processor, row, folder / "images", name)
                archive = read(folder / f"scores/qwen_records/{i:03}_{j}.json")
                assert archive["candidate"] == name and archive["reference"] == row["reference"]
                assert inputs["input_ids"].shape[1] == archive["input_tokens"]
                assert inputs["image_grid_thw"].tolist() == archive["image_grid_thw"]
                def run():
                    return model(**inputs, use_cache=False, logits_to_keep=1).logits[0,-1,ids].float().tolist()
                states = []
                def collect(_module, args, output):
                    if not states:
                        states.append(args[0][:,-1:].clone())
                    states.append(output[:,-1:].clone())
                handles = [block.register_forward_hook(collect) for block in language.layers]
                try:
                    native = run()
                finally:
                    for handle in handles:
                        handle.remove()
                assert native == [archive["yes_logit"], archive["no_logit"]]
                with language.layers[13].register_forward_hook(lambda module,args,out: out.clone()):
                    assert run() == native
                assert len(states) == 29
                lens = [model.lm_head(language.norm(s))[0,-1,ids].float().tolist() for s in states]
                assert lens[-1] == native
                ablations = []
                for block in language.layers:
                    with block.register_forward_hook(bypass):
                        yes,no = run()
                    ablations.append(yes-no)
                cases.append({"candidate":name, "native":native[0]-native[1], "native_yes_no":native,
                              "early_readouts":[y-n for y,n in lens], "intervened":ablations})
            strong = prior["methods"]["strong"]["scores"]
            other = [s-c["native"] for s,c in zip(strong,cases,strict=True)]
            true_i = names.index(answers["correct"][qid])
            q = {"gold_index":true_i, "addition_index":names.index(answers["addition"]), "candidates":cases,
                 "original_strong_scores":strong, "original_anchored_scores":prior["methods"]["anchored"]["scores"],
                 "native_winners":unique_winners([c["native"] for c in cases]),
                 "strong_winners":unique_winners(strong), "blocks":[]}
            for depth in range(28):
                scores = [c["intervened"][depth] for c in cases]
                rebuilt = [s+a for s,a in zip(scores,other,strict=True)]
                q["blocks"].append({"block":depth+1,"qwen_scores":scores,"qwen_winners":unique_winners(scores),
                                    "strong_scores":rebuilt,"strong_winners":unique_winners(rebuilt)})
            queries[qid] = q
            print(qid, "completed 3 x 28 interventions", flush=True)
    assert len(queries) == 4
    dump(OUT / "qwen_layers.json",{"protocol_digest":digest(protocol),"model":config["model"],
                                  "depths_numbered_from":1,"queries":queries})


if __name__ == "__main__":
    main()
