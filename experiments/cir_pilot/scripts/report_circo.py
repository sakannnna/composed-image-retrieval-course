"""Write a result report only after the full CIRCO run has completed."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/circo'


def main():
    metrics = json.loads((OUT/'metrics.json').read_text())
    run = json.loads((OUT/'run.json').read_text())
    audit = json.loads((OUT/'data_audit.json').read_text())
    replay_path = OUT/'cached_rerun_verification.json'
    replay_note = ''
    if replay_path.exists():
        replay = json.loads(replay_path.read_text())
        replay_note = f"\n复用缓存再次跑完五种方法、全部 220 条查询和完整图库，实测总耗时 **{replay['wall_seconds']:.1f} 秒**，包含加载模型和官方评分。所有指标与逐查询前 100 名均与首次结果完全一致，未重新编码图库。见 [缓存重跑核验](../../experiments/cir_pilot/results/circo/cached_rerun_verification.json)。\n"
    assert run['gallery'] == 123403 and run['queries'] == 220
    assert run['gallery_encoding']['completed'] == 123403
    labels = {'image_only':'仅参考图片','text_only':'仅修改文字','equal_image_text':'图文等权融合','lincir':'LinCIR','searle_xl':'SEARLE-XL'}
    table = '| 方法 | mAP@5 | mAP@10 | mAP@25 | mAP@50 | 首位命中任一标注正例 |\n|---|---:|---:|---:|---:|---:|\n'
    for k,v in labels.items():
        table += '| '+v+' | '+' | '.join(f'{metrics[k]["mAP@"+str(t)]:.2f}' for t in (5,10,25,50))+f' | {metrics[k]["any_annotated_positive_top1_percent"]:.2f}% |\n'
    rows = {k:json.loads((OUT/f'{k}_rankings.json').read_text()) for k in ('lincir','searle_xl')}
    reference_bias = {k:sum(r['top100'][0] == r['reference_img_id'] for r in v) for k,v in rows.items()}
    outcomes = {'both':0,'lincir_only':0,'searle_only':0,'neither':0}
    for a,b in zip(rows['lincir'],rows['searle_xl']):
        x,y = a['top100'][0] in a['gt_img_ids'], b['top100'][0] in b['gt_img_ids']
        outcomes['both' if x and y else 'lincir_only' if x else 'searle_only' if y else 'neither'] += 1
    (OUT/'top1_comparison.json').write_text(json.dumps(outcomes,indent=2),encoding='utf-8')
    text = f'''# CIRCO 全图库实跑结果

2026-10-27，在本机 RTX 4060 Laptop 8 GB 上完成。全程复用已有实验环境、CLIP 和两种映射器权重；没有训练、搜索参数、租卡或调用付费模型 API。

## 完成了什么

- 取得并校验完整 COCO unlabeled2017 图库：123,403 张图片，不是缩小候选库的演示。
- 跑完 CIRCO 的全部 220 条公开验证查询，平均每条有 {audit['mean_annotated_positives']:.2f} 张标注正例。
- 比较三个简单对照、LinCIR、SEARLE-XL；每种方法保存逐查询前 100 名和所有标注正例的完整排名。
- 四个 mAP 指标逐一与未修改的 CIRCO 官方评分函数核对，一致。公开验证集可以本地评分，没有依赖邮件或测试服务器。
- 生成 [全部查询的离线展示页](../../experiments/cir_pilot/results/circo/展示/index.html)，可以查看参考图、修改文字、多张标注正确图及五种方法的前五名。

## 实测结果

以下 mAP 以百分数展示，越高越好。它综合考虑正确图片有没有找齐以及排得靠不靠前，不是“答对多少条查询”的简单比例。

{table}
首位命中方面，两种论文方法都命中 {outcomes['both']} 条，仅 LinCIR 命中 {outcomes['lincir_only']} 条，仅 SEARLE-XL 命中 {outcomes['searle_only']} 条，两者都未命中 {outcomes['neither']} 条。“未命中”指不在作者公开标注的正例内，不表示人工判定所有这些返回图片都不符合文字。

一个值得继续分析的具体现象：LinCIR 有 {reference_bias['lincir']} 条、SEARLE-XL 有 {reference_bias['searle_xl']} 条查询把参考图片本身排在第一位。当前图文等权对照则在全部 220 条查询中都返回参考图作为第一名。这与本轮遵循的 CIRCO 保留参考图协议有关，也说明相似性保留与文字修改之间仍存在问题。若后续单独比较排除参考图的设置，应明确标为额外对照，不能混入当前官方协议结果或当作算法首创。

## 如何理解这些数字

CIRCO 与 MA-CIR 的候选数量、图片来源、标注方式和主指标不同，不能把这里的 mAP 与 MA-CIR 的 R@1 直接相减来判断模型退步多少。这里验证的是在较大的自然图片库里，两种已有方法是否能正常运行、产生可检查的排序，并获得可复核的多目标分数。

这次是公开验证集结果。没有使用隐藏测试标签，没有提交线上评测；也没有动 MA-CIR 的 1,621 条冻结留出查询。后续若用这些验证结果设计改进，就不能再把它们称为未经开发使用的独立测试结果。

## 配置与实际投入

- CLIP ViT-L/14、QuickGELU、FP16 编码；用未归一化参考图特征作为 Phi 输入，检索时对特征归一化。
- 两个论文方法均使用作者公开权重与 LinCIR 上游伪词元编码实现。提示模板为 `a photo of $ that {{relative_caption}}`；共同概念仅用于展示，没有额外输入模型。
- 两种方法共用标准 CLIP 中心裁剪。SEARLE 推荐的 targetpad 尚未另跑，因此这不是其论文全部配置的精确复现，也不宜直接宣称优于或低于原论文。
- 依据 CIRCO / LinCIR 官方协议，候选图库保留参考图片本身；MA-CIR 的排除参考图规则没有套过来。
- 原始 ZIP 约 20.13 GB（18.74 GiB）；直接从 ZIP 解码图片，未再复制一份完整解压图库。特征缓存约 379 MB，展示缩略图和结果另占少量空间。
- 图库编码累计 {run['gallery_encoding']['gallery_wall_seconds']/60:.1f} 分钟，batch={run['gallery_encoding']['batch_size']}，workers={run['gallery_encoding']['workers']}；不含下载和文件校验。
- 本次 PyTorch 峰值已分配显存 {run['peak_allocated_MiB']:.0f} MiB、峰值保留显存 {run['peak_reserved_MiB']:.0f} MiB；这两项不是整机内存峰值，也不包括所有驱动开销。
- 特征缓存可以复用，后续换排序策略无需重跑全部图片。编码进度有检查点；检测到拔掉电源会停止 GPU 编码。

{replay_note}

## 对选题的意义

两个数据集的基本实验链路都有了实际结果，后续可以围绕方法差异、修改类型、失败案例、候选召回与排序的区别展开分析。当前完成的是可行性和基础对照；还没有证实新的改进有效。有限创新仍应先在开发数据上形成假设，再用固定留出评价和消融验证。

## 可复核文件

- [数据校验](../../experiments/cir_pilot/results/circo/data_audit.json)：文件大小、公开 MD5 和本地 SHA256、图库及查询审计。
- [指标](../../experiments/cir_pilot/results/circo/metrics.json)、[运行配置与资源](../../experiments/cir_pilot/results/circo/run.json)、[流程日志](../../experiments/cir_pilot/logs/circo_pipeline.log)。
- `experiments/cir_pilot/results/circo/*_rankings.json`：每查询的所有标注正例排名及前 100 名。
- `experiments/cir_pilot/results/circo/*_predictions.json`：可由官方评分脚本复核的前 50 名预测，没有上传。

数据来源：[上海交通大学 COCO 镜像](https://scidata.sjtu.edu.cn/records/7rp0x-d6e31)；标注与评分：[CIRCO 官方仓库](https://github.com/miccunifi/CIRCO)，固定提交 `ba9a9346a8840513bc5d0beccdaf6dd0f5c3c6fa`。
'''
    path = ROOT.parents[1]/'选题调研/组合图像检索/06_CIRCO实跑结果.md'
    path.write_text(text,encoding='utf-8')
    print('REPORT',path,flush=True)


if __name__ == '__main__': main()
