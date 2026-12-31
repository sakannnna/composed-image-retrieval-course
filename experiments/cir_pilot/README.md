# 组合图像检索本地实验

[项目入口](../../README.md) · [期末答辩主线](../../提交材料/期末答辩主线.md)

**实时演示**　双击[启动检索演示](demo/启动检索演示.cmd)即可打开本机页面。选择图库照片或上传 JPG、PNG、WebP，输入英文修改要求，比较 LinCIR 初检与 Qwen3-VL-2B 双图核验的前十名。该入口使用本项目现有的两套 Python 环境、GPU、权重和 CIRCO 图片索引。[选题调研记录](../../选题调研/组合图像检索/README.md)

**2026-11-18 阶段记录：固定验证全部完成。** [固定验证结果页](results/固定验证_20261118/index.html)汇总MA-CIR的1,621条固定留出和CIRCO的220条公开验证，比较LinCIR、原提示视觉重排、0.5优势回退与操作提示重排。两套提示和门槛在运行前固定，所有36,820条候选推理记录有效；CIRCO经官方评分器独立复算。原提示使MA-CIR首位命中从25.05%提高到38.31%，CIRCO mAP@10从12.27%提高到22.21%。操作提示的MA-CIR首位/前五命中为37.38%/85.19%，没有全面超过原提示的38.31%/84.21%。全部GPU进程已结束。

新报告另含误伤分账、配对统计、完整原图案例、候选覆盖、CIRCUS42诊断切片及实际时间/显存。MA-CIR原提示本次重排71.00分钟，操作提示128.02分钟；后者中途出现机器运行减速，不能把壁钟差全部归因提示长度。新文献、专用2B重排器和FISD等数据的核查及下一步取舍见[当时的计划](../../选题调研/组合图像检索/02_可做方案与投入.md)。以下第二轮、第一轮与10月记录保留为历史。

**2026-11-18第二轮历史：误伤审查与完整开发集。** [第二轮报告](results/方案改进_20261118/index.html)包含最初12次退化的原图、原因、保守策略、A/B失败记录和操作提示实验。这一阶段为开发探索，当时1,621条留出尚未评价。

完整292条中，原LinCIR命中74条，原直接视觉重排107条（R@1=36.64%，R@5=85.27%）；优势门槛0.5为105条（35.96%），误伤39→23。原100与新增192分开报告。A/B首token比较两种提示各126次都偏好A，已停止扩大这种评分形式；这不是对所有成对比较方法的否定。新的操作提示保留为独立`direct-edit`模式，旧提示、缓存和指标不被覆盖。

操作提示完整292条也已完成：R@1=34.93%（102条），R@5=88.01%（257条），63改善、35误伤；原12次误伤只救回1615。它提高了前五覆盖但降低首位命中，不能笼统称更准确。原提示扩样复用1000次、新增1920次，实际本次运行约9.1分钟；操作提示同样复用1000次、新增1920次，约10.2分钟。所有推理已结束，原图、缓存和失败结果保留。

本轮新增入口：`try_conservative_dev.py`只用缓存回放；`try_pairwise_guard.py`保留100条失败实验；`try_vlm_dev.py --development`运行完整292条，`--mode direct-edit`选新操作提示。新模式输出目录为`results/方案改进_20261118/vlm292_edit`，复算排名时用`replay_direct_ablation.py --development --mode direct-edit --vlm-dir results/方案改进_20261118/vlm292_edit`。`build_refinement_report.py`汇总完成结果，随后`plot_refinement_results.py`生成当前292条图表。两者使用现有系统Python即可，不启动模型。

**2026-11-18第一轮历史：扩展方案试跑。** [第一轮结果页](results/方案试跑_20261118/index.html)可查看完整表格和25条问题的候选对照，[案例图](results/方案试跑_20261118/case_comparison.png)展示两次改善和一次退化。

- 同100条MA-CIR开发查询：LinCIR首位命中25条，SEARLE-XL 23条，等权RRF 27条，Qwen3-VL-2B直接视觉重排38条。直接视觉重排纠正25条、误伤12条；纯语义排序是在首批25条后做的评分消融，后补的75条也从20条命中提高到30条。
- 同25条探针：LinCIR 20%，直接视觉32%，简化分项核验24%，软约束纯重排16%。格式失败与条件矛盾均记录，分项核验中1条因条件生成失败回退原排名。不同样本范围不能直接混比。
- 292条开发基线与融合已完成：LinCIR R@1=25.34%，等权RRF=27.74%。所有新方案保持1,621条留出未评价，尚未把新方案迁移到CIRCO。

本机8GB显存可运行当前Qwen3-VL-2B双图方案；峰值张量显存约4.1–4.2 GiB。权重从镜像下载并核对官方SHA256；下载临时分块已清理。`.vlm-venv`仅新增transformers 4.57.3/tokenizers 0.22.1，通过`.pth`复用原`.venv`的PyTorch及通用依赖。原检索环境保持原版本；搬迁工程时需更新该`.pth`中的绝对路径。

### 本轮复跑入口

下列命令从本目录执行，默认复用模型输出和图库缓存，不重新下载权重：

```powershell
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe scripts/run_pilot.py --development --workers 0
.\.venv\Scripts\python.exe scripts/try_fusion_dev.py --development
.\.vlm-venv\Scripts\python.exe scripts/try_vlm_dev.py --model-path weights/Qwen3-VL-2B-Instruct --mode direct --num-queries 100 --output-dir results/方案试跑_20261118/vlm100
py -3.12 scripts/replay_direct_ablation.py --vlm-dir results/方案试跑_20261118/vlm100
py -3.12 scripts/build_trial_report.py
```

25条条件及分项核验使用默认`results/方案试跑_20261118/vlm`目录与`--mode constraints`、`--mode structured-v2`。软约束脚本为`try_soft_constraints_dev.py`，只需已有条件与CLIP缓存。原版`structured`在31次调用持续格式失败后停止，作为失败记录保留，不必继续运行。资源表的时间是模型调用累计值，尚未覆盖读图、预处理和端到端检索延迟。

以下保留10月历史基线记录，后续结论以本轮结果页为准。

2026-10-27：CIRCO 完整 123,403 张图库与 220 条公开验证查询已运行完成。五方法指标与官方评分一致，缓存重跑的指标及前 100 名也完全一致。首次图库编码约 39.6 分钟，缓存后整套重跑约 23.8 秒；本次峰值张量显存约 1,266 MiB。详见 [CIRCO 实跑报告](../../选题调研/组合图像检索/06_CIRCO实跑结果.md) 和 [全部查询展示](results/circo/展示/index.html)。

2026-10-26 已在本机 RTX 4060 Laptop 8 GB 上完成 MA-CIR 开发试跑。使用完整 2,298 张候选图库，预先固定 100 条开发查询，比较三个简单对照、LinCIR 和 SEARLE-XL；另计算一次固定等权 RRF 对照。没有训练模型，也没有评价预留查询。

直接打开 [离线展示页](results/展示/index.html)，或阅读 [实跑报告](../../选题调研/组合图像检索/05_首次实跑结果.md)。展示页使用本地缩略图，不需要启动模型或联网；移动给组员时一起复制 `results/展示/` 文件夹。

## MA-CIR 已验证结果

| 方法 | R@1 | R@5 | R@100 |
|---|---:|---:|---:|
| 仅参考图片 | 18% | 70% | 90% |
| 仅修改文字 | 13% | 33% | 65% |
| 图文等权融合 | 21% | 78% | 92% |
| LinCIR | 25% | 77% | 98% |
| SEARLE-XL | 23% | 80% | 97% |
| 两方法固定等权 RRF | 27% | 81% | 98% |

这些数字只对应固定开发样本，不能当作论文的全量基准成绩或未见测试成绩。RRF 参数预先固定为 alpha=0.5、k=60、每方法前 100 名，没有搜索最优参数。相对 LinCIR，首位命中改善 4 条、退化 2 条，不据此宣称显著提升。

## 复用已有环境和结果

本项目环境为 `.venv/`，Python 3.12.10、PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124、transformers 4.36.2。已检查包依赖无冲突。其他项目的环境没有修改。已有系统 Python 的 Matplotlib 用于绘图，未在本环境重复安装。

从本目录运行：

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe scripts/run_pilot.py --batch-size 8 --workers 2
.\.venv\Scripts\python.exe scripts/verify_pilot.py
.\.venv\Scripts\python.exe scripts/analyze_pilot.py
.\.venv\Scripts\python.exe scripts/build_gallery.py
py -3.12 scripts/plot_results.py
```

第一条命令复用已有图库特征，不重新下载或编码。`--smoke` 只运行已固定开发样本中的前 20 条。程序在 GPU 编码期间临时保持系统唤醒，退出后自动解除；未修改系统电源方案，检测到断电会停止编码并保留分批结果。

如要在另一台机器安装，先检查那里是否已有兼容环境。确实缺少时，在新建环境内使用 `requirements.lock.txt`，普通依赖选择清华源，CUDA 轮子使用上海交大镜像及其官方哈希。不要直接给其他课程环境升级或降级。模型不依赖在线 API。

## 文件与协议

- `data/MACIR_dataset/`：已验收的原始图片与元数据。ZIP 保留用于复核和迁移。
- `weights/`：CLIP、LinCIR、SEARLE-XL 权重及下载清单。HF 模型固定 revision，并核对原站 LFS SHA256；SEARLE 从作者 Release 下载，记录本地 SHA256。
- `vendor/lincir/` 与 `vendor/macir/`：官方仓库固定版本。SEARLE Git 克隆连接失败后，以 `vendor/searle_reference/` 保存固定提交的核心源码、说明与许可证，未伪装成完整仓库。
- `results/frozen_split.json`：按来源图片及编辑家族分组的固定查询划分。292 条开发、1,621 条留出。100 条试跑查询从开发部分按类型确定性抽取，不是独立随机测试样本。
- `cache/`：按图库清单、模型哈希和预处理配置区分缓存。保留未归一化图像特征供 Phi 使用，检索时归一化；相同特征可供两方法复用。
- `results/pilot/`：每方法逐查询前 100 名、目标完整排名、指标、耗时、同源候选诊断、官方评分核对与固定 RRF 对照。
- `results/展示/`：可切换 100 条查询的 HTML、12 个选定案例拼图、3 张统计图、浏览器检查截图。
- `logs/`：下载、安装、数据检查和模型运行日志。

MA-CIR 候选图库始终完整，每条查询只剔除其参考图本身，按官方指定目标计分。CIRCO 按其官方协议保留参考图，使用多正例 mAP，两个协议不能混用。公开参考图和目标可以进入图库编码，不等于拿留出查询标签训练；本轮未做任何训练或使用留出查询结果调参。

LinCIR 与 SEARLE-XL 在本轮共用 OpenAI CLIP ViT-L/14、QuickGELU 和标准 CLIP 预处理，遵循 MA-CIR 默认比较方式。SEARLE 原方法建议 targetpad；当前分数不等于其原论文配置的完整复现。简单等权图文基线先分别归一化图像与文字特征，再等权合并。官方 MA-CIR 的 `text_image` 原始特征相加并非完全相同定义。

`run_pilot.py` 直接导入 LinCIR 的 Phi，并提取其原始伪词元编码函数运行，省去训练及在线演示所需的无关依赖。`verify_pilot.py` 对同一份保存特征直接调用上游 MA-CIR 评分函数，五个基础方法所有出现的语义分组 R@1 均一致（浮点容差内）；另核对排除参考图和目标排名的已知小例。

后续仍需 SEARLE targetpad 设置核对、正式留出评价、系统案例复查和扩展消融。不要覆盖冻结划分或把当前开发分数改名为测试成绩。

## CIRCO 复跑

从本实验目录执行，复用完整 ZIP、已验收的元数据及特征缓存：

```powershell
.\.venv\Scripts\python.exe scripts/run_circo.py
.\.venv\Scripts\python.exe scripts/build_circo_gallery.py
.\.venv\Scripts\python.exe scripts/report_circo.py
```

`data/circo/unlabeled2017.zip` 保持原始压缩包形式，读取时直接解码，不额外解压 12 万个文件。`results/circo/` 保存官方格式预测、逐查询前 100 名及分数、所有标注正例的完整排名、指标和耗时。`verify_circo_rerun.py` 可核验缓存复跑与既有结果的一致性。首次运行记录保留在 `first_run.json`。

CIRCO 的源码和评分来自 `vendor/circo/`，固定提交 `ba9a9346a8840513bc5d0beccdaf6dd0f5c3c6fa`。下载曾遇到镜像断流，最终用镜像已完成分块与官方 S3 分块合并，并核对原始文件 MD5；相关脚本仅供缺文件时恢复，不必重复下载。

## 来源

- [LinCIR](https://github.com/navervision/lincir)，提交 `1dec42d118da816be2a43fd43cc0746e05f63881`。
- [MA-CIR](https://github.com/jaeseokbyun/MACIR)，提交 `50e33027a0ee1d0be1bcc7b0c170b8b88d75565a`。
- [SEARLE](https://github.com/miccunifi/SEARLE)，核心源码提交 `a9c314ba4b6e6e14be5a9c3fdf6b66e6a0c23e37`。
- [CLIP 权重](https://huggingface.co/openai/clip-vit-large-patch14)、[LinCIR 发布权重](https://huggingface.co/navervision/zeroshot-cir-models)。各自完整 revision 与哈希见 `weights/*/download_manifest.json`。

上游代码、模型及数据的许可按原项目保留。本项目用于课程研究；不重新宣称上游方法和模型为本组原创。
