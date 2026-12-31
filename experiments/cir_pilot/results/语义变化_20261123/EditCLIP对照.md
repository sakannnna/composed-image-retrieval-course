# FISD 的困难二选一：正式权重 EditCLIP 对照

同一参考图与同一句完整编辑指令，分别给指定目标和官方困难负例打分。在 FISD change 的 200 对上，EditCLIP 严格选对 **137/200（68.5%）**，平局 0 对，选错 63 对。该指标衡量两个给定候选的相对排序。

本组将作者 ICCV 2025 论文式（8）的 EditCLIP-to-Text 分数适配到 FISD。每张 RGB 图片按作者提供的 CLIP 预处理配置缩放、中心裁剪到 224、归一化，沿通道拼接参考图和候选图，计算编辑对视觉嵌入与原始完整指令嵌入的余弦相似度。用了作者正式 ViT-L/14 六通道权重；作者论文主要评价 Top-Bench-X，本表使用 FISD 指定候选，评价任务与官方论文表格不同。

先保存匿名候选 A/B 的 400 个原始分数，再读答案。全程 CPU、float32，无模型训练。两组计算分别采用四个线程，后一组在相同的四条指令上复算，八个候选分数逐位一致。从第一批开始到两段分数齐全约 15.1 分钟（不含下载及模型载入），两个进程的计算时长合计 18.0 分钟。固定权重版本为 a3122661219f34b5427daea824a95b51b2e993c3，1,712,946,164 字节，模型 SHA-256 已与 Hugging Face 官方 LFS 清单核对。本地复用的 CLIP 词表 49,408 项与 BPE 合并规则 48,894 条均与作者文件匹配，200 句输入的实际 token ID 逐条相同。

| 本组方法 | 本组严格选对 | 两者皆选对 | 仅 EditCLIP 选对 | 仅本组方法选对 | 两者皆错或平 |
|---|---:|---:|---:|---:|---:|
| 原双图核验 | 175/200 | 125 | 12 | 50 | 13 |
| 原双图＋方位与轮廓 | 175/200 | 125 | 12 | 50 | 13 |
| 局部语义变化 | 180/200 | 126 | 11 | 54 | 9 |
| 开发集校准的全图＋局部语义变化 | 181/200 | 126 | 11 | 55 | 8 |

在同一批配对上，开发集校准方案较 EditCLIP 多严格选对 44 对，差值为 +22.0 个百分点，按 200 个不同参考来源成对重采样的 95% 描述区间为 [+15.0, +29.5]。其中原双图核验单独就多选对 38 对。评价新增语义变化模块的贡献，应同时看原双图的 175 对和校准方案的 181 对。

[作者论文式（8）](https://openaccess.thecvf.com/content/ICCV2025/papers/Wang_EditCLIP_Representation_Learning_for_Image_Editing_ICCV_2025_paper.pdf) · [作者拼接与验证代码](https://github.com/QianWangX/EditCLIP/blob/e956ec6d3b08d8c13e85624994c7a6c5b268505a/src/open_clip_train/train.py#L330-L361) · [图像预处理配置](https://github.com/QianWangX/EditCLIP/blob/e956ec6d3b08d8c13e85624994c7a6c5b268505a/clip_ckpt/editclip_vit_l_14/preprocessor_config.json) · [固定模型权重](https://huggingface.co/QWW/EditCLIP/tree/a3122661219f34b5427daea824a95b51b2e993c3)

[匿名候选分数](editclip_blind_scores.json) · [逐题差值与配对统计](EditCLIP对照.json) · [预处理核对](editclip_preprocessing_check.json) · [冻结协议](editclip_plan.json)
