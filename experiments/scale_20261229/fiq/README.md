# FashionIQ 人工标注扩容

## 来源和单位

- 原训练和开发使用项目保存的 Toptee.val 筛选版，完整保留 1,497 道训练题和 354 道开发题的旧口径。
- 新增训练来源为本地 Dress.val 和公开 Toptee.train。Shirt.val 作为自然语言迁移评测，此前已在项目早期研究中使用。人工描述和官方商品 ID 来自 [FashionIQ 官方库](https://github.com/XiaoxiaoGuo/fashion-iq)，Toptee.train 照片按[公开的 ASIN 与原图网址映射](https://github.com/hongwang600/fashion-iq-metadata)获取。原始文件校验值见 [fetch.py](fetch.py)。参考文献为 Wu 等人的 *The Fashion IQ Dataset: Retrieving Images by Combining Side Information and Relative Natural Language Feedback*，CVPR 2021。
- 一道题由一张参考图、两条英文比较描述和一个目标商品组成。两条描述按原顺序用空格拼接，作为一条输入。没有拆句或改写来增加样本。反向题在有向题数中单列，并额外报告无向对数和端点商品数。只有目标自然进入全库融合前 20 的题才进入训练。

## 构造和质检

1. 用 40 张图试取验证源可用。全量下载检查文件、格式、边长及可解码性，按 ASIN 保存 SHA-256 和尺寸，异常链接最多测试三个 CDN 域名。并发 12，单线程最多每秒两次请求。下载可续跑，成功图片逐文件原子写入，每 500 条更新账本。最终状态见 [下载账本](download.json)和[进度记录](fetch.log)。
2. 先登记原始 Toptee.val 全 5,373 件和旧裤装外测全 3,072 件，再依次处理 Dress.val、Shirt.val、Toptee.train。同 ASIN、同文件 SHA-256、同尺寸且解码 RGB 摘要相同者都排除。另排除 64 位 dHash 汉明距离不超过 5 且 32×32 RGB 平均绝对差不超过 4 的近似图片，并应用 [独立审计](../audit/preflight.py)提供的跨库排除表。对 Toptee.train 内部再按 pHash 距离不超过 7、dHash 距离不超过 10、缩略图 RGB 均方根误差不超过 12 的组合标准排除近重复对中顺序靠后者。近似阈值为保守筛查，可能排除相似款，仍可能漏掉不同角度图片或肉眼近似的不同编号商品。被排除的照片也登记指纹，用于后续筛查。
3. 两端任一商品不在保留集、描述缺失、目标等于参考、重复有向商品对或同参考同规范化文本的重复项都排除。仅对新增 Toptee.train 再剔除两类条目。一类是同参考同规范化文本却对应多个目标的整组歧义题，另一类是双句规范化后与 Toptee.val 任一双句相同的题。规范化按小写英文字母和数字分词，只用于质检。剔除表记录首个触发条件，详见 [dress](dress_audit.json)、[shirt](shirt_audit.json)、[toptee](toptee_train_audit.json)。
4. Toptee.train 按保留题参考与目标构成的连通分量切成三份。分量按规模降序排列，固定哈希打破并列，每次放入商品数最少的一份，未参与配对的商品作为单点分量。每题仅检索所属图库，三个图库无商品交叉。此设计使候选难度接近历史 5,241 件图库，不能解释为在 16,121 件完整图库上检索所得的召回率。
5. 各分库的 `queries.json` 只含题号、参考、原描述和保护属性，`labels.json` 单列答案。图片路径、排序和逐图校验值见 `paths.json`、`ids.json`、`hashes.json`。保护属性沿用上一轮 [top20.py](../../cir_pilot/scripts/top20.py) 的解析规则，只提取指定定义。标签中的 `kind` 按编辑短句上的原规则记录袖长、颜色和图案关键词组合。保护属性是被推测应保持的属性，和用户要求修改的属性含义不同。

## 如何复跑

在 `experiments/scale_20261229` 下使用原 CPU / 检索环境。原图和清单均在本地时，可以跳过下载。若需要重新获取图片，保留 `download.json` 可逐图验证并复现当时未下载成功的排除项。远端资源可能下架，保留本地快照最可靠。只在另做实验时使用 `fetch.py --retry-missing`，以免改变已冻结的数据。执行 `audit/preflight.py train` 前，需已生成 Fashion200K 的 `pants4` 和 `skirts` 图库，用于排除跨图库重复。

~~~powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$py = '..\cir_pilot\.venv\Scripts\python.exe'
& $py -X utf8 fiq/fetch.py
& $py -X utf8 audit/preflight.py val
& $py -X utf8 audit/preflight.py train
& $py -X utf8 fiq/prepare.py --top
~~~

用根目录脚本完成全部人工数据集的双路召回，冻结训练方案并完成 Shirt 评测后，再运行 `& $py -X utf8 fiq/quality.py --complete`。不带 `--complete` 可先统计已准备的池，未推理池及未计分 Shirt 的入围列为空。质检脚本只读取原始标注和冻结名次，使用 CPU。

## 统计字段

- [完整统计](quality.csv) 中 `all` 指该池筛选后全量题，`in20` 指自然入围的题。跨库汇总的 `gallery` 是各分库不同商品数之和，`products` 是实际参与这些题的参考和目标去重数，`active_components` 在当前行所指的题集上重新计数。训练子集分组仍使用全量题的连通关系。多个合计行相互包含。
- [按词项统计](quality_by_type.csv) 的 `lex_*` 是附加英文词典对编辑短句的命中数，允许一题多项，词典见 [quality.py](quality.py)。它只反映字面内容，不等于视觉属性标注或真实正确率。`same_two_captions` 指一题两条描述规范化后相同，`lt2_words_some_caption` 指至少一条描述少于两个词。这些提示项未被当作错误答案。
- [逐题质检](quality_rows.csv) 中 `rank=21` 统一代表未进入前 20，`text` 为质检使用的规范化文本。模型始终读取各池 `queries.json` 中的原文。

