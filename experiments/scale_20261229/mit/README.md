# 物体状态变化检索

图像和目录标签取自 [MIT-States 与 UT-Zappos 的公开归档](https://huggingface.co/datasets/AaronWu901225/MIT_states_UT_zappos/tree/d3f1d1b05431a92aed318c5dd9f660866fcfa2a6)。[MIT-States 原研究](https://web.mit.edu/phillipi/www/posters/states_and_transformations_poster_small.pdf)把物体名词和状态形容词组合起来。本轮自建的是单一目标的全库检索任务，不能与原分类任务直接比较。下载脚本在本地分块续传，核对文件大小及来源 SHA-256，仅读取图像数据和目录标签。

## 从照片到查询

1. 排除 `adj` 这类没有具体状态名的目录。保留至少两种状态的物体名词。按固定哈希排序，前四分之一的名词（61 类）专用于测试，其余 184 类只用于训练。
2. 每个小图库每个“名词、状态”最多选一张图，按图库和文件名的固定顺序选图。测试只建一库，训练最多建五库，每次用不同实图。图库内固定干扰项，未参与配对的物体仍可作为候选。对参与构题的图片，不在其他题对重复使用。
3. 在同一名词下，用循环配对依次选取不同的状态组合。每一对正反各出一问，英文为 `make it <新状态> instead of <旧状态>`，不透露物体名词。参考图指示物体类别。脚本断言同一“名词、原状态、新状态”组合不重复。只要一个方向未能召回目标，它就不会进入训练。
4. 先导审计找到一张与 CIRR 验证图相同但比例不同的狗照片，以及两张同源卫星图。在计算特征前排除两张，使用同类别哈希次序中的下一张。初始记录存于 `pilot_before_review/` 和 [复核表](../audit/manual_review.csv)，最终使用 [manifest.json](manifest.json) 与各库的 `files.json`、`hashes.json`。
5. 合计 6,230 道候选训练题（3,115 个无向图对），另测 468 题（234 对）。统计不确定性时以留出名词为单位。不同图片可有相同词组；名词留出仅保证与这五个 MIT 训练库不交叉，其他数据源仍可能包含相应物体类别。

新旧状态可能同时成立，例如“大”和“毛茸茸”并不互斥。图中其他细节也可能改变。图片来自目录标签，未人工逐题核对，这一自动任务衡量指定组合的检索能力。每库一个状态样例提供唯一目录目标，不能保证视觉上的唯一合理解。

## 构建

在 `experiments/scale_20261229` 下运行。首次下载需要网络，已存在的数据包先校验再复用。

~~~powershell
$py = '../cir_pilot/.venv/Scripts/python.exe'
& $py -B -X utf8 mit/download.py
& $py -B -X utf8 mit/build.py
& $py -B -X utf8 audit/scenes_scan.py --strict
~~~

`mit/build.py` 仅在已有清单和本次输出完全一致时复用原记录。若要变更图片源、划分或配对规则，需使用新的实验目录。
