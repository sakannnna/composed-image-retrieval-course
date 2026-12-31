# 抗捷径六选一测试集

[结果与复算](../../results/抗捷径检索_20261209/README.md) · [题目](queries.json) · [答案](answers.json) · [锁定清单](lock.json) · [构建代码](../../scripts/anti_set.py)

来源为 [What’s “up”？](https://aclanthology.org/2023.emnlp-main.568/) Controlled A，使用相邻目录 whatsup_paired_transfer_20261126/images 下由 SHA-256 命名的原始照片。项目已有 400 张，实际引用 208 张。本目录仅存重组后的题和标注，移动时需保留相对路径。种子 20261209，题目 SHA-256 为 85b691d39eb5088d5f1c3e7a48d3abf09fee91ee3a514f3c6c724c67c8825ad3。

椅子、扶手椅和桌子组成六种有方向的家具切换，每种四组移动、四组换物。参考家具不同于所有候选的家具，因此“两项未改”仍是一张独立照片。移动题保留类别，位置可选原位置和两个不同新位置。换物题保留相对位置，物体可选原类别和两个不同新类别。每组 2 种保留值 × 3 种改变项取值共 6 张，顺序固定。每组 2 个参考 × 2 个目标 × 2 种句序共 8 问。组内四张图片先后是正例，每张对应两种句序。

queries.json 只含 qid、reference、instruction、candidates。answers.json 用 qid 连接，gold 从 0 计，errors 按候选顺序给出角色。correct 为唯一正确，extra 为达到目标却多改保留项，wrong_value 为保留正确但改为另一新值，no_change 为两项都没改，wrong_axis 为只改了该保留的项，both_wrong 为保留错且选另一新值。不要把 qid、文件名、来源标注或组内编号输入模型。

固定候选及任一条文字，两张参考的正确答案不同。固定参考及句序，两个目标的答案也不同。因此只用一路信息或丢掉目标值的确定性方法最多答对一半，无法整组通过。该上限假设模型看不到样本 ID、答案及其他旁路信息。随机均匀猜测的逐题期望为 1/6，最常见固定槽位为 70/384。对两路证据分别打分再相加也有可能全对，不能用这组题证明某种特定内部交互机制。

如需重建，仅在副本中从 experiments/cir_pilot 运行 .venv/Scripts/python.exe -X utf8 scripts/anti_set.py，再与锁定清单核对。它会重新写入三个 JSON 文件。
