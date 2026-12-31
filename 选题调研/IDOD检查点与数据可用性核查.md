# IDOD 检查点与数据可用性核查

核查日期：2026-10-26。只读取公开网页、论文 HTML、代码文本、文件列表和 HTTP HEAD 响应；没有下载数据集或模型，没有安装依赖或运行训练。HEAD 成功只说明文件端点当前可访问，不代表完整传输、解压和内容校验已通过。

## 结论

IDOD 原始数据有可获取渠道，但官方仓库目前不能视为完整、可直接复现的发布包。未找到 IDOD 专用训练检查点；仓库缺少被直接导入的数据加载文件，也没有找到实验逐图划分清单或准备脚本。按本组“减少训练和环境排障”的要求，目前不宜把它定为稳妥的主选题。若能从作者处取得配套检查点、完整代码和数据划分，可重新评估。

这不是证明作者没有检查点，也不是判断论文质量有问题，而是当前公开材料的可复现性审计。

## 1. 两种权重必须区分

| 资源 | 当前证据 | 判断 |
|---|---|---|
| 通用 ImageNet ResNet-18 权重 | `net/resnet.py` 读取 `./pre/resnet18-f37072fd.pth`；PyTorch 官方源码提供同名下载 URL，HEAD 200，46,830,571 字节 | 公开，约 46.8 MB；只是网络初始化权重 |
| IDOD 初始阶段训练检查点 | `train.py` 第 638 行固定读取 `./result/cub/resnet1/cub_resnet18_best_step_0.pth`；后续读取 `model_pa_state_dict` 和 `proxies_param` | 未找到公开文件或下载链接，不能用通用权重直接代替 |
| IDOD 后续阶段检查点 | README、当前目录和 Releases 中未找到对应发布材料 | 未核实公开；不能承诺直接加载模型做所有阶段的评价 |

官方 README 只有论文说明和一条运行命令，其中 `--epochs 0` 跳过初始阶段训练，随后代码仍会读取上述专用检查点。因此，“README 给了命令”不代表初次使用者可以直接运行。

如果自行训练，代码确实有初始阶段保存逻辑（第 629 行），但保存目录由参数拼接，后续加载目录却写死为 `cub/resnet1`；还需要修正路径并核对配置。ImageNet 预训练权重可以作为训练起点，但不能据此宣称免训练复现。即便拿到初始检查点，后续增量学习和投影器训练也并不会自动消失。

核查范围：当前 main 分支根目录、dataset 与 net 目录、README、相关脚本、Releases 和 Issues 页面，以及精确名称搜索。Releases 页面明确显示没有发布记录；未看到提供权重的公开 Issue。GitHub REST API 遇到限流，目录与发布状态改用公开 HTML 核查；未穷举历史提交、所有分支或私有资源。

来源：[官方仓库](https://github.com/HaobingLiu/IDOD)、[Releases](https://github.com/HaobingLiu/IDOD/releases)、[训练脚本](https://github.com/HaobingLiu/IDOD/blob/main/train.py)、[网络实现](https://github.com/HaobingLiu/IDOD/blob/main/net/resnet.py)、[PyTorch ResNet 源码](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py)。

## 2. 四个数据集的实际可访问情况

以下大小是下载包大小，不是解压后的磁盘占用，也不是训练内存需求。

| 数据集 | 原始数据公开情况 | 本次访问检查 | 对本项目的意义 |
|---|---|---|---|
| CUB-200-2011，200 类鸟 | Caltech 官方提供图片与标注包 | 官方包 HEAD 200，1,150,585,339 字节，约 1.15 GB / 1.07 GiB | 四个数据集中最适合作为首个验证对象；仍需 IDOD 的增量划分 |
| FGVC-Aircraft，论文采用 100 类 | Oxford/VGG 提供图片、标注和评价代码，页面明确测试标签已公开 | 官方包 HEAD 200，2,753,340,328 字节，约 2.75 GB / 2.56 GiB | 原始资源渠道明确；需补加载器和实验划分 |
| MIT Indoor67，67 类室内场景 | 官方页面仍在，写明 15,620 张图、原始包约 2.4 GB | 官方图片包 HTTP/HTTPS HEAD 均返回 404；官方 TrainImages.txt、TestImages.txt HEAD 200 | 官方入口不能直接视为可用；找到了另一研究团队的处理包，但不能当作原始全量包 |
| Stanford Dogs，120 类狗 | 是公开数据集，TensorFlow Datasets 官方实现列出图像、标注和划分地址 | Stanford 官方 HTTP 请求返回 502，HTTPS TLS 连接失败；本次未确认源站可用 | 有第三方镜像候选，源站失败不等于数据集不公开，但需要核对镜像完整性和标签映射 |

数据入口：

- CUB：[研究组页面](https://www.vision.caltech.edu/datasets/cub_200_2011/)、[CaltechDATA 文件记录](https://data.caltech.edu/records/65de6-vp158)。
- Aircraft：[官方页面](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/)、[Torchvision 官方加载实现](https://github.com/pytorch/vision/blob/main/torchvision/datasets/fgvc_aircraft.py)。VGG 页面部分描述仍写 102 类 / 10,200 张，Torchvision 当前说明及 IDOD 实验使用 100 类；本次没有打开数据包核验内部清单，实际使用时应核对类别表，不能照抄旧网页数字。
- MIT：[官方页面](https://web.mit.edu/torralba/www/indoor.html)、[另一研究团队的准备说明](https://github.com/vpulab/Semantic-Aware-Scene-Recognition/blob/master/Data/Datasets/MITIndoor67/README.md)、[其下载脚本](https://github.com/vpulab/Semantic-Aware-Scene-Recognition/blob/master/Scripts/download_MITIndoor67.sh)。脚本中的 `http://www-vpu.eps.uam.es/publications/SemanticAwareSceneRecognition/MITIndoor67.zip` HEAD 200，199,148,993 字节（约 199 MB）。该团队说明这是训练/验证处理包；未核实是否包含全量原图、是否缩放，不能用于保证 IDOD 原协议复现。
- Dogs：[TFDS 官方实现](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/datasets/stanford_dogs/stanford_dogs_dataset_builder.py)、[第三方 RMASD 镜像](https://huggingface.co/datasets/RMASD/stanford-dogs)。镜像文件列表可匿名读取：train.parquet 为 455,894,692 字节，test.parquet 为 321,284,737 字节，合计约 777 MB；test.parquet 的 HEAD 返回 200。只核对了元数据与测试文件端点，未核对图像、训练文件传输或与原始包的逐项一致性。TFDS 加载器仍指向 Stanford 源站，安装 TFDS 本身不等于绕过下载故障。

上述分类标签可用于本地评价；这里的关键不是 CIRCO 那样的隐藏测试答案。IDOD 在增量训练时应对模型隐藏新数据标签，但实验者可以保留标签用于评价，不需要自己逐图标注。不得把评价标签用于新类聚类或参数选择后再报告独立测试成绩。

## 3. 公开代码与论文数据协议之间还缺什么

### 缺少三个加载文件，连只跑 CUB 都受影响

`dataset/__init__.py` 无条件导入 `.mit`、`.dog`、`.air`，但公开 dataset 目录只有：

```text
__init__.py
base.py
cub.py
sampler.py
utils.py
```

三个文件的原始链接也返回 404。`train.py` 在开头就导入 dataset，因此按 Python 导入机制推断，依赖齐全后也会因这些缺失模块报错。这是静态代码检查的结论，没有在本机安装环境运行验证。可以修复导入并自行写加载器，但这是额外实现工作。

来源：[dataset 目录](https://github.com/HaobingLiu/IDOD/tree/main/dataset)、[导入文件](https://github.com/HaobingLiu/IDOD/blob/main/dataset/__init__.py)。

### 原始图像包不等于作者的实验划分

`dataset/cub.py` 要求目录：

```text
train_o / valid_o
train_n_1 / valid_n_1
train_n_2 / valid_n_2
train_n_3 / valid_n_3
```

论文给出了阶段比例：初始已知类占 70%，其余新类分三轮进入；训练和测试图片比例为 1:1。CUB 阶段累计类别数为 140、160、180、200。论文表 3 还规定各组训练图片在阶段间的比例：旧类为 87/7/3/3，第一组新类为 0/70/20/10，第二组为 0/0/90/10，第三组为 0/0/0/100。

但当前仓库未找到逐图文件清单、对应的数据准备脚本或现成目录。可以根据论文重新生成一个明确、可重复的划分，但不能证明与作者使用的具体样本一致。加载器使用 ImageFolder 的目录索引作为类别标签，因此阶段间文件夹顺序与类别编号也必须统一。

标准数据集自带的 train/test 列表不能不加处理就替代这个协议。例如 MIT 官方常用划分为每类 80 张训练、20 张测试，与论文的 1:1 和阶段流不是同一设置。

来源：[CUB 加载器](https://github.com/HaobingLiu/IDOD/blob/main/dataset/cub.py)、[论文表 2、表 3 与第 4.1 节](https://arxiv.org/html/2508.11173v1)。

## 4. 对选题的判断

当前最小可行的“数据入口”是 CUB；但“原论文复现入口”还没有打通。不建议现在租卡：租卡不能解决缺失检查点、缺失文件和划分不明确。

若继续考虑这个题目，值得向作者或老师确认的是一套配套资源：

1. CUB 初始阶段检查点（包括代理参数），以及可提供的阶段模型或投影器参数；
2. 对应检查点所用的类别顺序、每张图片所属阶段/训练测试划分及随机种子；
3. 完整代码、可运行环境版本与经过验证的运行命令。

本次没有向任何人发邮件或消息。能拿到上述材料，再进行小规模运行验证，才有依据估算 8 GB 显存下的适配工作和耗时。拿不到也并非完全不能做，但需要自行补代码、重建协议并训练初始阶段，已经不属于此前期待的省事复现方案。可以改做受其启发的类别发现项目，但应明确与 IDOD 原论文复现的区别。
