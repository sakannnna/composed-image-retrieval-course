# 实验目录

[答辩资料](../答辩资料/README.md) · [公开范围与附件](../公开清单.md)

| 现在想看什么 | 去哪里 |
|---|---|
| 位置要求、首轮与补测 | [最终实验报告](icar_20261229/实验报告.md) · [逐对看图](icar_20261229/实拍逐对核验.html) · [补测记录](icar_20261229/补测.md) |
| 训练规模、跨域、八库 | [扩容报告](scale_20261229/实验报告.md) · [八库总表](scale_20261229/results/general/transfer.csv) · [数据核查](scale_20261229/audit/README.md) |
| 最初的检索、六选一、选层与服装网络 | 在下方按实验名打开记录。早期 README 的结论对应当时的模型。 |
| 继续做实验 | [研究现状](../研究档案/00_项目现状.md) · [技术索引](../研究档案/02_技术方案与探索记录.md) · [评测协议](../研究档案/03_数据集与评测协议.md) · [失败和重试条件](../研究档案/05_失败尝试与经验.md) |

## 早期结果

| 目录 | 内容 |
|---|---|
| [results](cir_pilot/results/) | 20 组主实验和直接相关的对照。固定验证、微调、变化定位、六选一、选层、上衣与裤装 |
| [早期试跑](cir_pilot/results/) | smoke、pilot、development、CIRCO、第一批复核与展示 |
| [构题与对照](cir_pilot/results/) | 试标、合成训练、多题型横评、局部区域和开源模型比较 |
| [商品检索](cir_pilot/results/) | 四组 FashionIQ 旧对照、文字加入时机、换初检器 |

[迁移位置](../实验归档/历史实验位置.csv) · [制作文件与缓存](../实验归档/README.md)

公开版把 25 组历史实验放回 results 原路径，下面按原分类列出。无需创建 Windows 目录联接。

## results（20）

- [交叉四问_20261209](cir_pilot/results/交叉四问_20261209/README.md)
- [候选小排序模型_20261126](cir_pilot/results/候选小排序模型_20261126/实验结果.md)
- [全库多路召回_20261209](cir_pilot/results/全库多路召回_20261209/README.md)
- [单双图机制诊断_20261209](cir_pilot/results/单双图机制诊断_20261209/README.md)
- [双路学习重排_20261209](cir_pilot/results/双路学习重排_20261209/README.md)
- [变化定位_20261123](cir_pilot/results/变化定位_20261123/结果.md)
- [固定验证_20261118](cir_pilot/results/固定验证_20261118/README.md)
- [实物替换五选一_20261125](cir_pilot/results/实物替换五选一_20261125/实验结果.md)
- [对象选框与场景保留_20261123](cir_pilot/results/对象选框与场景保留_20261123/实验结论.md)
- [对齐补偿_20261123](cir_pilot/results/对齐补偿_20261123/对齐补偿结果.md)
- [属性干预与迁移_20261209](cir_pilot/results/属性干预与迁移_20261209/README.md)
- [成对训练与新场景验收_20261126](cir_pilot/results/成对训练与新场景验收_20261126/实验结果.md)
- [抗捷径检索_20261209](cir_pilot/results/抗捷径检索_20261209/README.md)
- [按指令选择融合方式_20261126](cir_pilot/results/按指令选择融合方式_20261126/实验结果.md)
- [查询编码器微调_20261124](cir_pilot/results/查询编码器微调_20261124/实验结果.md)
- [真实商品多改与漏改_20261126](cir_pilot/results/真实商品多改与漏改_20261126/实验结果.md)
- [空间关系逐层诊断_20261125](cir_pilot/results/空间关系逐层诊断_20261125/实验结果.md)
- [答辩补充_20261123](cir_pilot/results/答辩补充_20261123/前十补位核验.md)
- [自然召回与属性重排_20261209](cir_pilot/results/自然召回与属性重排_20261209/README.md)
- [语义变化_20261123](cir_pilot/results/语义变化_20261123/进一步研究实测.md)

## 早期试跑（8）

- [circo](cir_pilot/results/circo/metrics.json)
- [development](cir_pilot/results/development/metrics.json)
- [pilot](cir_pilot/results/pilot/metrics.json)
- [smoke](cir_pilot/results/smoke/metrics.json)
- [去参考图50对_20261118](cir_pilot/results/去参考图50对_20261118/评分报告.md)
- [展示](cir_pilot/results/展示/index.html)
- [方案改进_20261118](cir_pilot/results/方案改进_20261118/README.md)
- [方案试跑_20261118](cir_pilot/results/方案试跑_20261118/README.md)

## 构题与对照（11）

- [助手看图试标_20261124](cir_pilot/results/助手看图试标_20261124/看图核对.html)
- [合成训练对照_20261125](cir_pilot/results/合成训练对照_20261125/实验结果.md)
- [同类物体定向替换_20261124](cir_pilot/results/同类物体定向替换_20261124/实验小结.md)
- [多题型横评_20261125](cir_pilot/results/多题型横评_20261125/实验结果.md)
- [多题型独立复测_20261125](cir_pilot/results/多题型独立复测_20261125/实验结果.md)
- [局部区域上限对照_20261126](cir_pilot/results/局部区域上限对照_20261126/实验结果.md)
- [开放属性检索_20261209](cir_pilot/results/开放属性检索_20261209/README.md)
- [开源模型实测_20261126](cir_pilot/results/开源模型实测_20261126/实验结果.md)
- [新场景12组_20261124](cir_pilot/results/新场景12组_20261124/看图与结果.html)
- [新场景多改与漏改_20261126](cir_pilot/results/新场景多改与漏改_20261126/实验结果.md)
- [自然图库新题](cir_pilot/results/自然图库新题/实测.md)

## 商品检索（6）

- [FashionIQ候选覆盖_20261125](cir_pilot/results/FashionIQ候选覆盖_20261125/实验结果.md)
- [FashionIQ双条件复测_20261125](cir_pilot/results/FashionIQ双条件复测_20261125/实验结果.md)
- [FashionIQ微调与原版端到端对照_20261125](cir_pilot/results/FashionIQ微调与原版端到端对照_20261125/实验结果.md)
- [FashionIQ自然候选端到端_20261125](cir_pilot/results/FashionIQ自然候选端到端_20261125/实验结果.md)
- [query_timing_ab](cir_pilot/results/query_timing_ab/实验结果.md)
- [技术答辩_换初检对照](cir_pilot/results/技术答辩_换初检对照/tasks.json)

