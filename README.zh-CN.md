# GraphShift-Lab

**面向图分布偏移、域适应和时序链接预测的交互式科研实验室。**

[![CI](https://github.com/dezhi-research/GraphShift-Lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dezhi-research/GraphShift-Lab/actions/workflows/ci.yml)
[![Release v0.8.0](https://img.shields.io/badge/release-v0.8.0-0F766E)](https://github.com/dezhi-research/GraphShift-Lab/releases/tag/v0.8.0)
[![License MIT](https://img.shields.io/badge/license-MIT-22C55E)](LICENSE)

[English](README.md) · [在线体验](https://graphshift-lab.pithyebony2048.chatgpt.site) · [实验室导览](#实验室导览) · [时序基准](#时序基准) · [项目文档](#项目文档)

并排比较源域图与目标域图，对目标图施加受控偏移，再观察模型在独立测试集上的表现。Streamlit 界面支持简体中文和英语，可在 CPU 上运行。内置合成图可直接使用，无需下载数据集。

![GraphShift-Lab 中文概览，展示并排的图视图与域统计](docs/images/dashboard-zh.png)

## 在线访问

**[打开浏览器实验台](https://graphshift-lab.pithyebony2048.chatgpt.site)**即可比较合成图、调整边和标签偏移，并下载实验记录。浏览器版计算图结构指标，下方介绍的完整 Python 实验室包含模型训练与基准评估。

## 实验室导览

| 实验室 | 可以研究什么 |
| --- | --- |
| **总览 / 域兼容性** | 查看图统计和交互式节点连边图，检查源域与目标域的任务和特征定义能否直接比较。 |
| **偏移实验室** | 改变目标图的特征、边或标签，观察多数类和逻辑回归基线在干预前后的表现。 |
| **适应实验室** | 跨多个种子比较仅源域 GCN 与 CORAL-GCN，查看校准与配对迁移诊断。 |
| **时序实验室** | 按时间划分比较仅使用历史的节点对预测器。在时序基准中查看负采样、基线及不同边子集的结果。 |
| **神经时序实验室** | 运行快照式 Temporal GCN，在时序基准中比较仅节点对特征、仅图模型和融合模型。 |

可在侧栏通过 **Language / 语言** 切换界面。

<details>
<summary>查看实验室截图</summary>

![偏移实验室的目标图干预设置](docs/images/shift-lab.png)
![适应实验室的仅源域 GCN 与 CORAL-GCN 对比结果](docs/images/adaptation-lab-results.png)
![神经时序实验室中的原版快照 GCN 实验](docs/images/neural-temporal-lab-zh.png)

</details>

## 时序基准

打开**时序实验室**或**神经时序实验室**，在 **评价协议** 菜单中选择**共享样本基准**。

| 想看什么 | 怎么用 |
| --- | --- |
| 模型表现 | 在相同的目标域测试样本上比较 EdgeBank、时序逻辑回归、节点对特征 MLP，以及加入或省略节点对特征的时序 GCN。 |
| 负采样的影响 | 切换 Legacy、Random 和 Historical，观察模型在不同测试候选池上的表现。各策略共用同一组训练结果。 |
| 结果差异来自哪里 | 查看新边、重复边、时间窗口和配对模型差值。源域迁移与目标域监督参考分别报告。 |

### 实验结果

在一个合成域对、三组模型初始化种子的实验中，源域迁移 MLP 在 Legacy、Random、Historical 下的目标测试 ROC-AUC 均值分别为 **0.610、0.510、0.440**。[协议与完整结果](docs/experiments/stage9.md)解释了各策略的候选池和结果波动。[JSON 记录](docs/experiments/stage9-v1.json)包含种子、逐次指标和采样计数。

## 项目文档

| 主题 | 入口 |
| --- | --- |
| 早期实验协议、复现命令与实测结果 | [历史实验指南](docs/experiment-guide.md) |
| 仓库结构与评估隔离 | [架构文档](docs/architecture.md) |
| 部署与发布 | [公开部署](docs/deployment.md#public-access) · [部署文档](docs/deployment.md) · [发布镜像](https://github.com/dezhi-research/GraphShift-Lab/pkgs/container/graphshift-lab) |
| 版本变更 | [更新日志](CHANGELOG.md) · [最新发布](https://github.com/dezhi-research/GraphShift-Lab/releases/latest) |
| 参与项目 | [贡献指南](CONTRIBUTING.md) · [安全报告](SECURITY.md) · [行为准则](CODE_OF_CONDUCT.md) |

时序基准使用共享节点和静态特征的合成事件流。结果适用于这些事件流和所测训练预算。Cora、CiteSeer 和 PubMed 可用于静态图观察，首次使用时由 PyTorch Geometric 下载。

引用信息见 [CITATION.cff](CITATION.cff)。项目采用 [MIT 许可证](LICENSE)。
