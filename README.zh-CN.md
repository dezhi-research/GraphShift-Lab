# GraphShift-Lab

**面向图分布偏移、域适应和时序链接预测的交互式科研实验室。**

[![CI](https://github.com/dezhi-research/GraphShift-Lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dezhi-research/GraphShift-Lab/actions/workflows/ci.yml)
[![Release v0.8.0](https://img.shields.io/badge/release-v0.8.0-0F766E)](https://github.com/dezhi-research/GraphShift-Lab/releases/tag/v0.8.0)
[![License MIT](https://img.shields.io/badge/license-MIT-22C55E)](LICENSE)

[English](README.md) · [访问与部署](#快速开始) · [实验室导览](#实验室导览) · [时序基准](#时序基准) · [项目文档](#项目文档)

并排比较源域图与目标域图，对目标图施加受控偏移，再观察模型在独立测试集上的表现。Streamlit 界面支持简体中文和英语，可在 CPU 上运行。内置合成图可直接使用，无需下载数据集。

![GraphShift-Lab 中文概览，展示并排的图视图与域统计](docs/images/dashboard-zh.png)

## 快速开始

### 公开分享

仓库目前还没有可直接打开的公开演示地址。要让别人通过浏览器使用，请将仓库的 `main` 分支部署到 Streamlit Community Cloud，入口文件选 `app.py`，应用设为公开。部署成功后，把平台分配的 HTTPS 地址发给访客。访客打开链接即可使用，无需安装 Docker 或 Python。[公开部署和访客验证步骤](docs/deployment.md#public-access)

<details>
<summary>在自己的电脑上用 Docker 运行</summary>

可使用发布镜像运行 `v0.8.0`。镜像支持 `linux/amd64`。

```bash
docker pull ghcr.io/dezhi-research/graphshift-lab:latest
docker run --rm -p 127.0.0.1:8501:8501 ghcr.io/dezhi-research/graphshift-lab:latest
```

Docker 启动后，在运行 Docker 的同一台电脑上打开 [http://127.0.0.1:8501](http://127.0.0.1:8501)。如需运行下文的时序基准，请安装包含该基准的源码版本。[部署文档](docs/deployment.md)提供固定镜像版本、本地构建和 Compose 用法。

</details>

<details>
<summary>用 Python 3.11 运行源码</summary>

在仓库根目录创建并激活虚拟环境。

| 平台 | 命令 |
| --- | --- |
| Linux / macOS | 先执行 `python3.11 -m venv .venv`，再执行 `source .venv/bin/activate` |
| Windows PowerShell | 先执行 `py -3.11 -m venv .venv`，再执行 `.\.venv\Scripts\Activate.ps1` |

先安装 CPU 版 PyTorch，再安装锁定版本的项目依赖。

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m streamlit run app.py
```

Windows 用户也可通过 [Open-GraphShift-Lab.cmd](Open-GraphShift-Lab.cmd) 启动已经安装依赖的源码版本并直达实验室。

</details>

## 实验室导览

| 实验室 | 可以研究什么 |
| --- | --- |
| **总览 / 域兼容性** | 查看图统计和交互式节点连边图，检查源域与目标域的任务和特征定义能否直接比较。 |
| **偏移实验室** | 改变目标图的特征、边或标签，观察多数类和逻辑回归基线在干预前后的表现。 |
| **适应实验室** | 跨多个种子比较仅源域 GCN 与 CORAL-GCN，查看校准与配对迁移诊断。 |
| **时序实验室** | 按时间划分比较仅使用历史的节点对预测器。在时序基准中查看负采样、基线及不同边子集的结果。 |
| **神经时序实验室** | 运行快照式 Temporal GCN，在时序基准中比较仅节点对特征、仅图模型和融合模型。 |

可在侧栏通过 **Language / 语言** 切换界面。公开部署后，可在部署地址末尾加上 `/?lab=temporal&lang=zh`，生成中文版时序实验室的直达链接。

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

### 复现实验

在仓库根目录运行。

```bash
python -m experiments.run_stage9_benchmark --output experiments/results/stage9.json
```

在一个合成域对、三组模型初始化种子的实验中，源域迁移 MLP 在 Legacy、Random、Historical 下的目标测试 ROC-AUC 均值分别为 **0.610、0.510、0.440**。[协议与完整结果](docs/experiments/stage9.md)解释了各策略的候选池和结果波动。[JSON 记录](docs/experiments/stage9-v1.json)包含种子、逐次指标和采样计数。

## 项目文档

| 主题 | 入口 |
| --- | --- |
| 早期实验协议、复现命令与实测结果 | [历史实验指南](docs/experiment-guide.md) |
| 仓库结构与评估隔离 | [架构文档](docs/architecture.md) |
| Docker、Compose 与健康检查 | [部署文档](docs/deployment.md) |
| 版本变更 | [更新日志](CHANGELOG.md) · [最新发布](https://github.com/dezhi-research/GraphShift-Lab/releases/latest) |
| 参与项目 | [贡献指南](CONTRIBUTING.md) · [安全报告](SECURITY.md) · [行为准则](CODE_OF_CONDUCT.md) |

时序基准使用共享节点和静态特征的合成事件流。结果适用于这些事件流和所测训练预算。Cora、CiteSeer 和 PubMed 可用于静态图观察，首次使用时由 PyTorch Geometric 下载。

## 开发检查

```bash
python -m pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest
```

引用信息见 [CITATION.cff](CITATION.cff)。项目采用 [MIT 许可证](LICENSE)。
