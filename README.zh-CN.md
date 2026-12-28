<div align="center">

# GraphShift-Lab 中文指南

### 面向图分布偏移与域适应的交互式科研实验平台

**观察 · 偏移 · 适应 · 预测 · 解释**

[![CI](https://github.com/dezhi-research/GraphShift-Lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dezhi-research/GraphShift-Lab/actions/workflows/ci.yml)
[![Container](https://github.com/dezhi-research/GraphShift-Lab/actions/workflows/docker.yml/badge.svg?branch=main)](https://github.com/dezhi-research/GraphShift-Lab/actions/workflows/docker.yml)
[![Release v0.8.0](https://img.shields.io/badge/release-v0.8.0-0F766E)](https://github.com/dezhi-research/GraphShift-Lab/releases/tag/v0.8.0)
[![GHCR image](https://img.shields.io/badge/GHCR-graphshift--lab-2496ED?logo=docker&logoColor=white)](https://github.com/dezhi-research/GraphShift-Lab/pkgs/container/graphshift-lab)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit 1.69](https://img.shields.io/badge/Streamlit-1.69.0-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests 292 passed](https://img.shields.io/badge/tests-292%20passed-success)](https://github.com/dezhi-research/GraphShift-Lab)
[![License MIT](https://img.shields.io/badge/license-MIT-22C55E)](LICENSE)
[![UI English / 简体中文](https://img.shields.io/badge/UI-English%20%2F%20%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-0F766E)](#stage-6中英双语网页)

[English](README.md) · **简体中文** · [快速开始](#快速开始网页版) · [Stage 6 双语](#stage-6中英双语网页) · [Docker 部署](#docker-部署stage-7)

<img src="docs/images/neural-temporal-lab-zh.png" alt="中文 Neural temporal lab：Temporal GCN 指标与负结果提示" width="94%" />

**九个阶段、一个浏览器工作台、无需 GPU。**

从图域诊断、受控偏移、GCN 域适应，到因果时序链接预测、神经时序模型、完整的
English / 简体中文界面、可复现的 CPU-only Docker 部署包，以及已公开发布的 GHCR 镜像与社区版本。

</div>

GraphShift-Lab 是一个面向图分布偏移与图域适应的科研工作台。**网页版为主要使用方式**，整个网页界面支持 English / 简体中文即时切换，并提供 CPU-only Docker / Compose 部署、GHCR 公开镜像、GitHub Release 与社区贡献文档：

- **Overview**：并排查看源域 / 目标域图，检查完整图统计、交互式结构和度/类别分布。
- **Shift lab**：用可控配方修改目标域特征、边和标签，查看偏移摘要及非神经基线结果。
- **Adaptation lab**：在网页上运行多种子 GCN 与 CORAL-GCN 实验，查看迁移诊断、校准指标和可复现记录。
- **Temporal lab**：在共享节点空间的合成时序域上运行严格因果的动态图链接预测分析，查看时间切分、边活动图、ROC-AUC/AP 与源域迁移差距。
- **Neural temporal lab**：运行 Stage 5 的两层 snapshot Temporal GCN + 因果 pair-feature 融合；查看多种子 target-test ROC-AUC/AP、目标域监督参考和明确的负结果提示。
- **Domain compatibility / Methodology**：检查两域任务是否兼容，阅读统计、偏移、评估协议与限制说明（中文界面提供完整中文方法论）。

**为什么值得使用 / Star：**

- **完整研究链路**：观察图域 → 受控偏移 → 源域基线 → GCN/CORAL-GCN → 因果时序 → 神经时序；
- **泄漏隔离是一等设计约束**：目标域测试标签不参与拟合/选参；时序特征只看预测时间之前的历史；
- **诚实的科研表达**：Stage 5 默认神经模型没有超过 Stage 4 基线，我们把这个负结果放在网页、方法论和文档里；
- **网页优先 + 双语**：6 个页面、侧栏语言切换、`?lang=zh` 可收藏链接、直达实验链接、Windows 一键启动；
- **CPU 离线可复现**：292 个离线测试通过、Ruff 检查、精确随机种子、配置与 JSON 记录；
- **可部署**：CPU-only Dockerfile、非 root 用户、健康检查、Compose、GitHub Actions 容器构建与 HTTP/import 冒烟测试；
- **已公开发布**：可从 GHCR 直接拉取 CPU-only 镜像；v0.8.0 GitHub Release、CHANGELOG、贡献指南、安全策略与 Issue/PR 模板齐全；
- **开源 MIT**：模块化代码与清晰扩展点，适合教学、实验原型与进一步研究。

默认 Synthetic Source / Synthetic Target 数据对可完全离线使用。网页默认不依赖 CUDA 或 PyGDA；Stage 3 的 PyGDA / 外部适应算法适配器尚未集成，当前实现的是项目内置的两层 GCN 与 CORAL-GCN。Stage 4/5 使用独立的时间域数据对，不替代侧栏的静态节点分类数据集选择。Stage 5 默认合成切分上的神经源域迁移结果**没有超过 Stage 4 的 pair-logistic 基线**，页面和 README 都明确标为负结果。

![GraphShift-Lab 网页 Overview](docs/images/dashboard.png)

## Stage 9 时序评价基准

在 **时序实验室** 或 **神经时序实验室** 的 **评价协议** 中选择 **Stage 9 共享样本基准**。
运行后可比较时序逻辑回归、EdgeBank、配对特征 MLP、仅时序 GCN、时序 GCN + 配对特征。
页面可切换负采样策略和监督口径，并查看新边、重复边、时间窗口和配对消融结果。
两个页面默认仍呈现原版 Stage 4/5 协议。

```bash
python -m experiments.run_stage9_benchmark --output experiments/results/stage9.json
```

源域迁移仅用源域训练标签，目标域监督参考独立使用目标域训练标签。
记录分别保存数据生成、负采样和模型初始化种子。默认实验使用单一合成域对和固定负采样种子，
三次初始化产生的差异只描述当前实验条件。详见[协议与实测结果](docs/experiments/stage9.md)
和[完整 JSON 记录](docs/experiments/stage9-v1.json)。

## Stage 8：GHCR 镜像与社区发布

Stage 8 把可部署版本真正发布出来，开发者无需先克隆仓库或安装 Python 即可拉取镜像：

```bash
docker pull ghcr.io/dezhi-research/graphshift-lab:latest
docker run --rm --name graphshift-lab --publish 8501:8501 \
  ghcr.io/dezhi-research/graphshift-lab:latest
```

已发布标签：`latest`、`v0.8.0`、`sha-<12>`（不可变提交标签）；镜像为 **linux/amd64** CPU-only。
GHCR 包页：<https://github.com/dezhi-research/GraphShift-Lab/pkgs/container/graphshift-lab>。

GitHub Actions **Container** 工作流只有在 `main` 上的 push 或手动触发、且在容器健康接口/HTTP 200/import 冒烟测试通过后，
才使用 `GITHUB_TOKEN` 登录 GHCR 并推送；Pull Request 只构建和冒烟，不会发布镜像。

其他公开交付：

- **[GitHub Release v0.8.0](https://github.com/dezhi-research/GraphShift-Lab/releases/tag/v0.8.0)**
- [CHANGELOG.md](CHANGELOG.md)：Stage 1–8 变更记录
- [CONTRIBUTING.md](CONTRIBUTING.md)：开发环境、测试命令、科研完整性规则与 PR 清单
- [SECURITY.md](SECURITY.md)：安全漏洞私密报告渠道与公开部署注意事项
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)、Bug/Feature Issue Forms、Pull Request 模板

## Stage 6：中英双语网页

用侧栏顶部的 **Language / 语言** 选择器即可即时切换整个界面：导航、按钮、指标、表格列、
图表坐标轴与悬停提示、callout、方法论和页脚都会切换。语言在同一会话的页面切换中保持，
也可以用 URL 固定：

```text
http://127.0.0.1:8501/?lab=neural&lang=zh&seed=42
```

- `lang=zh` → 简体中文；
- `lang=en` → English；
- `seed=42` → 固定工作区随机种子；
- 直达链接初次应用后，不会妨碍你后续在侧栏修改语言或种子。

<p align="center">
  <img src="docs/images/dashboard-zh.png" alt="中文 Overview：语言选择器与直达实验入口" width="48%" />
  <img src="docs/images/neural-temporal-lab-zh.png" alt="中文 Neural temporal lab：指标与负结果提示" width="48%" />
</p>

更完整的英文介绍、徽章、亮点、Stage 对照表与精选结果见 [English README](README.md)；本页仍以中文网页操作流程为主。

## Docker 与 GHCR 部署（Stage 7–8）

Stage 7 增加了可复现的 CPU-only 部署包，Stage 8 将构建好的镜像公开发布到 GHCR。默认合成演示不需要任何密钥、上传数据或 GPU：

```bash
# 直接拉取公开镜像
docker pull ghcr.io/dezhi-research/graphshift-lab:latest
docker run --rm --name graphshift-lab --publish 8501:8501 \
  ghcr.io/dezhi-research/graphshift-lab:latest
```

也可以从源码本地构建：

```bash
docker build --tag graphshift-lab:local .
docker run --rm --name graphshift-lab --publish 8501:8501 graphshift-lab:local
```

打开 `http://127.0.0.1:8501/`，或直接访问 `http://127.0.0.1:8501/?lab=neural&lang=zh&seed=42`。
也可以用 Compose：

```bash
docker compose up --build
```

镜像使用 Python 3.11 slim，先安装 CPU-only PyTorch 2.7.1 固定版本，再装其余 pinned requirements；
以非 root `appuser` 运行，支持自定义 `PORT`，并通过 `/_stcore/health` 做健康检查。
GitHub Actions 的 **Container** 工作流会构建镜像、启动容器、等待健康接口返回 `ok` 与 HTTP 200、
在镜像内检查 `streamlit`/`torch` 导入与双语消息目录，然后清理容器；在 `main` 上还会发布 `latest`、`v0.8.0`
与 `sha-<12>` 标签到 GHCR（PR 不发布）。

完整部署说明见 [docs/deployment.md](docs/deployment.md)：包括 Docker、Compose、Streamlit Community Cloud
和轻量 CPU VM/容器主机。**当前没有公网托管的 Streamlit URL**——公开仓库和可移植部署包不等于已经部署上线；
创建公网链接需要托管账号或服务器。本机验证环境没有 Docker，镜像构建与冒烟测试由 GitHub Actions 托管 runner 验证。

## 快速开始（网页版）

### 环境要求

- Python 3.11
- CPU 即可；无需 CUDA；无需安装 PyGDA
- Windows / Linux / macOS

当前工作目录中已经包含可用的 `.venv`（Python 3.11.18、CPU-only PyTorch 2.7.1）。如需重新安装：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
```

Linux / macOS 可将激活命令替换为 `source .venv/bin/activate`，其余命令相同；macOS 通常可跳过 CPU 专用 PyTorch 索引行。若只需使用网页端、不需要测试和 Ruff，可把最后一行的 `".[dev]"` 改为 `"."`。

### 启动

在项目根目录执行：

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

打开终端显示的 URL（默认 `http://localhost:8501`）。如需更换端口：

```powershell
streamlit run app.py --server.port 8502
```

> 请始终从项目根目录启动，以便 `configs/`、`assets/` 和相对数据路径正确定位。

### 直达链接与一键启动（不再层层点击侧栏）

现在不需要在侧栏里反复寻找页面，可以直接用 URL 打开某个 Lab，并可用 `seed` 固定随机种子：

| 直达地址 | 打开页面 |
| --- | --- |
| `http://127.0.0.1:8501/?lab=shift` | Shift lab |
| `http://127.0.0.1:8501/?lab=adaptation` | Adaptation lab |
| `http://127.0.0.1:8501/?lab=temporal` | Temporal lab |
| `http://127.0.0.1:8501/?lab=neural` | Neural temporal lab（Stage 5） |

例如 `http://127.0.0.1:8501/?lab=neural&seed=42` 会直接打开 Neural temporal lab 并使用工作区种子 42。Overview 顶部也新增了 **DIRECT ACCESS** 四个一键入口。

Windows 用户可以直接双击项目根目录的 **`Open-GraphShift-Lab.cmd`**：脚本会检查本地 `.venv`，若服务未运行则自动启动，等待健康检查通过，再在默认浏览器打开 Neural temporal lab。也可以在终端指定其他页面：

```powershell
.\Open-GraphShift-Lab.cmd temporal
.\Open-GraphShift-Lab.cmd adaptation
.\Open-GraphShift-Lab.cmd neural
```

这些直达链接依赖本地正在运行的 Streamlit 服务，不是公网托管链接；公网部署需要额外的托管账号和配置，本项目没有声称已做到。

## 网页页面导览

### 侧栏：选择实验对象

侧栏的 **Source domain / Target domain / Random seed** 是全局工作区设置：

- 所有页面共享同一组源域、目标域和随机种子；
- 在页面间切换时，这组选择会保留；
- 更改源域、目标域或随机种子后，Shift lab / Adaptation lab 会针对新工作区运行；Temporal lab / Neural temporal lab 使用自己的共享节点时序域，但会复用侧栏的 Random seed。

内置可选数据集：

- **Synthetic Source**、**Synthetic Target**：离线合成图，默认演示组合；
- **Cora、CiteSeer、PubMed**：通过 PyTorch Geometric Planetoid 获取的真实引文图，首次需要网络。

源域与目标域并不是任意组合都构成合法域适应任务。兼容性页面会分别检查 **Task、Feature dimension、Feature semantics、Class count、Label semantics**。不兼容时可以在 Overview 观察图，但 Shift lab 和 Adaptation lab 会阻止评分实验。

### Overview：源 / 目标域总览

- 源域与目标域并排的指标卡片：节点数、边数、特征维度、类别数、平均度、密度；
- 两个交互式 Plotly 图：支持滚轮缩放、拖动平移、节点悬浮信息、按类别着色、按度调整节点大小；
- 完整图的度分布和类别分布；
- 数据集基本信息对比表；
- 当图超过 `max_plot_nodes` 时显示采样子图；采样子图的节点度和悬浮信息只描述该子图，卡片与分布图始终基于完整图。

### Domain compatibility：数据契约与兼容性

- 展示源域 / 目标域契约表；
- 逐项展示五项检查的通过或失败及原因；
- 真实数据集（如 Cora 与合成目标域）通常不兼容，页面会明确警告，不把它当作合法迁移基准。

### Shift lab：Stage 2 受控偏移

进入 **Shift lab** 后：

1. 在 **Controlled shift recipe** 中调整 Feature offset / scale / noise、Edge drop / add、Label flip；
2. 页面自动生成偏移摘要（边变化、标签变化、features 是否变换）；
3. 表格对比 **Unshifted target** 与 **Controlled shift** 两种条件下，`majority_class` 和 `logistic_regression` 在 `source_test`、`target_val`、`target_test` 上的指标；
4. 展开 **Inspect model selection and protocol record** 可以确认超参数仅由源域验证集选择。

Shift lab 的评估协议是“源域训练/源域验证选参，目标域验证仅诊断，目标域测试仅最终评分”。它不训练适应算法。

![Shift lab 受控偏移页面](docs/images/shift-lab.png)

![Shift lab 结果与解释边界](docs/images/shift-lab-results.png)

### Adaptation lab：Stage 3 图适应实验（网页版核心）

进入 **Adaptation lab** 后，在 **Experiment controls** 表单中设置：

| 控件 | 含义 |
| --- | --- |
| **Target condition** | 使用受控偏移后的目标域（默认 `configs/stage2_shift.json` 配方）或未偏移目标域 |
| **Hidden channels** | GCN 隐层维度，默认 32 |
| **Epochs** | 训练轮数，默认 120，每个种子都训练到固定最后一轮 |
| **CORAL weight** | CORAL 协方差对齐损失权重；source-only GCN 不使用该值，CORAL-GCN 使用 |
| **Learning rate** | Adam 学习率，默认 0.01 |
| **Seeds** | 逗号分隔的随机种子，默认 `7, 17, 27` |

表单下方点击 **Run adaptation experiment**。更改控件后不会在你未提交时自动训练；页面会提示“Controls changed…”，并继续显示上一次完成的结果。更换侧栏数据集或随机种子时，会自动按新工作区重跑。

页面会展示：

- **Source-only GCN** 与 **CORAL-GCN** 的 target-test macro-F1 均值 ± 样本标准差；
- **Paired mean delta**：CORAL-GCN 减 source-only GCN 的平均配对差值；
- 描述性迁移诊断：`positive_transfer`、`negative_transfer` 或 `no_clear_change`；
- 6 行汇总表：两个方法 × `source_test` / `target_val` / `target_test`，包含 macro-F1、accuracy、balanced accuracy、ECE、Brier 的 mean ± std；
- 三个可展开 JSON 记录：运行配置与偏移摘要、逐种子指标与校准、完整协议与诊断记录；
- 防泄漏协议和“不要过度解读”提示。

![Adaptation lab：实验控件、迁移诊断与汇总表](docs/images/adaptation-lab.png)

![Adaptation lab：结果、校准、防泄漏协议与解释边界](docs/images/adaptation-lab-results.png)

#### Stage 3 做了什么

- **Source-only GCN**：两层 GCN，只用源域训练标签做交叉熵训练；目标图仅用于最终推理。
- **CORAL-GCN**：共享同一个两层 GCN 编码器，在源域交叉熵之外加入源/目标隐层特征协方差差异的 Deep CORAL 惩罚。目标域节点只提供**无标签特征和边**。
- 特征标准化只使用源域训练节点的均值和标准差。
- 每个种子训练固定 epoch 到最后一轮，**不使用 target test 或 target val 选择 epoch / 超参数**。
- 所有模型在所有种子上完成训练后，才读取 target-test 标签计算最终指标、校准和诊断。
- 输出 accuracy、balanced accuracy、macro-F1、逐类 F1、支持数与混淆矩阵；汇总表额外给出 ECE 与多分类 Brier。
- 迁移诊断是配对的 target-test macro-F1 差值：均值大于 margin 记为 `positive_transfer`，小于 -margin 记为 `negative_transfer`，否则 `no_clear_change`。这是一个**固定阈值的描述性规则，不是显著性检验**。

#### 当前默认配置的一次实际结果

在默认合成源/目标域、默认受控偏移（目标边 360 → 342、54 条删除、36 条新增、9 个标签翻转）和 3 个种子上，实际运行结果为：

| 方法 | target-test macro-F1（mean ± sample std） | target-test ECE |
| --- | ---: | ---: |
| Source-only GCN | 0.5089 ± 0.0691 | 0.3932 ± 0.0735 |
| CORAL-GCN | 0.6496 ± 0.0132 | 0.2583 ± 0.0299 |

配对均值差为 **+0.1406**，按默认 margin 0.01 显示为 `positive_transfer`。这些是**这一个受控模拟、这两个具体模型、这组种子**的描述性数值；不能外推为一般域适应效果，也不构成显著性声明。

### Temporal lab：Stage 4 跨域动态图链接预测

**Temporal lab** 使用两个独立的合成时序域 **Temporal Source / Temporal Target**：

- 源域与目标域共享 48 个节点身份与 8 维节点特征 schema；
- 两个域都有 24 个整数时间步，每步 20 条无向边事件；
- 目标域改变了节点活动性的相位、特征噪声和整体特征偏移；
- 全局侧栏的 **Random seed** 会控制该时序研究的生成种子。

网页展示：

- 4 个域概览指标：节点数、时间跨度、源域边数、目标域边数；
- 每时间步边事件数柱状图（灰 = warmup，蓝 = train，琥珀 = validation，青 = test）；
- 严格按时间划分的切分表：warmup `0`、train `1–13`、validation `14–18`、test `19–23`；
- 3 个预测器在 `source_test` / `target_val` / `target_test` 上的指标表：feature similarity（零样本）、source-trained temporal logistic（源域迁移模型）、target-supervised reference（目标域监督参考模型，**不是适应算法**）；
- 指标：ROC-AUC、Average Precision、Accuracy@0.5、F1@0.5；
- 可展开的时序协议与因果 pair feature 列表、模型选择记录、Stage 4 配置。

因果与防泄漏规则：

- 预测时间 `t` 的边时，只能看到时间戳严格小于 `t` 的边；
- 7 个因果 pair features：特征 cosine、负 L2 距离、共同邻居、Jaccard、Adamic-Adar、优先连接、指数最近交互权重；
- 每个时间步用局部随机种子从当前历史 + 当前正边之外的节点对中无放回采样负例；
- 源域迁移模型只用源域 train 拟合、源域 val 选参；目标域监督参考模型用目标域 train/val 拟合/选参；
- 源域模型与目标域参考模型都完成后，才构造目标域 test 例子并评分。

![Temporal lab：动态图、严格时间切分与链接预测结果](docs/images/temporal-lab.png)

![Temporal lab：链接预测汇总表、模型选择记录与解释边界](docs/images/temporal-lab-results.png)

默认配置（v0.8.0 下复跑一致）一次实际运行：

| 预测器 | target-test ROC-AUC | target-test Average Precision |
| --- | ---: | ---: |
| Feature similarity（零样本） | 0.4899 | 0.5487 |
| Source-trained temporal logistic | 0.6862 | 0.7553 |
| Target-supervised reference | 0.6611 | 0.7280 |

目标域监督参考减源域迁移模型的 ROC-AUC 差为 **-0.0251**。这只说明在这一个合成切分上源域迁移模型的 ROC-AUC 略高；**不说明不需要适应，也不是显著性检验或生产预测结论**。Stage 4 使用手工构造的因果 pair features 和线性模型，不是神经时序图网络。

### Neural temporal lab：Stage 5 神经时序链接预测

Stage 5 在同样的合成共享节点时序域、同样的严格时间切分和同样的 7 个因果 pair features 上增加神经模型：

- **Temporal GCN**：每个预测时间 `t` 只用时间戳严格小于 `t` 的历史边构造无向邻接矩阵；两层 `GCNConv`（ReLU + dropout）产生节点嵌入；
- **Pair decoder**：把两个端点嵌入的逐元素乘积、绝对差、和，与标准化后的 7 个因果 pair features 拼接，经 MLP 输出链接 logit；
- **训练**：CPU、Adam、BCEWithLogitsLoss，默认 3 个种子（7、17、27）、hidden 16、80 epochs、dropout 0.2、learning rate 0.01、weight decay 0.0005；每个种子固定使用最后一个 epoch，不做基于验证集的早停或 checkpoint 选择；
- **源域迁移模型**只使用源域 train snapshots；**目标域监督参考**只使用目标域 train snapshots，仍不是无监督适应方法；
- **隔离**：所有 seed 的所有模型拟合完毕后，才构造并评分目标域 test examples；
- **汇总**：ROC-AUC、Average Precision、Accuracy@0.5、F1@0.5 的 mean ± sample std；配对 gap 是每个 seed 的目标监督参考 ROC-AUC 减源域迁移 ROC-AUC。

默认 seed 42 的实际运行：

| 神经预测器 | target-test ROC-AUC | target-test Average Precision |
| --- | ---: | ---: |
| Temporal GCN · source transfer | 0.4996 ± 0.0101 | 0.5891 ± 0.0209 |
| Temporal GCN · target-supervised reference | 0.6191 ± 0.0344 | 0.6729 ± 0.0426 |

配对 gap 为 **+0.1194 ± 0.0278**。

**明确的负结果**：同一默认切分上，Stage 4 源域迁移 pair-logistic 基线的 target-test ROC-AUC 是 **0.6862**，而 Stage 5 神经源域迁移均值只有 **0.4996 ± 0.0101**。在这个小型合成设置里，带因果 pair-feature 融合的 snapshot Temporal GCN **没有超过工程化特征的线性基线**。网页会在 seed 42 下明确显示这一负结果，而不是隐藏或挑选有利数字。这不代表神经时序模型普遍不行；当前实现只是固定预算的 snapshot GCN，不是 TGN/TGAT 类时序记忆网络。

![Neural temporal lab：Stage 5 Temporal GCN 设置、指标与负结果提示](docs/images/neural-temporal-lab.png)

![Neural temporal lab：逐种子神经指标与解释边界](docs/images/neural-temporal-lab-results.png)

直达地址：`/?lab=neural`（可加 `&seed=42`）；Windows 可双击 `Open-GraphShift-Lab.cmd` 一步启动并打开。

### Methodology：方法与限制

页面集中说明：

- 图统计口径（有向/无向、自环、重复边、密度、平均度）；
- 大图可视化采样与完整图统计的区别；
- 受控偏移各算子的精确定义、执行顺序和随机种子；
- Stage 2 基线评估协议与 Stage 3 GCN/CORAL-GCN 多种子协议；
- Stage 4 因果时序图契约、时间切分、pair features、负采样与链接预测诊断；
- Stage 5 神经 Temporal GCN 架构、固定 epoch 预算、多种子汇总、目标域测试隔离与默认负结果；
- ECE / Brier 定义与迁移诊断规则；
- 科研边界和已知限制。

## 推荐网页使用流程

1. 保持默认 Synthetic Source → Synthetic Target，先打开 **Overview** 检查指标与交互图。
2. 打开 **Domain compatibility** 确认五项检查；不兼容组合只做观察，不做评分实验。
3. 打开 **Shift lab**，调整偏移配方查看摘要和两种条件下的非神经基线结果。
4. 打开 **Adaptation lab**，使用默认控件点击 **Run adaptation experiment**，查看两种 GCN 的多种子结果、ECE 和迁移诊断。
5. 展开 **Inspect protocol and diagnosis record** 与 **Inspect per-seed metrics and calibration**，确认评估规则和每次种子的结果，而不是只看一个汇总数字。
6. 如需真实数据，在侧栏选择 Cora / CiteSeer / PubMed。首次加载可能下载较慢；受限网络下建议继续使用合成数据。
7. 打开 **Temporal lab**，查看 24 步时序域、严格按时间划分的 train/validation/test、边事件图，以及 feature similarity、源域时序迁移与目标域监督参考的 ROC-AUC/AP 对比。
8. 打开 **Neural temporal lab**（或直接访问 `/?lab=neural`），查看 Stage 5 的多种子神经指标、逐种子结果、协议展开面板，以及“神经模型没有超过 Stage 4 基线”的负结果提示。
9. 在把任何结果用于研究判断前，阅读 Adaptation lab / Temporal lab / Neural temporal lab 的解释边界和 Methodology 的限制。

## 数据、缓存与配置

| 配置 | 用途 |
| --- | --- |
| `configs/stage1.json` | 源域、目标域、随机种子、绘图节点预算、数据缓存目录 |
| `configs/stage2_shift.json` | 默认受控偏移配方（特征偏移/缩放/噪声、边删减/新增、标签噪声） |
| `configs/stage3.json` | Stage 3 GCN/CORAL-GCN 训练预算、种子、迁移 margin、ECE 分箱数 |
| `configs/stage4.json` | Stage 4 时序生成种子、严格时间切分、负采样、最近衰减与 pair-logistic 设置 |
| `configs/stage5.json` | Stage 5 神经时序研究：生成/切分/采样、种子 [7,17,27]、hidden 16、epochs 80、learning rate、weight decay、dropout |

- 默认合成图可离线生成；真实 Planetoid 数据首次加载通常需要访问网络。
- 规范化图缓存位于 `data/cache/v2/`，当前版本因共享类中心的合成特征语义而使用缓存版本 v2。
- 原始真实数据位于 `data/raw/`。
- `.venv/`、`data/raw/`、`data/cache/`、`experiments/results/` 已在 `.gitignore` 中忽略，不应提交。
- 迁移诊断、配置快照、运行时间戳和软件版本写入 `experiments/results/` 的 JSON；结果文件同样被 Git 忽略。

> 验证环境曾遇到 PyG 内置 GitHub 下载超时；本地使用了来自官方 Planetoid 仓库镜像的原始文件放入 `data/raw/`，再由 PyG 正常处理。项目本身仍使用 PyG Planetoid 的标准数据来源，不重新分发数据集。

## 命令行（可选）

网页版是主要入口。命令行用于批处理和可追溯记录：

```powershell
# Stage 2 受控偏移 + 非神经基线
python experiments\run_stage2_benchmark.py `
  --config configs\stage1.json `
  --shift-config configs\stage2_shift.json `
  --output experiments\results\stage2-benchmark.json

# Stage 3 多种子 GCN / CORAL-GCN
python experiments\run_stage3_adaptation.py `
  --config configs\stage1.json `
  --stage3-config configs\stage3.json `
  --shift-config configs\stage2_shift.json `
  --output experiments\results\stage3-adaptation.json

# Stage 4 跨域动态图链接预测
python experiments\run_stage4_temporal.py `
  --config configs\stage4.json `
  --output experiments\results\stage4-temporal.json

# Stage 5 神经时序链接预测
python experiments\run_stage5_neural.py `
  --config configs\stage5.json `
  --output experiments\results\stage5-neural.json
```

Stage 3 CLI 支持 `--unshifted`、`--seeds 7,17,27` 等参数；Stage 4/5 CLI 支持 `--seed` 覆盖时序生成种子。完整参数可用 `--help` 查看。

## 测试与质量检查

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pytest -q
```

真实 Planetoid 测试为可选网络测试：

```powershell
$env:GRAPHSHIFT_RUN_NETWORK_TESTS = "1"
$env:GRAPHSHIFT_RAW_DIR = "data/raw"   # 可选：使用已下载到本地的官方原始文件
.\.venv\Scripts\python.exe -m pytest -m network -q
```

更完整的阶段验证记录、环境版本与测试覆盖清单见 [English README](README.md)。最终离线测试 **280 passed, 3 skipped**，真实 Planetoid 测试 **3 passed**，Ruff 与格式检查通过。GitHub Actions 配置位于 `.github/workflows/ci.yml` 与 `.github/workflows/docker.yml`；当前仓库已公开：`dezhi-research/GraphShift-Lab`。本地直达链接和 `Open-GraphShift-Lab.cmd` 仍依赖本机 `.venv` 与本地 Streamlit 服务，不是公网托管；Docker 镜像由 GitHub Actions 构建、冒烟测试并发布到 GHCR（`latest` / `v0.8.0` / `sha-<12>`），当前没有托管方提供的公网 Streamlit URL。

## 当前范围与限制

- **Stage 1**：图数据接口、合成/真实数据、合法性检查、缓存、统计、交互可视化与兼容性检查。
- **Stage 2**：可控目标域偏移、非神经基线、源域选参与目标域测试隔离。
- **Stage 3**：内置 Source-only GCN、CORAL-GCN、多种子评估、ECE/Brier 校准、描述性迁移诊断和 Adaptation lab。
- **Stage 4**：共享节点合成时序域、严格时间划分、因果 pair features、时序链接预测基线/迁移模型/目标域监督参考、Temporal lab、JSON 记录。
- **Stage 5**：snapshot Temporal GCN（两层 GCNConv + 因果 pair-feature 融合 MLP 解码器）、多种子固定预算训练、目标域监督神经参考、Neural temporal lab、明确的默认负结果、直达链接与一键启动。
- **Stage 6**：English / 简体中文全网页切换、`&lang=zh` URL 固定、中文图表/方法论、宣传型双语文档、仓库公开。
- **Stage 7**：CPU-only Dockerfile、Compose、stdlib 容器健康检查、GitHub Actions Container 构建 + HTTP/import 冒烟测试、双部署指南。
- **Stage 8**：GHCR 公开 CPU 镜像（`latest`、`v0.8.0`、`sha-<12>`）、GitHub Release v0.8.0、CHANGELOG、贡献/安全/行为准则、Issue Forms 与 PR 模板。
- **Planned**：PyGDA / 外部适应算法适配器、TGN/TGAT 类时序记忆网络、真实事件流验证、托管服务的公网演示 URL、更丰富的迁移诊断与显著性分析。
- 迁移诊断只是固定 margin 的配对均值差分类，不是显著性或因果结论。
- 当前 CORAL-GCN 只做二阶特征协方差对齐；没有领域判别器、伪标签、目标域监督微调或其他适应策略。
- GCN/CORAL-GCN 只支持无向、无存储自环的图契约；有向图统计仍可用，但不能进入 Adaptation lab。
- Stage 4/5 只支持无向、静态节点特征的合成时序边事件流；Stage 5 不是 TGN/TGAT 类时序记忆网络，也不覆盖真实事件日志或生产预测。
- Temporal lab 中的目标域监督参考模型不是适应方法；跨域 ROC-AUC gap 只是单个合成切分的描述性量，不是显著性检验或泛化结论。
- Stage 5 默认 seed 42 的神经源域迁移 target-test ROC-AUC 为 0.4996 ± 0.0101，低于 Stage 4 的 0.6862；这是该小型合成设置下的负结果，不是对神经模型的普遍结论。
- CPU/BLAS 浮点差异可能使神经指标的最后几位在不同系统上略有不同；上面的 Stage 5 数值来自 Windows 验证运行，Linux CI 的目标监督参考均值/标准差有细微差异。测试验证指标不变量，而不是钉死特定操作系统的神经浮点数。
- 直达链接与一键启动只适用于本地 `.venv` + 本地 Streamlit 服务；公网 URL 需要额外托管配置，当前未实现。
- 本地验证环境没有 Docker，因此没有在本机执行 `docker build`；容器构建与冒烟测试由 GitHub Actions runner 验证。Streamlit Community Cloud 需要托管账号登录，尚未配置或验证。
- 公开发布的 GHCR 镜像只构建 `linux/amd64`；没有 Docker Hub 镜像、多架构镜像、签名溯源或公网 Streamlit 演示。GHCR 镜像由 `main` 发布，Pull Request 不会推送镜像。
- 合成图最多 1,500 个节点；受控偏移与合成结果不代表真实世界分布偏移。
- 网页支持 English / 简体中文；原始 JSON 字段、代码标识符、schema ID 与部分技术键名仍保留英文形式，新增文案如未同步更新双语目录/测试可能出现翻译漂移。
- GPU 路径未实现；所有网页实验在 CPU 上运行。

## 许可证

本项目使用 [MIT License](LICENSE)。
