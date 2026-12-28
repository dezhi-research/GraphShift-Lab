"""Methodology reference for graph statistics, controlled shifts, and evaluation."""

from __future__ import annotations

import streamlit as st

from graphshift.i18n import get_active_locale, localize
from graphshift.i18n import translate as _
from graphshift.ui import render_back_link, render_footer, render_page_header


def _render_chinese_methodology() -> None:
    """Render the curated Simplified Chinese methodology reference."""

    st.markdown(
        """
        <div class="gs-prose">
          <h3>1. 本版本实现了什么</h3>
          <p>
            Stage 1 是面向两个图域的可观察工作区：统一加载 PyTorch Geometric
            <code>Data</code>、带种子的合成图、可选 Planetoid 数据集（Cora、CiteSeer、
            PubMed）、张量缓存、完整图统计、模式级兼容性检查和并排交互图视图。默认演示全部
            在 CPU 上运行，不需要联网或安装 PyGDA。
          </p>
          <p>
            Stage 2 增加受控偏移实验：带类型的配方可以扰动目标域特征、边与标签，并返回
            新的、通过校验的目标域和来源摘要。两种仅源域的非神经基线（多数类与标准化
            logistic 回归）在源域选参、目标域留出测试的隔离协议下评估。
          </p>
          <p>
            Stage 3 增加图适应实验：比较源域两层 GCN 与 CORAL-GCN。CORAL-GCN 只使用目标域
            无标签特征和边做协方差对齐；研究重复多个种子，报告 macro-F1、accuracy、
            balanced accuracy、ECE 与多分类 Brier 的均值 ± 样本标准差，以及配对的描述性
            迁移诊断。
          </p>
          <p>
            Stage 4 增加时序链接预测实验：共享节点的合成源/目标时序域、严格按时间训练/
            验证/测试切分、仅用预测时间之前历史的因果 pair features，以及 feature
            similarity、源域训练 temporal logistic 与目标域监督参考的对比。
          </p>
          <p>
            Stage 5 增加神经时序链接预测实验：在因果历史快照上训练两层 snapshot Temporal
            GCN，并把 7 个因果 pair features 融合进学习式对称解码器。默认 seed 42 的神经
            源域迁移结果没有超过 Stage 4 的 pair-logistic 基线，页面明确报告为负结果。
          </p>
          <p><strong>尚未实现：</strong>PyGDA 或外部适应库适配器、TGN/TGAT 类时序记忆网络、
            真实事件流验证、公网托管，以及关于迁移的因果结论。科研结果只描述受控模拟，
            不证明一般性的适应、神经优越性或预测能力。</p>

          <h3>2. 图与标签契约</h3>
          <p>
            内置数据集按无向、无自环、无权重简单图处理。加载时会合并平行边、移除被排除的
            自环；无向边在 <code>edge_index</code> 中保存两个方向以符合 PyG 约定，但结构统计
            对每条无向边只计一次。有向图把 <code>(u, v)</code> 与 <code>(v, u)</code> 视为
            不同弧；若显式保留自环，每个自环对总度贡献 2。无自环无向图密度为
            <code>m / C(n, 2)</code>，无自环有向图为 <code>m / (n(n-1))</code>；
            若保留自环，分母再加上 <code>n</code> 个对角对。空图比率定义为 0。
          </p>
          <p>
            兼容性检查分别验证任务、特征维度、特征语义、标签语义与类别数。相容只表示直接
            比较有明确定义，绝不保证正向迁移；维度相等也不等于特征含义相同。
          </p>

          <h3>3. 统计与可视化口径</h3>
          <p>
            节点数、边数、度分布、类别分布与密度都基于完整图。度分布是无权简单图的总度分布；
            类别分布使用固定类别 schema 与数据集声明的类别名。节点-连边视图在节点数超过绘图
            预算时使用带种子的广度优先雪球采样并取诱导边；提示框中的度只描述所示子图，
            采样标签会明确显示，不能把可视化样本当作完整图估计。
          </p>

          <h3>4. 受控偏移</h3>
          <p>
            一个 <code>ShiftRecipe</code> 包含名称、种子与可选的 feature / edge / label_noise
            配置；纯恒等配方会被拒绝。算子按特征 → 边 → 标签顺序执行，各自使用从配方种子派生
            的局部随机流，且不修改输入目标域。
          </p>
          <ul>
            <li><strong>特征：</strong><code>x' = scale * x + offset + N(0, noise_std²)</code>。</li>
            <li><strong>边：</strong>删除/新增数量按原始规范化边数四舍五入；新增边只从原始非边
              中采样，不产生自环，也不重复删除的边。</li>
            <li><strong>标签：</strong>无放回选择 <code>flip_fraction</code> 比例的节点，
              改为均匀选择的另一个类别。</li>
          </ul>
          <p>配方会输出精确摘要，记录边数变化、删边、加边与标签翻转数量。</p>

          <h3>5. 仅源域非神经基线与泄漏隔离</h3>
          <p>
            <code>source_only_v1</code> 协议用源域训练节点拟合 Majority 与标准化 multinomial
            logistic 回归，在源域验证节点选参，再在源域训练+验证上重拟合，最后才计算
            <code>source_test</code>、<code>target_val</code>（仅诊断）与
            <code>target_test</code>（最终留出）指标。macro-F1 使用固定类别 schema；
            目标域测试标签只用于最终指标行，不参与拟合或模型选择。
          </p>

          <h3>6. 图适应与迁移诊断</h3>
          <p>
            GCN 使用两层 <code>GCNConv</code>；源域 GCN 只在源域训练节点上做交叉熵训练，
            CORAL-GCN 再使用目标域无标签特征/边，最小化源域与目标域倒数第二层表示协方差的
            Deep CORAL 损失。目标域标签从不传入训练函数；特征标准化只使用源域训练统计。
            每个种子隔离 RNG 并恢复全局状态。
          </p>
          <p>
            每个模型、每个种子训练完成后才读取目标域测试标签，计算 macro-F1、accuracy、
            balanced accuracy、ECE、Brier 及均值 ± 样本标准差。迁移诊断以同种子配对的
            目标域测试 macro-F1 差（CORAL-GCN 减源域 GCN）为准：大于
            <code>transfer_margin</code> 记为 <code>positive_transfer</code>，小于
            <code>-transfer_margin</code> 记为 <code>negative_transfer</code>，否则为
            <code>no_clear_change</code>。它是固定 margin 的描述性类别，不是显著性检验。
          </p>

          <h3>7. 时序图链接预测</h3>
          <p>
            Temporal Source 与 Temporal Target 共享 48 个节点身份和 8 维特征 schema，但活跃
            相位、特征噪声与整体偏移不同。每个域有 24 个整数时间步，每步 20 条无向边事件。
            warmup 第 0 步只作为历史，1–13 训练、14–18 验证、19–23 测试；切分不重叠也不在时间上
            打乱。
          </p>
          <p>
            预测时间 <code>t</code> 的边时，只能看到时间戳严格小于 <code>t</code> 的边。7 个因果
            pair features 是：特征 cosine、负 L2 距离、共同邻居、Jaccard、Adamic-Adar、
            优先连接、指数最近交互权重。负例从“历史边 + 当前时间正边”之外的节点对中无放回
            采样，每个时间步使用带种子的局部生成器。时间指标为 ROC-AUC、Average Precision、
            固定 0.5 阈值下的 Accuracy 与 F1；目标域测试边只在模型拟合与选参后评分。
          </p>

          <h3>8. 神经时序链接预测</h3>
          <p>
            Stage 5 对每个预测时间 <code>t</code> 只用时间戳 &lt; <code>t</code> 的历史边构造
            双向邻接矩阵。两层 <code>GCNConv</code>（ReLU、dropout）编码节点；对称解码器把
            端点嵌入的逐元素乘积、绝对差、和，与训练行统计量标准化的 7 个因果 pair features
            拼接，经 MLP 输出链接 logit。模型是 snapshot Temporal GCN，不是 TGN/TGAT 类记忆网络。
          </p>
          <p>
            每个 seed 使用固定预算：默认 80 epochs、hidden 16、dropout 0.2、学习率 0.01、
            权重衰减 0.0005、种子 7/17/27；Adam + BCEWithLogits，CPU 运行，始终使用最后一轮，
            不做验证集早停或 checkpoint 选择。源域迁移模型只拟合源域训练快照；目标域监督参考
            只拟合目标域训练快照，按设计使用目标域标签，不是无监督适应方法。所有 seed 的模型
            都拟合后才构造/评分目标域测试例子。指标按种子报告均值 ± 样本标准差；配对差距是
            每个 seed 的目标监督参考 ROC-AUC 减源域迁移 ROC-AUC。
          </p>
          <p>
            默认 seed 42 的神经源域迁移 target-test ROC-AUC 为
            <strong>0.4996 ± 0.0101</strong>，目标监督参考为 <strong>0.6191 ± 0.0344</strong>，
            配对差距 <strong>+0.1194 ± 0.0278</strong>。同一默认切分上 Stage 4 的
            pair-logistic 源域迁移 ROC-AUC 为 <strong>0.6862</strong>，因此该神经模型在这个
            小型合成设置里没有超过工程化特征基线；这是一个明确的负结果，不是对神经方法的一般结论。
          </p>

          <h3>9. 可复现性与追踪</h3>
          <p>
            所有随机过程都使用明确、有界的种子；合成图生成、偏移、采样、GCN 与时序 GCN 训练
            使用局部种子隔离，并在公共实验返回时恢复全局 RNG 状态。规范化图张量缓存在
            <code>data/cache/v2/</code>，真实数据位于 <code>data/raw/</code>，两者均被 Git 忽略。
          </p>
          <p>
            Stage 1 CLI 写出配置、环境版本、来源、完整统计、分布与兼容性；Stage 2 写出偏移配方/
            摘要与两种条件评估；Stage 3 写出训练预算、多种子指标、校准与迁移诊断；Stage 4 写出
            时序规格、切分、指标、选择记录与描述性差距；Stage 5 还写出逐 seed 最终训练损失、
            神经指标、均值 ± 标准差与神经差距。页面直达链接（<code>/?lab=...</code>）、
            <code>lang</code>/<code>seed</code> 查询参数与一键启动脚本只是便捷入口，不改变评估规则。
          </p>

          <h3>10. 科研护栏</h3>
          <ul>
            <li>不编造指标、实验表格、基准声明或引用。</li>
            <li>目标域测试标签不进入任何模型的拟合、早停、超参数或 checkpoint 选择。</li>
            <li>模式兼容只说明直接比较有定义，不证明正向迁移或算法有效。</li>
            <li>迁移类别是固定 margin 的配对均值差启发式，不是 p 值或显著性检验。</li>
            <li>时序与神经 pair features 只使用预测时间之前的历史边；目标域测试边在所有模型
              拟合与选择之后才读取。负采样使用按时间派生的局部种子。</li>
            <li>目标域监督参考不是适应方法；跨域 ROC-AUC 差距是描述性量，不是一般迁移性或
              预测能力证据。</li>
            <li>可视化与合成预设用于探索，不代替真实数据上的预注册或独立评估。</li>
          </ul>

          <h3>11. 已知限制</h3>
          <ul>
            <li>Stage 3 只包含内置两层 GCN 与 CORAL-GCN；Stage 4 使用手工因果 pair features
              与线性 temporal logistic；Stage 5 只增加两层 snapshot Temporal GCN 与 pair-feature
              融合。PyGDA/外部适配器和 TGN/TGAT 类记忆网络未集成。</li>
            <li>Stage 4/5 数据是共享节点、无向、静态节点特征的合成时序事件流；不覆盖真实事件日志、
              有向时序边或生产预测。</li>
            <li>Stage 5 默认 seed 42 的神经源域迁移 target-test ROC-AUC（0.4996 ± 0.0101）低于
              Stage 4 pair-logistic 基线（0.6862）；固定预算很小，没有在 target test 上调参，
              也不作一般神经结论。</li>
            <li>合成图最多 1,500 节点，候选节点对在内存中枚举；不可能的新增边/标签请求会被拒绝。</li>
            <li>真实数据只覆盖 Planetoid Cora/CiteSeer/PubMed，首次加载需要网络；受限网络下可离线
              使用合成域。验证环境曾从官方镜像预置原始文件，项目不重新分发数据集。</li>
            <li>内置界面现在支持 English / 简体中文，但方法论图表、原始 JSON schema 与数据字段名
              保持英文/技术格式。</li>
            <li>Python 限定 3.11、PyTorch 2.7 系列；验证环境为 CPU-only，GPU 未测试。本地直达
              链接依赖本地 Streamlit 服务，公网托管未实现。</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_stage9_methodology() -> None:
    st.markdown(
        localize(
            """
            ### 12. Stage 9 temporal evaluation

            `temporal_shared_sample_benchmark_v1` scores a fixed roster of undirected,
            non-loop pairs. Legacy uses pairs unseen through the prediction time.
            Random uses all pairs absent at that time. Historical uses earlier
            pairs absent at that time. Each sampler draws without replacement and
            records candidate counts, seeds and any shortfall. New and repeated pairs
            use separate candidate pools with matching history membership.

            Models share the same target test rows for each sampler and diagnostic.
            Source transfer fits on source training labels. The independent
            target-supervised reference fits on target training labels. Settings and
            training samples are fixed across test strategies. There is no selection
            or refit. At each prediction, previous timestamps are available as history
            for pair features, Temporal GCN and EdgeBank. EdgeBank can use a finite window.

            ROC-AUC, AP and F1 at 0.5 are unavailable on empty or single-class slices.
            Seed averages, sample standard deviations and paired deltas describe
            initialization variation on the same synthetic graph pair and sample.
            The CLI record contains separate data, sampling and initialization seeds.
            """,
            """
            ### 12. Stage 9 时序评价

            `temporal_shared_sample_benchmark_v1` 在固定节点集合上评价无向、无自环的节点对。
            Legacy 从截至预测时刻未出现过的节点对采样。Random 从该时刻未交互的全部节点对采样。
            Historical 从过去出现过且当前未交互的节点对采样。采样无放回，并记录候选数量、
            种子和缺额。新边与重复边各自使用历史属性一致的候选池。

            同一采样策略和诊断分组下，各模型共享目标域测试样本。源域迁移使用源域训练标签，
            独立的目标域监督参考使用目标域训练标签。切换测试采样策略时训练设置和样本固定，
            无选参或重拟合。配对特征、时序 GCN 和 EdgeBank 在预测时只使用更早时刻的历史，
            EdgeBank 可设有限窗口。

            空样本或单类别分组的 ROC-AUC、AP 和 F1 @0.5 均标记为不可计算。种子均值、
            样本标准差和配对差值描述在同一组合成数据及采样样本上的初始化变化。
            命令行记录分别保存数据、采样和初始化种子。
            """,
        )
    )


def main() -> None:
    """Render the methodology, leakage rules, and limitations reference."""

    render_back_link()
    render_page_header(
        _("page.method.eyebrow"),
        _("page.method.title"),
        _("page.method.intro"),
    )
    if get_active_locale() == "zh":
        _render_chinese_methodology()
        _render_stage9_methodology()
        render_footer(show_method_link=False)
        return

    st.markdown(
        """
        <div class="gs-prose">
          <h3>1. What is implemented in this release</h3>
          <p>
            Stage 1 is an observational workspace for two graph domains. It provides a
            unified PyTorch Geometric <code>Data</code> loader, seeded synthetic graphs,
            optional Planetoid datasets (Cora, CiteSeer, PubMed), tensor caching, graph
            integrity checks, schema-level compatibility checks, full-graph statistics,
            and side-by-side interactive visualizations. Everything needed for the
            default demo runs on CPU without network access or PyGDA.
          </p>
          <p>
            Stage 2 adds a controlled shift laboratory. A typed recipe can perturb target
            node features, edges, and labels, and produces a new validated target domain
            with an explicit provenance summary. Two source-only, non-neural sanity
            baselines (majority class and standardized logistic regression) are then fit
            under a protocol that separates source model selection from held-out target
            testing.
          </p>
          <p>
            Stage 3 adds a web-first graph-adaptation laboratory. It compares a
            source-only two-layer GCN with CORAL-GCN, which uses unlabeled target
            features and edges for covariance alignment. The study repeats across
            seeds, reports target-test mean ± sample standard deviation, ECE and
            multiclass Brier calibration, and a paired mean-delta transfer diagnosis.
          </p>
          <p>
            Stage 4 adds a web-first temporal link-prediction laboratory. A dedicated
            shared-node synthetic dynamic pair provides periodic node-activity shift,
            strict chronological train/validation/test prediction times, causal pair
            features built only from edges earlier than the predicted time, and
            descriptive comparisons among zero-shot feature similarity, a source-trained
            temporal pair-logistic transfer model, and a target-supervised reference.
          </p>
          <p>
            Stage 5 adds a neural temporal link-prediction laboratory. A two-layer
            snapshot Temporal GCN encodes each causal history snapshot, fuses the seven
            Stage 4 causal pair features in a learned symmetric pair decoder, and is
            trained for every configured seed on CPU with a fixed epoch budget. Source
            transfer and a target-supervised reference are reported as means ± sample
            standard deviations. On the default synthetic split the neural source-transfer
            model does not beat the Stage 4 pair-logistic baseline; this negative result
            is shown explicitly.
          </p>
          <p>
            <strong>Not implemented:</strong> PyGDA or external adaptation-library
            adapters, TGN/TGAT-style temporal memory networks, real-world event-stream
            validation, and causal claims about transfer. The <code>diagnosis</code>
            namespace for richer future diagnostics remains a documented extension
            point. Stage 3–5 report descriptive diagnostics for controlled simulations,
            not proof of general adaptation, neural superiority, or forecasting success.
          </p>

          <h3>2. Graph and label contract</h3>
          <p>
            Built-in datasets are treated as simple, undirected graphs without self-loops.
            At load time, parallel edges are collapsed and excluded self-loops are removed.
            Undirected edges are stored in both directions in <code>edge_index</code>, as
            is conventional in PyG, while structural statistics count each unordered pair
            once. A directed graph instead treats <code>(u, v)</code> and <code>(v, u)</code>
            as distinct arcs. Self-loops, when explicitly retained, contribute two to total
            degree; for directed graphs total degree is in-degree plus out-degree.
          </p>
          <p>
            The statistics helpers accept explicit <code>directed</code> and
            <code>include_self_loops</code> flags. Let <code>n</code> be the node count and
            <code>m</code> the canonical edge count. Average total degree is
            <code>2m / n</code>. Simple undirected density is
            <code>m / (n(n-1)/2)</code>; loop-free directed density is
            <code>m / (n(n-1))</code>. When self-loops are allowed, the denominators gain
            the <code>n</code> diagonal pairs. Empty graphs return zeros rather than a
            division error. An invalid node ID, negative class index, shape mismatch, or
            bad split mask fails validation with a descriptive error.
          </p>

          <h3>3. Sampling versus complete-graph statistics</h3>
          <p>
            Every count shown in the metric cards and distribution charts is computed on
            the complete graph. The node-link panels use at most
            <code>max_plot_nodes</code> nodes from <code>configs/stage1.json</code>
            (500 by default). Larger graphs are represented by a seeded breadth-first
            snowball that continues from another unvisited node if a component is
            exhausted. Edges are the induced edges on the selected nodes. This snowball
            favors locally connected structure and is an exploratory view, not a
            representative sample; it is never used to estimate the reported graph
            statistics.
          </p>
          <p>
            In a sampled view, node degree and hover text describe only the sampled induced
            subgraph, and the panel is labeled “sampled subgraph.” A layout is computed
            with NetworkX's spring layout and a fixed seed; an edge-less multi-node graph
            uses a deterministic circular layout, and isolated nodes are placed in a
            compact deterministic tray below the edge-bearing core. Zooming, panning, and
            node hover are client-side Plotly interactions. The visual position of nodes is
            a layout artifact, not a learned embedding or evidence about model behavior.
          </p>

          <h3>4. Controlled target-domain shift operators</h3>
          <p>
            A <code>ShiftRecipe</code> is a seeded, validated, JSON-serializable
            intervention applied only to the target domain. Operators run in a fixed order:
            features, edges, then labels. Each random sub-step uses an independent local
            generator derived from the recipe seed; no global random state is consumed and
            the original target object is never mutated. Every applied operator contributes
            to a <code>ShiftSummary</code> alongside the full recipe.
          </p>
          <ul>
            <li><strong>Feature shift:</strong> for every target node feature,
              <code>x' = scale * x + offset + noise</code>, where noise is Gaussian with
              mean zero and standard deviation <code>noise_std</code>. Scale must be
              positive. Features and labels are not re-standardized after this step.</li>
            <li><strong>Edge shift:</strong> drop and add fractions are relative to the
              original canonical edge count and rounded half up. Dropped edges are sampled
              without replacement. Added edges are sampled uniformly from non-edges of the
              original graph, never from self-loops or from dropped edges, so
              <code>shifted_edges = base_edges - dropped + added</code>. If too few
              original non-edges exist, the recipe is rejected.</li>
            <li><strong>Label noise:</strong> a fraction of nodes is chosen without
              replacement and each chosen label is replaced uniformly by a different
              class. It requires at least two classes. Original split masks are preserved
              exactly, so corrupted labels can occur in any split, including target
              test, as part of the controlled evaluation simulation.</li>
          </ul>
          <p>
            Compatible synthetic source and target presets share latent class-conditional
            feature centers (configured by <code>latent_seed=7</code>) while their own
            seeds still control samples, feature noise, edges, and splits. This makes equal
            class names correspond to a shared synthetic feature meaning before the
            controlled shift. It is a design choice of the benchmark, not a claim about
            real-world label or feature semantics. Controlled recipes are simulation tools,
            not causal models of real distribution shift.
          </p>

          <h3>5. Source-only baselines and leakage-safe evaluation</h3>
          <p>
            Stage 2 includes two deliberately non-neural sanity baselines.
            <code>majority_class</code> selects the majority class of source train nodes,
            records macro-F1 on source validation nodes, then refits its constant on source
            train plus validation. <code>logistic_regression</code> standardizes features,
            fits a multinomial logistic regression for each candidate
            <code>C in {0.01, 0.1, 1, 10}</code> on source train, selects the best
            source-validation macro-F1 (ties keep the earlier grid entry, which is the
            more regularized value for this ascending grid),
            then refits the scaler and classifier on source train plus validation.
          </p>
          <p>
            Both baselines receive only the source <code>Data</code> object during
            <code>fit</code>: source train is used for fitting and source validation only
            for model selection. After every baseline is fitted, predictions are scored on
            <code>source_test</code>, <code>target_val</code>, and <code>target_test</code>.
            Target validation is a descriptive diagnostic and is not used to select a
            baseline or hyperparameter. Target test labels are read only for final metric
            rows, after fitting and selection are fixed; no target test label enters model
            fitting or selection. Stage 2 itself has no adaptation algorithm; Stage 3
            introduces unsupervised CORAL alignment using unlabeled target features and
            edges only (see section 6).
          </p>
          <p>
            Reported metrics are accuracy, balanced accuracy (mean recall over classes
            present in the split's true labels), macro-F1 over the fixed label schema
            (classes absent from the split contribute zero), per-class F1, class support,
            and a confusion matrix. The recorded protocol version is
            <code>source_only_v1</code>. All displayed numbers come from actual baseline
            fits; none are illustrative or fabricated.
          </p>

          <h3>6. Graph-aware adaptation and transfer diagnostics</h3>
          <p>
            A two-layer GCN with a shared encoder is trained under a fixed CPU budget for
            every configured seed. Features are standardized with source-train mean and
            standard deviation only. <code>source_only_gcn</code> minimizes cross-entropy
            on source train nodes. <code>coral_gcn</code> adds a Deep CORAL penalty:
            the mean squared difference between source and target penultimate feature
            covariances, weighted by <code>coral_weight</code>. Target nodes contribute
            unlabeled features and edges; target labels never enter training.
          </p>
          <p>
            Hidden size, epochs, learning rate, weight decay, dropout, CORAL weight, and
            seeds are fixed in the Stage 3 configuration before training. Every seed uses
            the final epoch; there is no target-test-driven or target-validation-driven
            epoch/hyperparameter selection. Source validation, target validation, and
            target test are all reported, with target validation used only as a
            diagnostic. After every model for every seed is fitted, target-test labels
            are read for final metrics, calibration, and descriptive diagnosis only.
          </p>
          <p>
            For each algorithm and split, accuracy, balanced accuracy, macro-F1, ECE,
            and multiclass Brier are aggregated as mean ± sample standard deviation
            across seeds. ECE uses equal-width confidence bins over [0, 1]; the Brier
            score is the mean sum of squared class-probability errors. The transfer
            diagnostic is the paired target-test macro-F1 difference
            (CORAL-GCN minus source-only GCN): mean paired delta &gt; margin is
            <code>positive_transfer</code>, &lt; -margin is <code>negative_transfer</code>,
            otherwise <code>no_clear_change</code>. This fixed-margin label is descriptive,
            not a significance test or evidence of general adaptation success.
          </p>

          <h3>7. Temporal graph link prediction</h3>
          <p>
            Temporal Source and Temporal Target share a 48-node identity space and an
            8-dimensional node feature schema, while their node-activity phase, feature
            noise, and feature offset differ. Each graph contains 24 integer time steps
            with 20 undirected edge events per step. Warmup step 0 is history only;
            steps 1–13 train, 14–18 validate, and 19–23 test. Split times never overlap
            and are never shuffled.
          </p>
          <p>
            Predicting edges at time <code>t</code> may use only edges with timestamp
            strictly less than <code>t</code>. Causal pair features are feature cosine,
            negative L2 distance, common neighbors, Jaccard, Adamic-Adar, preferential
            attachment, and exponentially recency-weighted interaction. Negatives are
            sampled without replacement from pairs absent from history plus edges at
            <code>t</code>; each prediction time uses a seeded local generator. The
            source-trained temporal logistic model fits/selects on source train/val only.
            The target-supervised reference fits/selects on target train/val and is an
            explicit reference bound, not an adaptation method. Target-test edges are
            sampled and scored only after all models are fitted and selected.
          </p>
          <p>
            Link-prediction metrics are ROC-AUC, average precision, accuracy at a fixed
            0.5 threshold, and F1 at that threshold. The displayed cross-domain gap is
            target-test ROC-AUC of the target-supervised reference minus the
            source-trained transfer model. It is descriptive, not a significance test,
            causal effect, or forecast of real temporal streams.
          </p>

          <h3>8. Neural temporal link prediction</h3>
          <p>
            Stage 5 builds one undirected history adjacency for each prediction time
            <code>t</code> using only edges with timestamp strictly less than
            <code>t</code>. A two-layer <code>GCNConv</code> encoder produces node
            embeddings; the symmetric decoder concatenates elementwise product, absolute
            difference, and sum of the two endpoint embeddings with the seven causal pair
            features (standardized using training rows only) and applies an MLP to produce
            link logits. The model is a snapshot Temporal GCN, not a TGN/TGAT-style memory
            network.
          </p>
          <p>
            Each seed is isolated and trained with Adam/BCEWithLogits for a fixed epoch
            budget (default 80 epochs, hidden size 16, dropout 0.2, learning rate 0.01,
            weight decay 0.0005, seeds 7/17/27). The final epoch is always used: there is
            no validation early stopping or checkpoint selection. Source transfer fits
            only on source train snapshots; the target-supervised reference fits only on
            target train snapshots. Target-test examples are constructed and scored only
            after every model for every seed has been fitted. Validation and test splits
            are report-only.
          </p>
          <p>
            Metrics are ROC-AUC, average precision, accuracy at 0.5, and F1 at 0.5.
            Aggregates are mean ± sample standard deviation across seeds; the paired gap
            is per-seed target-supervised reference ROC-AUC minus source-transfer ROC-AUC.
            The default seed-42 run gives neural source-transfer target-test ROC-AUC
            0.4996 ± 0.0101, below the Stage 4 pair-logistic source-transfer value 0.6862.
            This is a descriptive negative result, not a significance test or evidence
            against neural methods in general.
          </p>

          <h3>9. Reproducibility and tracking</h3>
          <p>
            All random processes take an explicit bounded seed. Synthetic graph generation
            and shifts use local generators and do not advance global random state. The
            workspace seed controls synthetic sampling, split masks, visualization
            sampling/layout, and baseline fitting; the shift recipe has its own explicit
            seed. Normalized tensor caches are schema-versioned; the current cache version
            is v2 because the synthetic feature-generation semantics gained shared latent
            centers.
          </p>
          <p>
            The Stage 1 audit CLI writes the configuration, runtime versions, provenance,
            full statistics, and compatibility verdict. The Stage 2 CLI applies a JSON
            shift recipe and writes the recipe, shift summary, both unshifted and shifted
            evaluation conditions, per-split metrics, model-selection records, compatibility
            verdict, and runtime versions under <code>experiments/results/</code>. The
            Stage 3 CLI adds the training/diagnosis configuration, multi-seed metrics and
            calibration, paired deltas, and transfer diagnosis. All neural experiments
            run on CPU only; GPU placement is not claimed. The Stage 4 CLI adds temporal
            graph specifications, seeds, split steps, per-predictor link-prediction
            metrics, selection records, and the descriptive transfer gap. The Stage 5
            CLI records neural configs, seeds, per-seed final losses and metrics,
            mean/std aggregates, and the paired neural gap. Direct lab URLs
            (<code>/?lab=shift</code>, <code>/?lab=adaptation</code>,
            <code>/?lab=temporal</code>, <code>/?lab=neural</code>) and the one-click
            launcher are convenience routes only; they do not change evaluation rules.
          </p>

          <h3>10. Research guardrails</h3>
          <ul>
            <li>No fabricated metrics, experiment tables, benchmark claims, or citations.</li>
            <li>Target test labels never enter baseline/GCN/CORAL fitting or hyperparameter selection; target validation is never used for model selection in this release.</li>
            <li>A compatible schema only says a direct comparison is well-defined. It is not evidence of positive transfer or algorithm effectiveness.</li>
            <li>Shift recipe and adaptation results describe controlled simulations on the selected graph pair. They are not evidence that domain adaptation works in general.</li>
            <li>Positive/negative transfer labels follow a fixed paired mean-delta margin and are post-hoc descriptions, not p-values or significance tests.</li>
            <li>Temporal pair features use no edges at or after the predicted time; target-test edges are read only after fitting and model selection. Negative sampling uses per-time local seeds.</li>
            <li>The target-supervised temporal reference is not an adaptation method, and the cross-domain ROC-AUC gap is not a general transferability or forecasting claim.</li>
            <li>Stage 5 neural snapshots use only edges before the predicted time; target-test edges are read after all neural fits. Fixed-epoch final weights are used without validation-based checkpoint selection.</li>
            <li>The Stage 5 neural result is a small synthetic negative result, not evidence that neural temporal models are unnecessary or generally inferior.</li>
            <li>Visualizations and synthetic presets support exploration; they are not a substitute for a pre-registered evaluation on held-out real target data in a future stage.</li>
          </ul>

          <h3>11. Known limitations</h3>
          <ul>
            <li>Stage 3 integrates only an in-house two-layer GCN and CORAL-GCN; Stage 4 uses hand-crafted causal pair features and a linear temporal logistic classifier; Stage 5 adds only a two-layer snapshot Temporal GCN with pair-feature fusion. PyGDA/external adapters and TGN/TGAT-style temporal memory networks are not integrated.</li>
            <li>Temporal data are synthetic shared-node undirected event streams with static node features; real event logs, directed temporal edges, and production forecasting are not covered.</li>
            <li>On the default synthetic seed-42 split, the Stage 5 neural source-transfer model (target-test ROC-AUC 0.4996 ± 0.0101) underperforms the Stage 4 pair-logistic baseline (0.6862). The fixed neural budget is small and was not tuned on target test; no general neural conclusion is claimed.</li>
            <li>Stage 2 Majority and logistic baselines use node features only; Stage 3 GCN/CORAL-GCN use the graph edges but require undirected, loop-free graph contracts.</li>
            <li>Transfer diagnosis is a fixed-margin paired mean-delta rule on one controlled condition; it is not a significance test, causality claim, or general transferability predictor.</li>
            <li>The synthetic generator supports simple graphs with at most 1,500 nodes and enumerates candidate node pairs in memory; label noise and edge additions can be too strong for very dense or single-class graphs and are rejected with a descriptive error.</li>
            <li>Real Planetoid datasets require network access on first download; later runs use local PyG files and the GraphShift tensor cache.</li>
            <li>Graph statistics assume unweighted simple graphs. Edge weights and parallel-edge multiplicity are not modeled.</li>
            <li>Node-link rendering omits arrowheads for directed inputs; all built-in datasets are undirected.</li>
            <li>The UI includes English and Simplified Chinese. English is the fallback for missing messages.</li>
            <li>Python is restricted to 3.11 and PyTorch to the 2.7 series for the validated CPU dependency set.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_stage9_methodology()
    render_footer(show_method_link=False)


if __name__ == "__main__":
    main()
