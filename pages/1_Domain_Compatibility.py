"""Explain whether the chosen source and target define a transferable task."""

from __future__ import annotations

import streamlit as st

from graphshift.config import load_config
from graphshift.i18n import localize
from graphshift.i18n import translate as _
from graphshift.ui import (
    ROOT,
    get_workspace_selection,
    load_workspace_or_stop,
    render_back_link,
    render_compatibility_banner,
    render_compatibility_checks,
    render_contract_table,
    render_footer,
    render_page_header,
    render_section_header,
)


def main() -> None:
    """Render contract comparison and required transfer-readiness checks."""

    config = load_config(ROOT / "configs" / "stage1.json")
    workspace = load_workspace_or_stop(get_workspace_selection(config), config)

    render_back_link()
    render_page_header(
        _("page.compat.eyebrow"),
        _("page.compat.title"),
        _("page.compat.intro"),
    )
    render_compatibility_banner(workspace.compatibility, show_link=False)

    render_section_header(
        localize("01 / SCHEMA CONTRACT", "01 / 模式契约"),
        localize("Dataset contracts", "数据集契约"),
        localize(
            "The contracts below are declared by each dataset adapter, not inferred from "
            "matching tensor shapes.",
            "以下契约由各数据集适配器声明，而不是仅凭张量形状相同推断出来的。",
        ),
    )
    render_contract_table(workspace)

    render_section_header(
        localize("02 / REQUIRED CHECKS", "02 / 必需检查"),
        localize("Transfer-readiness checks", "迁移就绪性检查"),
        localize(
            "Every condition must pass before Stage 1 treats the pair as a direct "
            "node-classification transfer task.",
            "只有全部条件通过，Stage 1 才会把该域对视为直接的节点分类迁移任务。",
        ),
    )
    render_compatibility_checks(workspace.compatibility, workspace=workspace)

    render_section_header(
        localize("03 / INTERPRETATION", "03 / 如何解读"),
        localize(
            "What the verdict means — and what it does not",
            "这个结论意味着什么，以及它不意味着什么",
        ),
        localize(
            "A schema check is a prerequisite for a meaningful experiment, not evidence of "
            "algorithm effectiveness.",
            "模式检查只是有意义实验的前提，并不是算法有效性的证据。",
        ),
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(
            localize(
                """
                <div class="gs-two-col-title">Compatible is necessary, not sufficient</div>
                <p class="gs-two-col-body">
                  A passing verdict means both domains declare the same node-classification
                  task, feature space, label space, and class count. It says nothing about
                  how large the distribution shift is or whether a model will transfer.
                  Feature, structure, and label shifts can still harm performance.
                </p>
                <div class="gs-two-col-title">Incompatible means direct transfer is undefined</div>
                <p class="gs-two-col-body">
                  Different feature dimensions or meanings, different label semantics, or a
                  different task cannot be treated as one supervised problem. Stage 1
                  applies no feature adapter, label mapping, or domain-adaptation algorithm;
                  a failed check is a warning to redesign the comparison, not a number to
                  optimize.
                </p>
                """,
                """
                <div class="gs-two-col-title">兼容是必要条件，而不是充分条件</div>
                <p class="gs-two-col-body">
                  检查通过只说明两个域声明了相同的节点分类任务、特征空间、标签空间和类别数，
                  并不说明分布偏移有多大，也不保证模型能够迁移。特征、结构和标签偏移仍可能
                  使性能下降。
                </p>
                <div class="gs-two-col-title">不兼容意味着直接迁移没有明确定义</div>
                <p class="gs-two-col-body">
                  特征维度或含义不同、标签语义不同，或任务不同，就不能当作同一个监督学习问题。
                  Stage 1 不应用特征适配器、标签映射或域适应算法；检查失败是在提醒你重新设计
                  比较，而不是一个需要被“优化掉”的数字。
                </p>
                """,
            ),
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            localize(
                """
                <div class="gs-two-col-title">No model, training, or selection happens here</div>
                <p class="gs-two-col-body">
                  Stage 1 is read-only and observational. No classifier is trained, no
                  hyperparameter or checkpoint is selected, and no performance score is
                  produced. Class counts are descriptive summaries. Target labels therefore
                  cannot enter unsupervised training or model selection in this release.
                </p>
                <div class="gs-two-col-title">Real datasets are optional and cached</div>
                <p class="gs-two-col-body">
                  Cora, CiteSeer, and PubMed are loaded through PyG Planetoid and cached as
                  normalized tensors after the first successful download. If their download
                  host is unavailable, the synthetic domains remain fully functional offline.
                </p>
                """,
                """
                <div class="gs-two-col-title">本页不训练模型，也不做模型选择</div>
                <p class="gs-two-col-body">
                  Stage 1 只做只读观察：不训练分类器、不选择超参数或检查点、不产生性能分数。
                  类别数只是描述性摘要。因此在本版本中，目标域标签不会进入无监督训练或模型选择。
                </p>
                <div class="gs-two-col-title">真实数据集是可选的，并会被缓存</div>
                <p class="gs-two-col-body">
                  Cora、CiteSeer 与 PubMed 通过 PyG Planetoid 加载，首次成功下载后会被缓存为
                  规范化张量。如果下载主机不可用，合成数据域仍可完全离线使用。
                </p>
                """,
            ),
            unsafe_allow_html=True,
        )

    render_footer()


if __name__ == "__main__":
    main()
