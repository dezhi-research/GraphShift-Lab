"""Methodology reference for graph statistics, controlled shifts, and evaluation."""

from __future__ import annotations

import streamlit as st

from graphshift.i18n import translate as _
from graphshift.ui import render_back_link, render_footer, render_page_header


def main() -> None:
    """Render the methodology, leakage rules, and limitations reference."""

    render_back_link()
    render_page_header(
        _("page.method.eyebrow"),
        _("page.method.title"),
        _("page.method.intro"),
    )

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
            <strong>Not implemented:</strong> PyGDA or external adaptation-library
            adapters, neural temporal graph networks, real-world event-stream validation,
            and causal claims about transfer. The <code>diagnosis</code> namespace for
            richer future diagnostics remains a documented extension point. Stage 3–4
            report descriptive diagnostics for controlled simulations, not proof of
            general adaptation or forecasting success.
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

          <h3>8. Reproducibility and tracking</h3>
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
            metrics, selection records, and the descriptive transfer gap.
          </p>

          <h3>9. Research guardrails</h3>
          <ul>
            <li>No fabricated metrics, experiment tables, benchmark claims, or citations.</li>
            <li>Target test labels never enter baseline/GCN/CORAL fitting or hyperparameter selection; target validation is never used for model selection in this release.</li>
            <li>A compatible schema only says a direct comparison is well-defined. It is not evidence of positive transfer or algorithm effectiveness.</li>
            <li>Shift recipe and adaptation results describe controlled simulations on the selected graph pair. They are not evidence that domain adaptation works in general.</li>
            <li>Positive/negative transfer labels follow a fixed paired mean-delta margin and are post-hoc descriptions, not p-values or significance tests.</li>
            <li>Temporal pair features use no edges at or after the predicted time; target-test edges are read only after fitting and model selection. Negative sampling uses per-time local seeds.</li>
            <li>The target-supervised temporal reference is not an adaptation method, and the cross-domain ROC-AUC gap is not a general transferability or forecasting claim.</li>
            <li>Visualizations and synthetic presets support exploration; they are not a substitute for a pre-registered evaluation on held-out real target data in a future stage.</li>
          </ul>

          <h3>10. Known limitations</h3>
          <ul>
            <li>Stage 3 integrates only an in-house two-layer GCN and CORAL-GCN; Stage 4 uses hand-crafted causal pair features and a linear temporal logistic classifier. PyGDA/external adapters and neural temporal graph networks are not integrated.</li>
            <li>Temporal data are synthetic shared-node undirected event streams with static node features; real event logs, directed temporal edges, and production forecasting are not covered.</li>
            <li>Stage 2 Majority and logistic baselines use node features only; Stage 3 GCN/CORAL-GCN use the graph edges but require undirected, loop-free graph contracts.</li>
            <li>Transfer diagnosis is a fixed-margin paired mean-delta rule on one controlled condition; it is not a significance test, causality claim, or general transferability predictor.</li>
            <li>The synthetic generator supports simple graphs with at most 1,500 nodes and enumerates candidate node pairs in memory; label noise and edge additions can be too strong for very dense or single-class graphs and are rejected with a descriptive error.</li>
            <li>Real Planetoid datasets require network access on first download; later runs use local PyG files and the GraphShift tensor cache.</li>
            <li>Graph statistics assume unweighted simple graphs. Edge weights and parallel-edge multiplicity are not modeled.</li>
            <li>Node-link rendering omits arrowheads for directed inputs; all built-in datasets are undirected.</li>
            <li>Only the English message catalog is bundled; the translation hook and fallback behavior are in place for future locales.</li>
            <li>Python is restricted to 3.11 and PyTorch to the 2.7 series for the validated CPU dependency set.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_footer(show_method_link=False)


if __name__ == "__main__":
    main()
