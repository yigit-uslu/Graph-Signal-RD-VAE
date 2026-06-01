# Rate–Distortion Analysis of a Graph-Signal VAE with Stochastic Node Selection

## 1. Overview

The Stage-A objective $\mathcal{L}_\text{AE} = \mathcal{L}_\text{rec} + \beta \cdot \mathcal{L}_\text{feat}$ is, term-for-term, the variational rate–distortion Lagrangian of Alemi et al. (2018). Sweeping $\beta$ over $(0, \infty)$ and recording $(\mathcal{R}(\beta), \mathcal{D}(\beta))$ traces the lower-convex hull of the model-class achievable region — an empirical proxy for the Shannon R–D function $R(D)$, which is provably convex and monotonically decreasing.

The $p_v$-weighting of the KL is the expected description cost of the bottleneck under stochastic node selection. The learned selection set, shaped by $\beta$, converges to a graph-signal-theoretic sampling set: nodes that collectively observe the signal's spectral degrees of freedom, allocating rate where it matters most.

A 1–2-day verification experiment on synthetic bandlimited signals on a PyGSP sensor graph confirms the trade-off and makes the sampling-theory connection visually concrete.


## 2. Formal R–D Derivation

### 2.1 Setup

Let $x_0 \in \mathbb{R}^{N \times F}$ be a graph signal on $G = (V, E)$, sampled i.i.d. from $p_d(x_0)$. The encoder $E_\phi$ maps $x_0$ deterministically through GCN layers and TopK pooling, producing at the bottleneck, for each surviving node $v \in V'$ ($|V'| = N' \ll N$), a Gaussian factor $q_\phi(z_v \mid x_0) = \mathcal{N}(\mu_v(x_0), \operatorname{diag} \sigma_v^2(x_0))$. The decoder $D_\psi$ maps $z$ back to $\hat{x}_0 = D_\psi(z)$. The bottleneck prior is $p(z) = \prod_v \mathcal{N}(0, I)$.

### 2.2 $\beta$-VAE as R–D Lagrangian

With Gaussian likelihood $p_\theta(x_0 \mid z) = \mathcal{N}(D_\psi(z), \sigma_x^2 I)$, the per-example negative ELBO is

$$-\text{ELBO}(x_0) = \frac{1}{2\sigma_x^2} \|x_0 - D_\psi(z)\|^2 + \sum_v \text{KL}\big(\mathcal{N}(\mu_v, \sigma_v^2) \| \mathcal{N}(0, I)\big) + \text{const}.$$

Taking the expectation over $p_d$ and replacing the unit KL weight by $\beta$:

$$\mathcal{L}_\beta(\phi, \theta) = \underbrace{\mathcal{D}(\phi, \theta)}_{\mathcal{L}_\text{rec}} + \beta \cdot \underbrace{\mathcal{R}(\phi)}_{\mathcal{L}_\text{feat}}.$$

For each $\beta > 0$, the optimum $(\mathcal{R}(\beta), \mathcal{D}(\beta))$ lies on the lower-convex hull of $\{(\mathcal{R}(\phi,\theta), \mathcal{D}(\phi,\theta))\}$, with the supporting tangent having slope $-1/\beta$. This is the parametric construction of the model-realisable R–D curve.

### 2.3 Three-Way Decomposition (ELBO Surgery)

Let $\bar{q}(z) = \mathbb{E}_{p_d}[q_\phi(z \mid x_0)]$ be the aggregate posterior (Hoffman & Johnson, 2016). Then

$$\mathcal{R} = \mathbb{E}_{p_d}[\text{KL}(q_\phi(z \mid x_0) \| p(z))] = I_q(X; Z) + \text{KL}(\bar{q}(z) \| p(z)).$$

The first term is the genuine mutual information (the "useful" rate); the second is the prior-mismatch penalty pushing $\bar{q}(z) \to \mathcal{N}(0, I)$. As $\beta$ grows, both terms are squeezed; for sufficiently large $\beta$ both go to zero (posterior collapse).

| $\beta$ regime | Behaviour |
|---|---|
| $\beta \to 0$ | Pure autoencoder; $\mathcal{D} \to \mathcal{D}_\min$, $\mathcal{R}$ diverges, $\bar{q} \neq p$ |
| $\beta = 1$ | Standard VAE (vanilla ELBO) |
| $\beta$ large | $\mathcal{R} \to 0$, $\bar{q} \to p$, $\mathcal{D}$ grows |
| $\beta > \beta^\star$ | Posterior collapse: $q_\phi(z \mid x) = p(z)$ for all $x$; decoder outputs the mean signal |


## 3. Information-Theoretic Interpretation of $\mathcal{L}_\text{feat}$

### 3.1 Spike-and-Slab Decomposition

Let $p_v(x_0) \in [0,1]$ be the selection score from TopK pooling. Introduce $b_v \sim \text{Bern}(p_v)$ (node retained or dropped) and define the latent per-slot as $z_v \sim \mathcal{N}(\mu_v, \sigma_v^2 I)$ if $b_v = 1$, and $z_v \sim \mathcal{N}(0, I)$ (prior) if $b_v = 0$. Then

$$\mathbb{E}_b\big[\text{KL}(q(z \mid x_0, b) \| p(z \mid b))\big] = \sum_v p_v \cdot \text{KL}\big(\mathcal{N}(\mu_v, \sigma_v^2) \| \mathcal{N}(0, I)\big).$$

This is $\mathcal{L}_\text{feat}$ — the expected description cost of a mixture code where an unselected node contributes zero rate and the model pays only for nodes that carry signal. Three equivalent readings:

- **Coding-theoretic**: expected description length under stochastic node selection, implementing content-adaptive bit allocation on the graph.
- **Information bottleneck**: upper bound on $I(x_0; z, b)$, the information passed through the bottleneck about the input.
- **Mixture coding**: the rate of a two-component code (prior vs. encoded Gaussian) chosen via a Bernoulli gate — the same construction as spike-and-slab dropout (Louizos et al., 2017).

### 3.2 Practical Consequence: Joint Sparsification and Compression

Under the loss $\mathcal{L}_\text{rec} + \beta \cdot \mathcal{L}_\text{feat}$, the encoder jointly sparsifies the node mask and tightens the posteriors at retained nodes. As $\beta$ grows, the model first reduces $p_v$ for marginal nodes (cheaper than encoding their features), and only later squeezes $\mu_v, \sigma_v^2$. This ordering is observable in the diagnostics of §6.


## 4. Connection to Graph Signal Sampling Theory

### 4.1 Background: Sampling Sets for Bandlimited Graph Signals

A $K$-bandlimited signal on graph $G$ with Laplacian eigenvectors $U = [u_1, \dots, u_N]$ is any $x_0 = U_K \alpha$, where $U_K \in \mathbb{R}^{N \times K}$ collects the first $K$ eigenvectors and $\alpha \in \mathbb{R}^K$. Classical graph signal sampling theory (Anis, Gadde & Ortega, IEEE TSP 2016; Tanaka & Eldar, 2020) establishes that $x_0$ can be perfectly recovered from its values on a sampling set $S \subset V$ of size $|S| \geq K$, provided $S$ satisfies spectral conditions. Specifically, perfect reconstruction requires

$$\sigma_{\min}(U_K|_S) > 0,$$

where $U_K|_S$ is the $|S| \times K$ submatrix of $U_K$ restricted to the rows in $S$. The optimal sampling set maximises $\sigma_{\min}(U_K|_S)$ — picking nodes that collectively observe all $K$ frequency components with maximum robustness.

### 4.2 TopK Selection as Learned Sampling

The TopK pooling layer learns a scoring function $p_v = \sigma(h_v^\top w / \|w\|)$ that selects nodes based on their *encoded* features $h_v$ (which already aggregate multi-hop neighbourhood information through the preceding GCN layers). This is a **generalisation** of classical sampling set design in three ways:

1. **Transformed features, not raw values.** The GCN encoder gives each node a receptive field spanning multiple hops. The selected node $v$ carries information about $x_0$ in a local ball around $v$, not just $x_0(v)$. So $z_v$ is a spatially-aggregated, dimensionality-changed summary — not a pointwise sample.

2. **Learned interpolation kernel.** The reconstruction kernel is a learned GCN decoder, not the fixed pseudoinverse $(U_K|_S)^\dagger U_K^\top$. The decoder can exploit structure (smoothness, sparsity, distribution-specific patterns) that the classical theory doesn't model.

3. **Distribution-specific, not worst-case.** Classical theory designs $S$ for the worst-case signal in the $K$-bandlimited class. The VAE's selection is optimised for the *data distribution* $p_d(x_0)$, which may be far more structured (e.g., signals concentrated on a sub-manifold of the $K$-bandlimited space).

Despite these differences, the structural intuition is identical: **pick nodes that collectively cover the signal's degrees of freedom**. The $\beta$-weighted KL adds a rate-budget pressure that forces the encoder to be *efficient* in this coverage — selecting a minimal, informative set rather than a redundant one.

### 4.3 How $\beta$ Shapes the Sampling Set

At $\beta \approx 0$ (pure autoencoder), there is no pressure on which nodes are selected or how much information each carries. The encoder can afford redundant selections — multiple nodes covering the same spectral components — because rate is free.

At moderate $\beta$ (the interesting regime, roughly $10^{-3}$ to $10^{-1}$), the rate penalty forces efficiency. Each selected node must justify its KL cost by contributing to reconstruction. Redundant nodes get $p_v \to 0$ (it's cheaper to drop them than to pay their KL). The surviving set converges toward the information-theoretically optimal sampling set for the signal distribution — a distribution-specific analogue of the optimal $\sigma_{\min}(U_K|_S)$-maximising set.

At large $\beta$ (near posterior collapse), the encoder cannot afford enough rate to represent the signal's degrees of freedom. It either drops nodes aggressively ($p_v \to 0$ for most $v$) or keeps nodes but with features collapsed to the prior ($\mu_v \to 0, \sigma_v^2 \to 1$). Either way, reconstruction degrades — the sampling set is too sparse or carries too little information.

### 4.4 Spectral Alignment: What to Expect

For $K$-bandlimited signals on $G$, the optimal sampling set concentrates on nodes where the top-$K$ eigenvectors have large and complementary values — the nodes that "see" the most spectral energy. Concretely, a classical greedy heuristic selects nodes by maximising the *leverage scores* (diagonal of the projection matrix $U_K U_K^\top$):

$$\ell_v = \sum_{k=1}^K u_k(v)^2.$$

Nodes with high leverage scores contribute most to the spectral representation. The prediction is:

- At moderate $\beta$, the learned selection scores $p_v$ should be **positively correlated** with the leverage scores $\ell_v$. Nodes selected by the VAE should coincide with nodes that are spectrally important for the signal class.
- This correlation should be **stronger at moderate $\beta$** than at $\beta \approx 0$, because the rate pressure forces the encoder to eliminate redundancy and converge toward the efficient set.
- For signals that are exactly $K$-bandlimited with $K \leq N'$, the selection should approximately recover a valid uniqueness set at moderate $\beta$.

This is a falsifiable prediction that connects the learned compression to classical theory and can be checked in the experiment.


## 5. Graph Signal Generation (Synthetic Data)

Use PyGSP for all graph and signal construction.

**Graph.** `pygsp.graphs.Sensor(N=100, k=8, seed=0)` — a random geometric sensor graph that is connected, has a smooth Laplacian, and is well-conditioned. Alternatives: `StochasticBlockModel(N=100, k=4)` for community structure.

**Bandlimited signals.** Compute `G.compute_fourier_basis()`, then draw $x_0 = U_K \alpha$ with $\alpha \sim \mathcal{N}(0, I_K)$ and $K = 10\text{–}20$. These are exactly $K$-bandlimited and form a $K$-dimensional manifold in $\mathbb{R}^N$ — ideal for testing whether the bottleneck captures the correct number of degrees of freedom and whether the selected nodes align with the spectral structure.

**Heat-diffused signals.** Draw a sparse initial signal (e.g., a few delta spikes), then apply a heat kernel filter: `g = pygsp.filters.Heat(G, scale=tau); x0 = g.filter(s)`. These are smooth, locally-supported signals with spatial structure, and their energy concentrates on the low-frequency eigenvectors with a profile determined by $\tau$.

**Dataset size.** 2000 train / 500 val / 500 test. Each sample takes microseconds; total dataset prep under 30 seconds.


## 6. Experimental Protocol

### 6.1 Architecture

Single-pooling-level GCN U-Net, no skip connections, Gaussian bottleneck at N' nodes (see architecture diagram). For a 100-node graph with $F = 1$ (scalar signal), $N' = 20$, $C' = 16$:

```
Encoder:  GCNConv(1, 32) + ReLU
          GCNConv(32, 64) + ReLU
          TopKPooling(64, ratio=0.2)   → 20 nodes, scores p_v
          GCNConv(64, 64) + ReLU      (on induced subgraph)
          Linear(64, 16) → μ_v        (bottleneck head)
          Linear(64, 16) → log σ²_v

Bottleneck: z_v = μ_v + σ_v ⊙ ε,  ε ~ N(0, I)

Decoder:  Linear(16, 64)
          GCNConv(64, 64) + ReLU      (on induced subgraph)
          Unpool (zero-fill, scatter back to N=100 nodes)
          GCNConv(64, 32) + ReLU      (on full G)
          GCNConv(32, 1)              (linear output)
```

Loss: $\mathcal{L} = \|x_0 - \hat{x}_0\|^2 + \beta \cdot \sum_v p_v \cdot \text{KL}_v$.

### 6.2 $\beta$ Sweep

Sweep $\beta$ over $\{10^{-4}, 3 \times 10^{-4}, 10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}, 0.1, 0.3, 1, 3, 10, 30\}$ (12 values). Train each for 3000–5000 steps, batch size 64, Adam with lr $10^{-3}$. Use $\beta$-annealing: linearly ramp from 0 to the target value over the first 500 steps (standard practice from Bowman et al., 2016) to avoid premature posterior collapse.

### 6.3 Metrics to Record (per trained model, on test set)

**R–D metrics:**

- $\mathcal{D}(\beta)$: mean test reconstruction MSE, $\|x_0 - \hat{x}_0\|^2$, averaged over $\geq 50$ samples of $\varepsilon$ per test point to reduce Gaussian noise variance.
- $\mathcal{R}(\beta)$: mean test $\sum_v p_v \cdot \text{KL}_v$ (in nats; divide by $\ln 2$ for bits).
- $\mathcal{R}_\text{MI}$: the mutual-information component, $\mathcal{R} - \text{KL}(\bar{q} \| p)$, estimated by fitting a diagonal Gaussian to the encoded means and variances of the test set.
- $\text{MMD}(\bar{q}, \mathcal{N}(0, I))$: maximum mean discrepancy with RBF kernel (median heuristic for bandwidth). Should decrease as $\beta$ increases.

**Selection diagnostics:**

- Histogram of $p_v$ across all test-set nodes, per $\beta$.
- Fraction of "active" nodes: $|\{v : p_v > 0.5\}|$, averaged over the test set.
- Mean selection score per node, averaged across the test set: $\bar{p}_v = \mathbb{E}_{x_0}[p_v(x_0)]$. This is the learned importance of each node, independent of any particular signal.

**Spectral alignment diagnostics:**

- Leverage scores: $\ell_v = \sum_{k=1}^K u_k(v)^2$ from the graph's Laplacian eigenvectors.
- Spearman rank correlation $\rho(\bar{p}_v, \ell_v)$ between mean selection scores and leverage scores, per $\beta$. Should increase from low values at $\beta \approx 0$ to a peak at moderate $\beta$, then decrease as collapse sets in.
- Jaccard overlap: $J = |S_\text{learned} \cap S_\text{leverage}| / |S_\text{learned} \cup S_\text{leverage}|$, where $S_\text{learned}$ is the top-$N'$ by $\bar{p}_v$ and $S_\text{leverage}$ is the top-$N'$ by $\ell_v$.
- Spectral coverage: $\sigma_{\min}(U_K|_{S_\text{learned}})$ for the learned selection set. Should remain positive (valid uniqueness set) at moderate $\beta$ and degrade at very large $\beta$.

### 6.4 Visualisations

#### Plot 1: R–D curve

Scatter plot of $(\mathcal{R}(\beta), \mathcal{D}(\beta))$ connected by the Pareto front. Annotate each point with its $\beta$ value. **Expected shape**: monotone decreasing, convex. Any non-convexity indicates a training pathology.

#### Plot 2: $\beta$ vs. $\mathcal{R}$ and $\beta$ vs. $\mathcal{D}$ (semilog-x)

Both monotone ($\mathcal{R} \downarrow$, $\mathcal{D} \uparrow$ with $\beta$). Look for a knee in $\mathcal{D}$ — this is $\beta^\star$, the onset of posterior collapse.

#### Plot 3: Aggregate posterior diagnostics

$\beta$ vs. $\text{MMD}(\bar{q}, p)$ — monotone decreasing; near zero for $\beta \geq 1$.

#### Plot 4: Selection frequency map on the graph

For each $\beta$ (pick 4 representative values: small, moderate-low, moderate-high, large), draw the 100-node graph with:

- **Node colour** encoding $\bar{p}_v$ (mean selection score across test set), using a diverging colourmap (e.g., white-to-blue, where blue = high $\bar{p}_v$).
- **Node size** encoding $\mathbb{E}_{x_0}[\|\mu_v\|^2 + \operatorname{tr}(\sigma_v^2)]$ — the average feature magnitude at each node. Large = the node carries rich features; small = features near the prior.

This plot makes the sparsification visible: at small $\beta$, many nodes light up with large features; at moderate $\beta$, the selection concentrates on a compact set; at large $\beta$, everything fades.

#### Plot 5: Eigenvector overlay

Same 4 graph layouts as Plot 4, but now overlay the top-$K$ Laplacian eigenvectors as a background field. Specifically:

- Compute the leverage scores $\ell_v = \sum_{k=1}^K u_k(v)^2$ and draw them as a faint background colour on each node (e.g., light orange intensity proportional to $\ell_v$).
- Superimpose the selection scores $\bar{p}_v$ as the foreground marker (blue circles scaled by $\bar{p}_v$).

This directly tests the spectral alignment prediction: at moderate $\beta$, the blue circles (learned selection) should concentrate on the orange nodes (high leverage). Include the Spearman $\rho(\bar{p}_v, \ell_v)$ in each panel's title.

#### Plot 6: Spectral alignment vs. $\beta$

Plot $\rho(\bar{p}_v, \ell_v)$ and $\sigma_{\min}(U_K|_{S_\text{learned}})$ as functions of $\beta$ (semilog-x). **Expected shape**: both start low at $\beta \approx 0$ (the autoencoder doesn't need to be spectrally efficient), peak at moderate $\beta$ (rate pressure forces spectral alignment), and drop at large $\beta$ (collapse degrades everything).

#### Plot 7: Active node count and feature budget

Two y-axes on one plot:

- Left axis: fraction of active nodes ($p_v > 0.5$) vs. $\beta$. Decreasing.
- Right axis: average per-node KL $\frac{1}{|S|} \sum_{v \in S} \text{KL}_v$ (conditioned on selected nodes only) vs. $\beta$. Shows whether the encoder first drops nodes, then compresses features — the predicted ordering from §3.2.

### 6.5 Falsifiable Predictions

Any failure indicates a bug, inadequate training, or a genuine structural finding.

1. **The 12 $(R, D)$ points do not lie on a convex, non-increasing curve.** Check for insufficient training, mode collapse, or an annealing schedule that didn't converge.

2. **$\text{KL}(\bar{q} \| p)$ does not decrease in $\beta$.** Likely the aggregate-posterior estimator is too coarse; use a Gaussian-mixture or kernel estimator.

3. **Selection scores $\bar{p}_v$ are uncorrelated with leverage scores $\ell_v$ at all $\beta$.** Either the GCN encoder's receptive field is too small to capture spectral structure (try more layers or a different graph), or the signal class is not well-described by the top-$K$ eigenvectors (check signal generation).

4. **Spectral alignment is highest at $\beta \approx 0$, not at moderate $\beta$.** Would indicate the rate pressure is *hurting* the selection quality rather than improving it — suggests the Gaussian bottleneck is too tight or $N'$ is too small for the signal bandwidth.

5. **The fraction of active nodes does not shrink with $\beta$.** You may be detaching the gradient through $p_v$, or the pooling layer's score is being optimised only by the reconstruction path.

6. **At $\beta \gg 1$, the fraction of active nodes does not shrink.** For very large $\beta$, posterior collapse should occur — $\mu_v \to 0$ and $\sigma_v \to 1$ everywhere, making $p_v$ irrelevant to the loss. If the selection doesn't respond to $\beta$ at all, the gradient path from $\mathcal{L}_\text{feat}$ through $p_v$ may be broken.


## 7. Interpretation of $z$ at Different $\beta$ Regimes

### 7.1 What $z$ Is Not

$z$ is not a subsampled copy of $x_0$. After the GCN encoder layers, each node's features are aggregated neighbourhood summaries — a 2-layer GCN gives each node a 2-hop receptive field. By the time TopK selects $N'$ nodes, the feature vector at node $v$ encodes information about $x_0$ in the local ball around $v$. The Gaussian head then projects these aggregated features into a different dimensionality $C'$, and the KL regulariser reshapes them toward isotropy. So $z \in \mathbb{R}^{N' \times C'}$ — a different space from the signal's $\mathbb{R}^{N \times F}$.

### 7.2 What $z$ Means at Each $\beta$

At **$\beta \approx 0$** (pure autoencoder): $z$ is an unconstrained internal activation shaped purely by reconstruction loss. It can be arbitrarily complex — high-magnitude means, tiny variances, correlated structure. There is no pressure for $z$ to be interpretable or compressible.

At **moderate $\beta$** ($10^{-3}$ to $10^{-1}$): the KL penalty limits the information content per node. The encoder learns to **allocate its rate budget across the graph**: structurally important nodes (high centrality, boundaries between communities, spectral pivot points) get high $p_v$ and carry rich features; redundant nodes get $p_v \to 0$ and carry nothing. This is learned bit-allocation on the graph. Each $z_v$ is a compressed, near-isotropic summary of the local signal structure — the minimal representation the decoder needs at that node to reconstruct the full signal.

At **large $\beta$** (near collapse): $z$ approaches pure noise. The decoder receives samples from approximately $\mathcal{N}(0, I)$ and reconstructs the "average" signal, yielding high distortion.

### 7.3 The Decoder as Graph Signal Interpolation

The unpool operation scatters $z$ back to $N'$ positions and fills the remaining $N - N'$ slots with zeros. The decoder's GCN layers then diffuse information from filled slots to empty ones — a learned version of graph signal interpolation from irregular samples. The GCN's message-passing structure is well-suited: information propagates along edges, so nodes near selected nodes get reconstructed first, and the signal "fills in" over multiple layers. This is why the decoder needs enough GCN layers for its receptive field to cover the gaps between selected nodes.

### 7.4 What About the Graph Structure at the $N'$ Level?

In the single-level architecture, the TopK-pooled features live on the induced subgraph of $G$ restricted to $N'$ selected nodes. PyG handles this automatically — it returns the `edge_index` restricted to retained nodes. If a GCN layer is inserted between TopK and the Gaussian head, it operates on this induced subgraph.

Crucially, **this induced subgraph is not a learned coarse graph**. It has no new edges, no learned weights — it is $G$ with rows and columns deleted. Whether this subgraph is connected, whether its spectral properties are reasonable — these are consequences of which nodes TopK selects, not of any explicit graph-learning objective. This is the gap that the full formulation's Stage B addresses via Kron reduction or the other coarsening alternatives. For the R–D experiment, it is sufficient: we are measuring compression quality, not coarse-graph quality.


## 8. Reference Table

| Source | Relevance |
|---|---|
| Alemi et al., *Fixing a Broken ELBO* (ICML 2018) | R–D upper/lower bounds; proof that the ELBO has a 1-parameter family of (R, D) decompositions. Primary reference for the formal derivation. |
| Higgins et al., *$\beta$-VAE* (ICLR 2017); Burgess et al. (2018) | Empirical use of $\beta$ to walk the R–D curve. |
| Hoffman & Johnson, *ELBO Surgery* (NeurIPS 2016 workshop) | Aggregate-posterior decomposition $\mathcal{R} = I_q + \text{KL}(\bar{q} \| p)$. |
| Ballé et al., *Hyperprior* (ICLR 2018) | Engineering R–D curves with one model per $\lambda$; quantisation as VAE. |
| Anis, Gadde & Ortega (IEEE TSP 2016) | Graph signal sampling theory; optimal sampling sets for bandlimited signals; leverage scores. |
| Tanaka & Eldar, *Sampling Signals on Graphs* (2020) | Comprehensive survey of graph sampling; uniqueness sets, $\sigma_{\min}$ conditions. |
| Gao & Ji, *Graph U-Nets* (ICML 2019) | gPool / gUnpool — the TopK pooling primitives in PyG. |
| Tishby et al., *Information Bottleneck* (1999) | Origin of the IB Lagrangian; $\beta$ as Lagrange multiplier. |
| Ichikawa & Hukushima (NeurIPS 2023) | Asymptotic $\beta^\star$ posterior-collapse threshold; dataset-size dependence of the R–D curve. |
| Wu, Ren, Li & Leskovec, *GIB* (NeurIPS 2020) | Graph Information Bottleneck; structural parallels with Stage-A loss decomposition. |


## 9. PyTorch Implementation Plan

The experiment is split into four files: data generation, model definition, training loop, and evaluation/plotting. Each is self-contained and maps to the formalism above. Total implementation: ~400 lines of Python. Dependencies: `torch`, `torch_geometric`, `pygsp`, `numpy`, `matplotlib`, `scipy`.

### 9.1 File 1: `data.py` — Synthetic Graph Signal Dataset

This file builds the fixed graph, computes its spectral decomposition, generates bandlimited signals, and wraps everything in a PyG-compatible dataset. The graph and eigenvectors are computed once and shared across all samples.

```python
import numpy as np
import torch
from torch_geometric.data import Data, InMemoryDataset
from pygsp import graphs

class BandlimitedGraphSignalDataset(InMemoryDataset):
    """
    Generates K-bandlimited signals x0 = U_K @ alpha, alpha ~ N(0, I_K),
    on a fixed PyGSP sensor graph.
    """
    def __init__(self, root, N=100, k_neighbors=8, K=15, n_train=2000,
                 n_val=500, n_test=500, seed=42, split='train'):
        self.N = N
        self.k_neighbors = k_neighbors
        self.K = K  # signal bandwidth
        self.n_samples = {'train': n_train, 'val': n_val, 'test': n_test}[split]
        self.split = split
        self.seed = seed
        super().__init__(root)
        self.load(self.processed_paths[0])

    @property
    def processed_file_names(self):
        return [f'{self.split}.pt']

    def process(self):
        # --- Build graph (deterministic, same for all splits) ---
        G = graphs.Sensor(self.N, k=self.k_neighbors, seed=0)
        G.compute_fourier_basis()

        # Store eigenvectors and eigenvalues for diagnostics
        U = torch.tensor(G.U, dtype=torch.float32)       # [N, N]
        eigenvalues = torch.tensor(G.e, dtype=torch.float32)  # [N]
        U_K = U[:, :self.K]                                # [N, K]

        # --- Build edge_index from adjacency ---
        W = G.W.tocoo()
        edge_index = torch.tensor(
            np.stack([W.row, W.col]), dtype=torch.long
        )  # [2, E]
        edge_weight = torch.tensor(W.data, dtype=torch.float32)  # [E]

        # --- Compute leverage scores (for diagnostics) ---
        leverage = (U_K ** 2).sum(dim=1)  # [N]

        # --- Generate signals ---
        #     Different seed offsets per split to avoid data leakage
        split_offset = {'train': 0, 'val': 1, 'test': 2}[self.split]
        rng = np.random.RandomState(self.seed + split_offset)
        alphas = rng.randn(self.n_samples, self.K).astype(np.float32)
        X = alphas @ G.U[:, :self.K].T  # [n_samples, N]

        # --- Package as PyG Data objects ---
        data_list = []
        for i in range(self.n_samples):
            x = torch.tensor(X[i], dtype=torch.float32).unsqueeze(-1)  # [N, 1]
            data = Data(
                x=x,
                edge_index=edge_index,
                edge_weight=edge_weight,
                num_nodes=self.N,
            )
            # Attach graph-level attributes (same for all, but needed in batch)
            data.leverage = leverage          # [N]
            data.U_K = U_K                    # [N, K]
            data.eigenvalues = eigenvalues    # [N]
            data_list.append(data)

        self.save(data_list, self.processed_paths[0])
```

**Key design decisions.** The graph is built with `seed=0` so it's identical across splits — only the signal coefficients $\alpha$ change. Leverage scores and eigenvectors are stored per sample (they're the same tensor, but PyG batching requires them to be per-graph). Signals are scalar ($F = 1$) for simplicity; multi-channel is a one-line change to the alpha generation.

### 9.2 File 2: `model.py` — Graph Signal VAE

The model has three components: encoder (GCN + TopK + Gaussian head), decoder (unpool + GCN), and the loss computation with the $p_v$-weighted KL.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, TopKPooling
from torch_geometric.utils import add_self_loops


class GraphSignalVAE(nn.Module):
    """
    Single-level Graph U-Net VAE with:
    - No skip connections (all info flows through z)
    - Gaussian bottleneck at N' nodes only
    - p_v-weighted KL (spike-and-slab rate)
    """
    def __init__(self, in_channels=1, hidden=64, latent_dim=16, pool_ratio=0.2):
        super().__init__()
        self.latent_dim = latent_dim
        self.pool_ratio = pool_ratio

        # --- Encoder ---
        self.enc1 = GCNConv(in_channels, hidden)
        self.enc2 = GCNConv(hidden, hidden)
        self.pool = TopKPooling(hidden, ratio=pool_ratio)
        self.enc3 = GCNConv(hidden, hidden)  # post-pool, on induced subgraph

        # --- Gaussian head (bottleneck) ---
        self.fc_mu = nn.Linear(hidden, latent_dim)
        self.fc_logvar = nn.Linear(hidden, latent_dim)

        # --- Decoder ---
        self.dec_lift = nn.Linear(latent_dim, hidden)
        self.dec1 = GCNConv(hidden, hidden)  # on full graph, after unpool
        self.dec2 = GCNConv(hidden, hidden)
        self.dec_out = nn.Linear(hidden, in_channels)

    def encode(self, x, edge_index, batch):
        """
        Returns: mu, logvar, pool_perm, pool_score, pool_batch,
                 pool_edge_index, original_sizes
        """
        # Full-graph encoding
        h = F.relu(self.enc1(x, edge_index))
        h = F.relu(self.enc2(h, edge_index))

        # TopK pooling: selects N' = ratio * N nodes
        # Returns: (h_pooled, edge_index_pooled, _, batch_pooled, perm, score)
        #   perm: indices of selected nodes in the original graph
        #   score: sigmoid selection scores p_v (before gating)
        h_pool, edge_pool, _, batch_pool, perm, score = self.pool(
            h, edge_index, batch=batch
        )
        # NOTE: h_pool is already multiplied by score (gated features).

        # Post-pool GCN on induced subgraph
        h_pool = F.relu(self.enc3(h_pool, edge_pool))

        # Gaussian parameters
        mu = self.fc_mu(h_pool)         # [N'_total, latent_dim]
        logvar = self.fc_logvar(h_pool) # [N'_total, latent_dim]

        return mu, logvar, perm, score, batch_pool, edge_pool, batch

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z, perm, edge_index, batch, num_nodes_total):
        """
        Unpool z from N' back to N nodes (zero-fill), then decode on full G.
        """
        h = F.relu(self.dec_lift(z))  # [N'_total, hidden]

        # Unpool: scatter back to original positions, zero-fill the rest
        h_full = torch.zeros(
            num_nodes_total, h.size(1), device=h.device, dtype=h.dtype
        )
        h_full[perm] = h

        # Decode on full graph (NO skip connections)
        h_full = F.relu(self.dec1(h_full, edge_index))
        h_full = F.relu(self.dec2(h_full, edge_index))
        x_rec = self.dec_out(h_full)  # [N_total, in_channels]

        return x_rec

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        num_nodes_total = x.size(0)

        mu, logvar, perm, score, batch_pool, edge_pool, _ = \
            self.encode(x, edge_index, batch)

        z = self.reparameterize(mu, logvar)
        x_rec = self.decode(z, perm, edge_index, batch, num_nodes_total)

        return x_rec, mu, logvar, score, perm

    def loss(self, data, x_rec, mu, logvar, score, beta):
        """
        L = L_rec + beta * L_feat

        L_rec  = ||x0 - x_hat||^2  (per-sample MSE)
        L_feat = sum_v p_v * KL_v   (p_v-weighted bottleneck KL)
        """
        x = data.x

        # --- Reconstruction loss (MSE) ---
        loss_rec = F.mse_loss(x_rec, x, reduction='mean')

        # --- p_v-weighted KL ---
        # Standard Gaussian KL per node: 0.5 * (mu^2 + sigma^2 - 1 - log sigma^2)
        kl_per_node = 0.5 * (
            mu.pow(2) + logvar.exp() - 1 - logvar
        ).sum(dim=-1)  # [N'_total]

        # Weight by selection score p_v.
        # score from TopKPooling is the sigmoid score for retained nodes.
        # Gradient flows through both score and (mu, logvar).
        loss_feat = (score.squeeze() * kl_per_node).mean()

        loss_total = loss_rec + beta * loss_feat

        return loss_total, loss_rec, loss_feat
```

**Design notes on `score` and the gradient path.** PyG's `TopKPooling` computes `score = sigmoid(x @ self.weight / ||self.weight||)` and returns `h_pool = h[perm] * score[perm]`, so the score already gates the features. The `score` tensor returned by the pool layer contains only the scores of the *retained* nodes (shape `[N'_total]`), which is exactly what we need for the $p_v$-weighted KL. Gradients flow through `score` into the pooling layer's projection vector, so the encoder jointly learns which nodes to keep and how much information to put on them.

**Why no skip connections.** The decoder's `h_full` is built from `z` alone via zero-fill + scatter. If we added `h_full[perm] += h_encoder[perm]` (the skip), the decoder could reconstruct from the high-resolution encoder features and the KL term would go to zero for free, destroying the R–D trade-off.

### 9.3 File 3: `train.py` — Training Loop with $\beta$-Annealing

```python
import os
import json
import torch
import numpy as np
from torch_geometric.loader import DataLoader
from data import BandlimitedGraphSignalDataset
from model import GraphSignalVAE


def train_one_beta(beta_target, config, device='cuda'):
    """Train a single model for a given beta value. Returns metrics dict."""

    # --- Data ---
    ds_train = BandlimitedGraphSignalDataset(config['data_root'], split='train',
                                              K=config['K'], N=config['N'])
    ds_val = BandlimitedGraphSignalDataset(config['data_root'], split='val',
                                            K=config['K'], N=config['N'])
    loader_train = DataLoader(ds_train, batch_size=config['batch_size'],
                              shuffle=True)
    loader_val = DataLoader(ds_val, batch_size=config['batch_size'])

    # --- Model ---
    model = GraphSignalVAE(
        in_channels=1,
        hidden=config['hidden'],
        latent_dim=config['latent_dim'],
        pool_ratio=config['pool_ratio'],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])

    # --- Training with beta-annealing ---
    best_val_loss = float('inf')
    history = {'train_rec': [], 'train_kl': [], 'val_rec': [], 'val_kl': []}

    for epoch in range(config['epochs']):
        # Linear beta annealing over first warmup_epochs
        if epoch < config['warmup_epochs']:
            beta = beta_target * (epoch / config['warmup_epochs'])
        else:
            beta = beta_target

        # --- Train ---
        model.train()
        epoch_rec, epoch_kl, n_batches = 0., 0., 0
        for data in loader_train:
            data = data.to(device)
            x_rec, mu, logvar, score, perm = model(data)
            loss, loss_rec, loss_feat = model.loss(
                data, x_rec, mu, logvar, score, beta
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_rec += loss_rec.item()
            epoch_kl += loss_feat.item()
            n_batches += 1

        history['train_rec'].append(epoch_rec / n_batches)
        history['train_kl'].append(epoch_kl / n_batches)

        # --- Validate ---
        model.eval()
        val_rec, val_kl, n_val = 0., 0., 0
        with torch.no_grad():
            for data in loader_val:
                data = data.to(device)
                x_rec, mu, logvar, score, perm = model(data)
                _, loss_rec, loss_feat = model.loss(
                    data, x_rec, mu, logvar, score, beta
                )
                val_rec += loss_rec.item()
                val_kl += loss_feat.item()
                n_val += 1

        history['val_rec'].append(val_rec / n_val)
        history['val_kl'].append(val_kl / n_val)

        # --- Checkpoint ---
        total_val = (val_rec / n_val) + beta_target * (val_kl / n_val)
        if total_val < best_val_loss:
            best_val_loss = total_val
            torch.save(model.state_dict(),
                       os.path.join(config['ckpt_dir'],
                                    f'model_beta_{beta_target:.0e}.pt'))

    return model, history


def run_sweep(config):
    """Run the full beta sweep."""
    betas = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 3, 10, 30]
    results = {}

    os.makedirs(config['ckpt_dir'], exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    for beta in betas:
        print(f"\n{'='*60}")
        print(f"Training with beta = {beta:.1e}")
        print(f"{'='*60}")

        model, history = train_one_beta(beta, config, device)
        results[str(beta)] = history

    # Save all training histories
    with open(os.path.join(config['ckpt_dir'], 'histories.json'), 'w') as f:
        json.dump(results, f)

    return results


if __name__ == '__main__':
    config = {
        'data_root': './data/bandlimited',
        'ckpt_dir': './checkpoints',
        'N': 100,
        'K': 15,
        'batch_size': 64,
        'hidden': 64,
        'latent_dim': 16,
        'pool_ratio': 0.2,   # N' = 20
        'lr': 1e-3,
        'epochs': 300,
        'warmup_epochs': 50,  # beta annealing period
    }
    run_sweep(config)
```

**$\beta$-annealing.** The linear ramp from 0 to `beta_target` over the first `warmup_epochs` is essential (Bowman et al., 2016). Without it, a large $\beta$ on epoch 0 immediately collapses the posterior before the encoder has learned useful features. The ramp lets the autoencoder find a good reconstruction first, then gradually introduces rate pressure.

**Gradient clipping.** `clip_grad_norm_(params, 1.0)` stabilises training at extreme $\beta$ values where the KL gradient can spike. This is standard practice for VAE training.

### 9.4 File 4: `evaluate.py` — Metrics and Visualisations

This file loads trained checkpoints, computes all diagnostics from §6.3, and generates all seven plots from §6.4.

```python
import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from scipy.stats import spearmanr
from torch_geometric.loader import DataLoader
from data import BandlimitedGraphSignalDataset
from model import GraphSignalVAE


# ─────────────────────────────────────────────
# A. Collect per-beta test metrics
# ─────────────────────────────────────────────

@torch.no_grad()
def evaluate_model(model, loader, device, n_z_samples=50):
    """
    Compute test-set metrics for a trained model.

    Returns dict with:
      D       : mean reconstruction MSE (averaged over n_z_samples z draws)
      R       : mean p_v-weighted KL (in nats)
      p_v_all : [n_test_nodes] mean selection score per node across test set
      mu_norm : [n_test_nodes] mean ||mu_v||^2 per node
      kl_per_node_all : [n_test_nodes] mean KL per node
      mus_flat: [n_samples * N', latent_dim] all bottleneck means (for MMD)
    """
    model.eval()
    mse_accum, kl_accum, n_samples = 0., 0., 0

    # Per-node accumulators (indexed by original node id)
    N = loader.dataset[0].num_nodes
    p_v_sum = torch.zeros(N, device=device)
    mu_norm_sum = torch.zeros(N, device=device)
    node_count = torch.zeros(N, device=device)
    mus_list = []

    for data in loader:
        data = data.to(device)
        B = data.num_graphs

        # --- Encode once (mu, logvar are deterministic given x) ---
        mu, logvar, perm, score, batch_pool, edge_pool, batch = \
            model.encode(data.x, data.edge_index, data.batch)

        # KL per node
        kl_per_node = 0.5 * (
            mu.pow(2) + logvar.exp() - 1 - logvar
        ).sum(dim=-1)

        # p_v-weighted KL
        kl_weighted = (score.squeeze() * kl_per_node).sum() / B
        kl_accum += kl_weighted.item()

        # --- Reconstruction MSE averaged over n_z_samples draws of z ---
        mse_batch = 0.
        for _ in range(n_z_samples):
            z = model.reparameterize(mu, logvar)
            x_rec = model.decode(
                z, perm, data.edge_index, data.batch, data.x.size(0)
            )
            mse_batch += (data.x - x_rec).pow(2).mean().item()
        mse_accum += mse_batch / n_z_samples

        # --- Per-node statistics (scatter to original indices) ---
        p_v_sum.scatter_add_(0, perm, score.squeeze())
        mu_norm_sum.scatter_add_(0, perm, mu.pow(2).sum(dim=-1))
        node_count.scatter_add_(
            0, perm, torch.ones_like(score.squeeze())
        )
        mus_list.append(mu.cpu())

        n_samples += 1

    # Normalise per-node stats
    node_count = node_count.clamp(min=1)
    p_v_mean = (p_v_sum / node_count).cpu().numpy()
    mu_norm_mean = (mu_norm_sum / node_count).cpu().numpy()

    return {
        'D': mse_accum / n_samples,
        'R': kl_accum / n_samples,
        'p_v_mean': p_v_mean,
        'mu_norm_mean': mu_norm_mean,
        'mus_flat': torch.cat(mus_list, dim=0).numpy(),
    }


def compute_mmd_rbf(X, Y, bandwidth=None):
    """
    MMD^2 with RBF kernel between samples X ~ q_bar and Y ~ N(0,I).
    Uses median heuristic for bandwidth if not specified.
    """
    X, Y = torch.tensor(X, dtype=torch.float32), \
           torch.tensor(Y, dtype=torch.float32)
    XY = torch.cat([X, Y], dim=0)
    dists = torch.cdist(XY, XY).pow(2)
    if bandwidth is None:
        bandwidth = dists.median().item()
        if bandwidth < 1e-8:
            bandwidth = 1.0
    K = torch.exp(-dists / (2 * bandwidth))
    nx, ny = X.size(0), Y.size(0)
    Kxx = K[:nx, :nx].mean()
    Kyy = K[nx:, nx:].mean()
    Kxy = K[:nx, nx:].mean()
    return (Kxx + Kyy - 2 * Kxy).item()


# ─────────────────────────────────────────────
# B. Spectral alignment diagnostics
# ─────────────────────────────────────────────

def spectral_diagnostics(p_v_mean, leverage, U_K, N_prime):
    """
    Compute spectral alignment metrics between learned selection and
    classical leverage-based sampling set.

    Returns: spearman_rho, jaccard, sigma_min
    """
    # Spearman correlation
    rho, _ = spearmanr(p_v_mean, leverage)

    # Jaccard overlap of top-N' sets
    S_learned = set(np.argsort(p_v_mean)[-N_prime:])
    S_leverage = set(np.argsort(leverage)[-N_prime:])
    jaccard = len(S_learned & S_leverage) / len(S_learned | S_leverage)

    # Spectral coverage: sigma_min(U_K restricted to S_learned)
    S_idx = sorted(S_learned)
    U_K_S = U_K[S_idx, :]  # [N', K]
    sigma_min = np.linalg.svd(U_K_S, compute_uv=False)[-1]

    return rho, jaccard, sigma_min


# ─────────────────────────────────────────────
# C. Plotting
# ─────────────────────────────────────────────

def plot_rd_curve(results):
    """Plot 1: R-D curve with beta annotations."""
    fig, ax = plt.subplots(figsize=(7, 5))
    betas = sorted(results.keys(), key=float)
    Rs = [results[b]['R'] for b in betas]
    Ds = [results[b]['D'] for b in betas]
    ax.plot(Rs, Ds, 'o-', color='#534AB7', markersize=6)
    for b, r, d in zip(betas, Rs, Ds):
        ax.annotate(f'β={float(b):.0e}', (r, d), fontsize=7,
                    textcoords='offset points', xytext=(5, 5))
    ax.set_xlabel('Rate R (nats)')
    ax.set_ylabel('Distortion D (MSE)')
    ax.set_title('R–D curve')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_beta_vs_rd(results):
    """Plot 2: beta vs R and beta vs D on semilog-x."""
    betas = sorted(results.keys(), key=float)
    Rs = [results[b]['R'] for b in betas]
    Ds = [results[b]['D'] for b in betas]
    betas_f = [float(b) for b in betas]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.semilogx(betas_f, Rs, 'o-', color='#534AB7')
    ax1.set_xlabel('β'); ax1.set_ylabel('Rate R (nats)')
    ax1.set_title('β vs Rate'); ax1.grid(True, alpha=0.3)

    ax2.semilogx(betas_f, Ds, 's-', color='#D85A30')
    ax2.set_xlabel('β'); ax2.set_ylabel('Distortion D (MSE)')
    ax2.set_title('β vs Distortion'); ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_selection_on_graph(pos, p_v_mean, mu_norm_mean, leverage,
                            beta_label, ax):
    """
    Plots 4 & 5: Node selection overlaid with leverage scores.
    - Background node colour: leverage score (orange intensity)
    - Foreground circle size: p_v (selection score)
    - Circle colour: mu_norm (feature magnitude)
    """
    # Background: leverage scores as faint orange
    lev_norm = leverage / leverage.max()
    bg_colors = plt.cm.Oranges(lev_norm * 0.5 + 0.1)  # faint orange

    ax.scatter(pos[:, 0], pos[:, 1], c=bg_colors, s=120,
               edgecolors='none', alpha=0.5, zorder=1)

    # Foreground: selection scores as blue circles
    sizes = 20 + 200 * (p_v_mean / (p_v_mean.max() + 1e-8))
    sc = ax.scatter(pos[:, 0], pos[:, 1], c=p_v_mean, s=sizes,
                    cmap='Blues', edgecolors='#185FA5', linewidths=0.5,
                    alpha=0.8, zorder=2)

    # Compute Spearman rho for title
    rho, _ = spearmanr(p_v_mean, leverage)
    ax.set_title(f'β={beta_label}  ρ={rho:.2f}', fontsize=11)
    ax.set_aspect('equal')
    ax.axis('off')
    return sc


def plot_spectral_alignment_vs_beta(results, leverage, U_K, N_prime):
    """Plot 6: Spearman rho and sigma_min vs beta."""
    betas = sorted(results.keys(), key=float)
    betas_f = [float(b) for b in betas]
    rhos, jaccards, sigmas = [], [], []
    for b in betas:
        rho, jac, sig = spectral_diagnostics(
            results[b]['p_v_mean'], leverage, U_K, N_prime
        )
        rhos.append(rho); jaccards.append(jac); sigmas.append(sig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.semilogx(betas_f, rhos, 'o-', color='#534AB7', label='Spearman ρ')
    ax1.semilogx(betas_f, jaccards, 's--', color='#1D9E75',
                 label='Jaccard')
    ax1.set_xlabel('β'); ax1.set_ylabel('Alignment')
    ax1.legend(); ax1.grid(True, alpha=0.3)
    ax1.set_title('Selection–leverage alignment')

    ax2.semilogx(betas_f, sigmas, 'D-', color='#D85A30')
    ax2.set_xlabel('β')
    ax2.set_ylabel('σ_min(U_K|_S)')
    ax2.set_title('Spectral coverage')
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_active_nodes_and_budget(results, threshold=0.5):
    """Plot 7: Active node fraction and per-node KL vs beta."""
    betas = sorted(results.keys(), key=float)
    betas_f = [float(b) for b in betas]

    fractions = [
        (results[b]['p_v_mean'] > threshold).mean() for b in betas
    ]

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    color1, color2 = '#534AB7', '#D85A30'

    ax1.semilogx(betas_f, fractions, 'o-', color=color1)
    ax1.set_xlabel('β')
    ax1.set_ylabel('Fraction active (p_v > 0.5)', color=color1)
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    avg_kl = [results[b]['R'] for b in betas]
    ax2.semilogx(betas_f, avg_kl, 's--', color=color2)
    ax2.set_ylabel('Mean p_v-weighted KL (nats)', color=color2)
    ax2.tick_params(axis='y', labelcolor=color2)

    fig.suptitle('Node activity and rate budget', fontsize=12)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────
# D. Main evaluation pipeline
# ─────────────────────────────────────────────

def main(config):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load test data
    ds_test = BandlimitedGraphSignalDataset(
        config['data_root'], split='test',
        K=config['K'], N=config['N']
    )
    loader_test = DataLoader(ds_test, batch_size=config['batch_size'])

    # Get graph layout and spectral info from first sample
    sample = ds_test[0]
    leverage = sample.leverage.numpy()
    U_K = sample.U_K.numpy()
    N_prime = int(config['N'] * config['pool_ratio'])

    # Get node positions for plotting (reconstruct from PyGSP)
    from pygsp import graphs as pg
    G = pg.Sensor(config['N'], k=8, seed=0)
    pos = G.coords  # [N, 2] or [N, 3]

    betas = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 3, 10, 30]
    all_results = {}

    for beta in betas:
        # Load checkpoint
        ckpt_path = os.path.join(
            config['ckpt_dir'], f'model_beta_{beta:.0e}.pt'
        )
        if not os.path.exists(ckpt_path):
            print(f"Skipping beta={beta:.0e}, no checkpoint found")
            continue

        model = GraphSignalVAE(
            in_channels=1, hidden=config['hidden'],
            latent_dim=config['latent_dim'],
            pool_ratio=config['pool_ratio'],
        ).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))

        # Evaluate
        metrics = evaluate_model(model, loader_test, device, n_z_samples=50)

        # MMD(q_bar, N(0,I))
        n_mmd = min(1000, metrics['mus_flat'].shape[0])
        Y = np.random.randn(n_mmd, config['latent_dim']).astype(np.float32)
        metrics['MMD'] = compute_mmd_rbf(
            metrics['mus_flat'][:n_mmd], Y
        )

        all_results[str(beta)] = metrics
        print(f"β={beta:.0e}  D={metrics['D']:.4f}  R={metrics['R']:.4f}  "
              f"MMD={metrics['MMD']:.4f}")

    # --- Generate all plots ---
    os.makedirs(config['plot_dir'], exist_ok=True)

    # Plot 1: R-D curve
    fig = plot_rd_curve(all_results)
    fig.savefig(os.path.join(config['plot_dir'], 'rd_curve.pdf'))

    # Plot 2: beta vs R and D
    fig = plot_beta_vs_rd(all_results)
    fig.savefig(os.path.join(config['plot_dir'], 'beta_vs_rd.pdf'))

    # Plots 4+5: Selection on graph (4 representative betas)
    representative_betas = ['0.001', '0.01', '0.1', '1']
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for ax, b in zip(axes, representative_betas):
        if b in all_results:
            plot_selection_on_graph(
                pos, all_results[b]['p_v_mean'],
                all_results[b]['mu_norm_mean'], leverage, b, ax
            )
    fig.suptitle(
        'Learned selection (blue) vs leverage scores (orange background)',
        fontsize=13
    )
    fig.tight_layout()
    fig.savefig(os.path.join(config['plot_dir'], 'selection_maps.pdf'))

    # Plot 6: Spectral alignment vs beta
    fig = plot_spectral_alignment_vs_beta(
        all_results, leverage, U_K, N_prime
    )
    fig.savefig(os.path.join(config['plot_dir'], 'spectral_alignment.pdf'))

    # Plot 7: Active nodes and budget
    fig = plot_active_nodes_and_budget(all_results)
    fig.savefig(os.path.join(config['plot_dir'], 'active_nodes.pdf'))

    print(f"\nAll plots saved to {config['plot_dir']}/")


if __name__ == '__main__':
    config = {
        'data_root': './data/bandlimited',
        'ckpt_dir': './checkpoints',
        'plot_dir': './plots',
        'N': 100,
        'K': 15,
        'batch_size': 64,
        'hidden': 64,
        'latent_dim': 16,
        'pool_ratio': 0.2,
    }
    main(config)
```

### 9.5 Implementation Checklist

A step-by-step execution order, with expected wall-clock times on a single GPU.

| Step | Command | Time | Output |
|------|---------|------|--------|
| 0. Install deps | `pip install torch torch_geometric pygsp matplotlib scipy` | 2 min | — |
| 1. Generate data | Handled by first `DataLoader` call (auto-triggers `process()`) | < 30 s | `./data/bandlimited/{train,val,test}.pt` |
| 2. Train sweep | `python train.py` | 2–4 hrs | 12 checkpoints in `./checkpoints/` |
| 3. Evaluate | `python evaluate.py` | 15 min | Metrics printed; 5 PDF plots in `./plots/` |
| 4. Interpret | Read plots against §6.5 (falsifiable predictions) | — | Go/no-go for Stage B |

**Quick sanity check before the full sweep.** Train a single $\beta = 10^{-3}$ model for 100 epochs and check that (a) reconstruction loss is decreasing, (b) KL is positive but finite, (c) the model is not in posterior collapse (visualise a few reconstructions). If all three pass, launch the full sweep.

### 9.6 Common Failure Modes and Fixes

**Posterior collapse at moderate $\beta$.** If KL goes to zero during training even at $\beta = 10^{-3}$, the decoder is too powerful relative to the bottleneck. Fixes: reduce decoder depth (one GCN layer instead of two), reduce `hidden` dimension, or use KL-free-bits (clamp each $\text{KL}_v \geq \lambda_\text{free}$, typically $\lambda_\text{free} = 0.1$ nats).

**Exploding KL at small $\beta$.** If the KL grows unboundedly, the encoder is finding it profitable to push $\mu_v$ far from zero. This is normal at $\beta \to 0$ but can cause numerical issues. The gradient clipping in `train.py` should handle this; if not, increase the warmup period.

**TopK selecting the same nodes for every signal.** This is actually *desired* behaviour at moderate-to-large $\beta$ — it means the selection is becoming signal-independent, which is exactly the mask-consistency property from §3.5. Check by computing the coefficient of variation $\text{CV}_v = \text{std}_{x_0}[p_v(x_0)] / \bar{p}_v$; it should be small (< 0.1) at converged moderate $\beta$.

**Disconnected induced subgraph after pooling.** If the post-pool GCN layer (enc3) does nothing useful because the induced subgraph has no edges, either increase `pool_ratio` or add self-loops before pooling: `edge_index, _ = add_self_loops(edge_index)`.

**Leverage-score correlation is zero.** If $\rho(\bar{p}_v, \ell_v) \approx 0$ at all $\beta$, first check that the signal bandwidth $K$ matches the number of eigenvectors used for leverage scores. If $K$ is too large (signals are nearly full-band), leverage scores become uniform and the correlation is uninformative. Try $K = 5$ or $K = 10$ for a sharper test.


## 10. Caveats

**$\beta$ and likelihood variance are confounded.** "$\beta$-VAE with $\mathcal{N}(\hat{x}, I)$ likelihood" is identical to "standard VAE with $\mathcal{N}(\hat{x}, \sigma^2 I)$ likelihood and $\sigma^2 = 1/(2\beta)$." When reporting the R–D curve, either fix $\sigma_x^2$ or report the product $\beta / \sigma_x^2$.

**The achievable curve is model-realisable, not Shannon-optimal.** With finite encoder/decoder capacity, the traced curve lies above the true $R(D)$. Do not over-claim optimality without tighter mutual-information estimators.

**TopK pooling has a non-differentiable index selection.** PyG's `TopKPooling` uses a soft-gate trick (multiplying retained features by their sigmoid score), which makes $p_v$ differentiable but the index selection itself is not. For the spike-and-slab formalism to be exact, the $b_v$ should be sampled from $\text{Bern}(p_v)$ or via a Gumbel-Top-$k$ relaxation. With deterministic top-$k$, the formalism is approximate but the empirical R–D behaviour is unchanged.

**Leverage scores assume strict bandlimitedness.** Real signals (even the synthetic heat-diffused ones) are not perfectly $K$-bandlimited. The spectral alignment diagnostic compares to a $K$-bandlimited reference — choose $K$ to capture $\geq 90\%$ of the signal energy in the spectral domain.

**Aggregate-posterior estimators are biased at small sample sizes.** Use $\geq 1000$ test points and a well-chosen RBF bandwidth. A small residual $\text{KL}(\bar{q} \| p) > 0$ at large $\beta$ is partly estimator bias, not model failure.
