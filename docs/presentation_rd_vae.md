---
marp: true
theme: default
paginate: true
math: katex
size: 16:9
header: 'Graph-Signal VAE — A Rate-Distortion View of Learned Node Sampling'
footer: 'ESE 6740: Final Project · May 11, 2026'
style: |
  section {
    font-size: 24px;
    padding: 25px 60px 50px; /* top 25, sides 60, bottom 50 — was 50 all around */
    justify-content: flex-start;     /* anchor at top, not vertically centered */
  }
  section h1 {
    font-size: 36px;
    margin: 0 0 0.5em;
  }
  section p, section li { line-height: 1.4; }

  /* Make the bullet list grow to fill remaining space, and distribute bullets uniformly */
  section ul, section ol {
    flex-grow: 1;
    display: flex;
    flex-direction: column;
    justify-content: space-around;
    margin: 0;
  }
  section img { display: block; margin: 0 auto; }

  /* tight: stay compact at top (don't distribute) */
  section.tight {
    font-size: 20px;
    padding: 18px 50px 40px;    /* was 40 50 — top down to 18 */
  }
  section.tight ul, section.tight ol {
    justify-content: flex-start;
  }
  section.tight li { margin-block: 0.35em; }

  /* caption: figure-heavy slides */
  section.caption {
    font-size: 22px;
    padding: 18px 50px 30px;     /* match tight, was 30 50 */
  }
  section.caption img { max-height: 78vh; }

  /* References pinned to the bottom of .tight slides — sits just above the global footer/pagination strip.
     The :not(:has(img)) safeguard ensures figure slides (where the trailing <p> wraps an inline <img>) are NOT
     affected. */
  section.tight > p:last-of-type:not(:has(img)) {
    position: absolute;
    bottom: 52px;
    left: 50px;
    right: 50px;
    margin: 0;
    font-size: 0.72em;
    line-height: 1.35;
    opacity: 0.78;
  }

  /* Inline color highlights — usage:  <span class="blue">text</span>
     For KaTeX math, use \textcolor{#2266dd}{...} inside $...$ or $$...$$. */
  .blue   { color: #2266dd; }
  .red    { color: #cc3333; }
  .green  { color: #228855; }
  .gold   { color: #b87a00; }
  .orange { color: #dd6622; }

  /* Semantic shortcuts (color + bold) — usage:  <span class="key">text</span> */
  .key   { color: #2266dd; font-weight: 600; }
  .warn  { color: #cc3333; font-weight: 600; }
  .good  { color: #228855; font-weight: 600; }



---

<!--
FIGURES SOURCE
==============
All figures below come from the 12-β production sweep at:
    outputs/2026-05-10/16-22-50/
    (cosine LR decay, epochs=1000, batches=250,
     betas={1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10})

To render:
    marp docs/presentation_rd_vae.md --pdf --allow-local-files \
        -o presentation_rd_vae.pdf
-->

# Graph-Signal VAE
## A Rate–Distortion View of Learned Node Sampling

Yigit Berkay Uslu · May 11th, 2026. 
University of Pennsylvania, ESE

---
<!-- _class: tight -->

# Motivation

- Classical theory tells us **which** graph nodes to sample for a $K$-bandlimited signal.
> The rows of $U_K$ with largest leverage scores $\Leftrightarrow$ where the bandlimited eigenvectors carry the most energy<sup>1,2</sup>.
- **Can a VAE *learn* this sampling rule directly from data?**
> **Yes**, at moderate $\beta$ the model rediscovers leverage-score sampling. 

- **What does the resulting rate–distortion trace look like?** 
> The $\beta$-parametric R–D trace turns out to be **non-monotone**.

[1] Anis, Gadde, Ortega. *Efficient sampling set selection for bandlimited graph signals using graph spectral proxies.* IEEE TSP, 2016.
[2] Tanaka, Eldar. *Generalized sampling on graphs with subspace and smoothness priors.* IEEE TSP, 2020.

---
<!-- _class: tight -->

# $\beta$-VAE ≡ Rate–Distortion Lagrangian

- The $\beta$-VAE objective is exactly a Lagrangian relaxation of constrained rate–distortion formulation<sup>3,4</sup>:
$$
\mathcal{L}_\beta(\phi,\theta) \;=\; \underbrace{\mathbb{E}_{p_d}\!\left[\,\|x_0 - \hat x_0\|^2\,\right]}_{\mathcal{D}\;:\;\text{distortion}\;\equiv\;\mathcal{L}_\text{rec}} \;+\; \beta\,\underbrace{\mathbb{E}_{p_d}\!\Big[\textstyle\sum_v p_v\,\mathrm{KL}_v\Big]}_{\mathcal{R}\;:\;\text{rate}\;\equiv\;\mathcal{L}_\text{feat}}.
$$
  - Encoder produces latents $z = E_\phi (x_0)$, decoder produces reconstructions $\hat x_0 = D_\theta (z)$.
- Per-node, $p_v$-weighed bottleneck KL regularization $\mathrm{KL}_v = \mathrm{D}_{\mathrm{KL}}\!\bigl(\mathcal{N}(z; \mu_v,\sigma_v^2)\,\big\|\,\mathcal{N}(z; 0,I)\bigr)$.
  - **Expected description cost** under a stochastic node selection.
- $\beta$ traces the **achievable** $(\mathcal{R},\mathcal{D})$ region by sweeping the Lagrange multiplier.
  - A proxy for the the **Shannon** $R(D)$ envelope<sup>5</sup>.

[3] Higgins et al. *β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework.* ICLR, 2017.
[4] Alemi et al. *Fixing a Broken ELBO.* ICML, 2018.
[5] Cover & Thomas. *Elements of Information Theory.* Wiley, 2006 — Ch. 10 (rate–distortion).

---
<!-- _class: tight -->

# Aggregate-posterior decomposition

- The rate term **splits** into a mutual-information and a prior-mismatch component <sup>6</sup>:
$$
\mathcal{R} \;=\; \mathbb{E}_{p_d}\!\left[\mathrm{KL}\bigl(q_\phi(z\mid x_0)\,\big\|\,p(z)\bigr)\right] \;=\; \underbrace{I_q(X;Z)}_{\text{info useful for recon.}} \;+\; \underbrace{\mathrm{KL}\bigl(\bar q(z)\,\big\|\,p(z)\bigr)}_{\text{prior mismatch}}.
$$

  <!-- - First term is the actual number of bits about $x_0$ that flow through the bottleneck $z$.
  - Second term is purely a prior-fit penalty. -->
<!-- - Genuine bits about $x_0$ flow through $I_q(X;Z)$; everything else is wasted rate spent on a misshapen aggregate posterior $\bar q(z) = \mathbb{E}_{p_d}[q_\phi(z\mid x_0)]$. -->
- Same spirit as the **Information Bottleneck**<sup>7</sup>, with reconstruction playing the role of *task-relevance*:
$$
\mathcal{L}_{\mathrm{IB}} = -I(Z; Y) +\beta I(X;Z).
$$

[6] Hoffman, Johnson. *ELBO Surgery: yet another way to carve up the variational evidence lower bound.* NeurIPS WS, 2016.
[7] Tishby, Pereira, Bialek. *The Information Bottleneck Method.* Allerton, 1999.

---
<!-- _class: tight -->

# Graph signal sampling theory


- **Setup.** Graph $G=(V,E)$ with $|V|=N$.
  - Decomposing Laplacian $L = U\,\Lambda\,U^\top$ yields orthonormal eigenvectors $U = [u_1, \dots, u_N]$.
  <!-- ; write $u_k(v)$ for the $v$-th entry of $u_k$. -->
- **$K$-bandlimited signal** $\;x_0 = U_K\,\alpha$, $\;\alpha \in \mathbb{R}^K$.
  - Lives in $\mathrm{span}(U_K) \subset \mathbb{R}^N$, where $U_K = [u_1, \dots, u_K] \in \mathbb{R}^{N\times K}$ collects the first $K$ eigenvectors.
- **Anis–Gadde–Ortega**<sup>1</sup>: For sampling set $S \subset V$ with $|S| \geq K$ and row-restricted submatrix $U_{K|S} \in \mathbb{R}^{|S|\times K}$, $x_0$ is recoverable from $\{x_0(v)\}_{v\in S}$ iff $\sigma_{\min}(U_{K|S}) > 0$.
- **Leverage scores** $\ell_v = \sum_{k=1}^{K} u_k(v)^2$.
  - Top-$N'$ by $\ell_v$ is a standard heuristic for approximating the $\sigma_{\min}$-optimal $S$.

> **Bridge to the VAE side:** Given that TopK pooling with selection scores $p \in [0,1]^N$ is a continuous relaxation of "pick subset $S$", does $p$ converge to $\ell$?

---
<!-- _class: tight -->

# Synthetic Dataset

![bg right:50% fit](../outputs/2026-05-10/16-22-50/diagnostics/signals_beta_1e-01.png)

- **Graph.** PyGSP random sensor graph, $N{=}100$ nodes placed in $[0,1]^2$ with $k{=}8$-nearest-neighbor edges.
<!-- ; fixed `seed=0` $\Rightarrow$ identical topology across splits. -->
- **Signals.** $K{=}15$-bandlimited Gaussian: $x_0 = U_K\,\alpha$, $\alpha\sim\mathcal{N}(0, I_K)$.
  <!-- - Each sample lives on a $15$-dimensional subspace in $\mathbb{R}^{100}$ — perfect setting to test whether the bottleneck recovers the right degrees of freedom. -->
- **Splits.** $2000$ / $500$ / $500$ $\Rightarrow$ train / val / test.
 <!-- (`signal_seed=42`, per-split seed offsets to prevent leakage). -->
<!-- - **Precomputed diagnostics.** Leverage scores $\ell_v$, eigenvectors $U_K$, and densified adjacency $(I+A)^p$ stored once per dataset and shared across all samples. -->

---

<!-- _class: tight -->

# Architecture

![bg right:55% fit](figures/architecture.svg)

- <span class="blue">TopK pool</span> produces **soft** scores $p_v\in[0,1]$.
- Node downsampling $C \in \{ 0, 1 \}^{N' \times N}$ produced by the scores.
<!-- a continuous relaxation of subset selection. -->
- <span class="blue">Subsequent encoding blocks</span> use a **densified subgraph**, $C\,(I+A)^p\,C^\top$, $p \geq 1$.
 <!-- encourages connectivity of the retained subgraph. -->
- <span class="green">The Gaussian bottleneck</span> $\bigl(\mu_v, \sigma_v^2\bigr)$ at each retained node $v\in V'$.
- <span class="red">Decoder</span> reconstructs *all* $N$ nodes from only $N'$ retained latents by <span class="red">zero-filling</span> at unselected.
<!-- — **no skip connections**, so the model must learn to fill in $x_0$ entirely from the bottleneck. -->

---
<!-- _class: tight -->

# Training a $\beta$-VAE

![bg right:60% fit](../outputs/2026-05-10/16-22-50/diagnostics/diagnostics_beta_1e-01.png)

<!-- - Adam, batch $=250$, $\mathrm{lr}=2\!\times\!10^{-3}$ with **cosine** decay to $0.1\times$ over $1000$ epochs. -->
- Linear $\beta$-annealing $0\!\to\!\beta_\text{target}$ over the first $50$ epochs<sup>8</sup>.
- Training diagnostics at $\beta{=}10^{-1}$ are healthy.
<!-- : $\mathcal{L}_\text{rec}$ plateaus by $\sim$epoch $400$; $\mathcal{L}_\text{feat}$ decays to near-zero past warmup; gradient-norm oscillation tames as the cosine LR decay rolls in. -->

[8] Bowman et al. *Generating Sentences from a Continuous Space.* CoNLL, 2016 — KL annealing.

---
<!-- _class: tight -->

# Empirical R–D Trace

- The $\beta$-parametric trace $\bigl(\mathcal{R}(\beta), \mathcal{D}(\beta)\bigr)$ is **non-monotone**.
<!-- : distortion $\mathcal{D}$ drops from $\beta{=}10^{-3}$ to $\beta{\approx}10^{-1}$, then collapses at $\beta{=}1$. -->

![w:600](../outputs/2026-05-10/16-22-50/plots/01_rd_curve.png)

- The $\beta$-parametric trace is *not* a violation of the true $R(D)$ envelope. 
 <!-- — it's the parametric trace, not the boundary. -->

---
<!-- _class: tight -->

# $\beta$ has two distinct roles

- $\mathcal{R}(\beta)$ is **monotone** as expected, while $\mathcal{D}(\beta)$ is **U-shaped**.

![w:1080](../outputs/2026-05-10/16-22-50/plots/02_beta_vs_rd.png)


<!-- the bottleneck narrows as expected. -->
- $\beta$ controls *both* bottleneck width *and* prior pull, and only one of them is monotonically beneficial<sup>9</sup>.

[9] Burgess et al. *Understanding disentangling in β-VAE.* NeurIPS Workshops, 2018.

---
<!-- _class: tight -->

# Revisiting aggregate-posterior decomposition

![w:1080](../outputs/2026-05-10/16-22-50/plots/03_aggregate_posterior.png)
- Most of the small-$\beta$ rate $\mathcal{R}$ is due to **prior mismatch**, not $I_q(X;Z)$.
<!-- - $\mathrm{KL}(\bar q\,\|\,p)$ drops $6.90\!\to\!0.38$ from $\beta{=}10^{-3}$ to $10^{-1}$ — most of the small-$\beta$ rate $\mathcal{R}$ is **prior mismatch**, not $I_q(X;Z)$. -->
- The aggregate posterior is pulled towards the prior $p(z)$.
<!-- - MMD$^2(\bar q, p)$ moves the same direction ($0.15 \to 0.005$): the aggregate posterior genuinely aligns with the prior $p(z)$. -->

---
<!-- _class: tight -->

# Spectral alignment
- Moderate rate pressure $\;\; \Longrightarrow \;\;$ encoder converges on the **Anis–Gadde–Ortega optimum**.

![w:1080](../outputs/2026-05-10/16-22-50/plots/06_spectral_alignment_vs_beta.png)

- **Left**: learned $\bar p$ ranks nodes the way classical leverage does.
  <!-- - $\rho$ and Jaccard both climb through the sweet spot. -->
- **Right**: the learned $S$ stays a valid uniqueness set ($\sigma_{\min}(U_K|_S){>}0$) until posterior collapse drops it back to zero.

---
<!-- _class: tight -->

# Spectral co-alignment at the sweet spot ($\beta=10^{-1}$)

- Two views of the same alignment for the R–D sweet-spot model.

![w:1280](../outputs/2026-05-10/16-22-50/diagnostics/spectral_beta_1e-01.png)

- **Spatial** (left and right): <span class="blue">Retention frequencies</span> correlate with <span class="orange">top-leverage nodes</span> ($\rho{=}{+}0.784$).
- **Spectral** (middle): Rate allocation to the higher-frequency modes that matter, well above the $\bar p{=}0.20$ uniform reference.
<!-- selection mass $\sum_v \bar p_v\,u_k(v)^2$ peaks on the higher-frequency eigenvectors $k{=}9{-}15$ where signal energy lives — the model allocates rate to the modes that matter, well above the $\bar p{=}0.20$ uniform reference.  -->
<!-- - **Temporal** (right): $\rho(\bar p, \ell)$ rises from $\sim{0.5}$ to $\sim{0.78}$ in the first $\sim{100}$ epochs and holds. --> -->

---
<!-- _class: tight -->

# Spectral co-alignment (cont.)
- <span class="blue">Selected nodes</span> sit on <span class="orange">high-magnitude regions</span> of the top-$K$ eigenvectors $u_1, \dots, u_K$.

![w:1280](../outputs/2026-05-10/16-22-50/plots/05_eigenvector_overlay.png)

- Learned $\bar p$ tracks the bandlimited subspace $\mathrm{span}(U_K)$.
 <!-- not just leverage $\ell$ as a scalar summary. -->

---
<!-- _class: tight -->

# Reconstruction at a sweet-spot ($\beta=10^{-1}$)

![bg right:60% fit](../outputs/2026-05-10/16-22-50/diagnostics/signals_beta_1e-01.png)

- $\hat x_0$ visually matches $x_0$ despite using only $N'{=}20$ retained nodes out of $N{=}100$.

- The same plot at $\beta{=}1$ shows mean-only outputs $\;\; \Longrightarrow \;\;$ posterior collapse.

---
<!-- _class: tight -->

# Takeaways

- **Classical sampling falls out of a VAE.** At moderate $\beta$, $\bar p \approx \ell$.
<!-- the learned selection $\bar p$ tracks the leverage scores $\ell$. -->
- **R–D trace is non-monotone**. $\beta$ is narrowing the bottleneck *and* pulling $\bar q$ onto the prior simultaneously.
- **Distortion and spectral alignment co-improve**. Both governed by the same quantity: $\sigma_{\min}(U_K|_S)$.
