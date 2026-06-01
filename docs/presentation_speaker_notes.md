# Speaker Notes — Graph-Signal VAE (ESE 6740 Final Project)

**Length:** 15 minutes · 16 slides · ~55 s / slide on average
**Three things to leave with the audience:**
1. β-VAE = rate–distortion Lagrangian (theory bridge).
2. At moderate β, the learned selection $\bar p$ rediscovers the classical leverage scores $\ell$ — *without ever being told about them*.
3. The β-trace is non-monotone because β plays **two roles** at once; Hoffman–Johnson decomposition cleanly separates "useful rate" from "prior mismatch."

**Time budget guide (sum = 14 min, leaving 1 min for transitions/audience):**

| # | Slide | Budget |
|---|---|---|
| 1 | Title | 10 s |
| 2 | Motivation | 60 s |
| 3 | β-VAE ≡ R-D Lagrangian | 75 s |
| 4 | Aggregate-posterior decomposition | 75 s |
| 5 | Graph signal sampling theory | 75 s |
| 6 | Synthetic dataset | 30 s |
| 7 | Architecture | 60 s |
| 8 | Training | 45 s |
| 9 | Empirical R–D trace | 75 s |
| 10 | β has two roles | 60 s |
| 11 | Revisiting aggregate posterior | 60 s |
| 12 | Spectral alignment | 75 s |
| 13 | Co-alignment at sweet spot | 60 s |
| 14 | Co-alignment cont. (eigenvectors) | 45 s |
| 15 | Reconstruction sanity check | 30 s |
| 16 | Takeaways + close | 65 s |

---

## Slide 1 — Title (10 s)

> "Hi everyone, I'm Berkay. Today's talk: **a rate–distortion view of learned node sampling on graphs.**"

Click forward.

---

## Slide 2 — Motivation (60 s)

**Hook line:** *"Can a VAE rediscover classical sampling theory?"*

- **Beat 1 (20 s) — the classical answer.**
  > "Graph signal processing has a clean classical result: if your signal is $K$-bandlimited — only $K$ Fourier coefficients — you only need to observe it at a handful of cleverly chosen nodes to recover it everywhere. Anis–Gadde–Ortega's recipe says: pick the rows of $U_K$ with the largest **leverage scores** — i.e., the nodes where the bandlimited eigenvectors carry the most energy."

- **Beat 2 (25 s) — the question.**
  > "The question I'll ask today is: can a VAE, which knows *nothing* about $U_K$, leverage scores, or sampling theory, learn this rule on its own from data?"
  > *[brief pause — let it land]*
  > "Spoiler: yes. At moderate β, the model rediscovers leverage-score sampling almost exactly."

- **Beat 3 (15 s) — the twist.**
  > "But there's a surprise on the way: the rate–distortion trace, swept over β, is **non-monotone**. Most of the middle of the talk is explaining why."

**Transition:** *"Let me first set up the formal connection between β-VAEs and rate-distortion."*

---

## Slide 3 — β-VAE ≡ Rate–Distortion Lagrangian (75 s)

This is one of three heavy theory slides — slow down here.

- **Beat 1 (25 s) — read the equation.**
  > "This is the β-VAE objective. Two terms: a reconstruction MSE — that's the **distortion** $\mathcal{D}$ — and a per-node KL — that's the **rate** $\mathcal{R}$. The Lagrange multiplier β trades them off. This is exactly the variational rate-distortion formulation of Alemi et al., 2018, just dressed up as a VAE."

- **Beat 2 (25 s) — the $p_v$ weighting.**
  > "One twist specific to our setup: each per-node KL — $\mathrm{KL}_v$ — is weighted by $p_v$, the selection score from TopK pooling. The interpretation is **spike-and-slab**: each node has a Bernoulli gate; with probability $p_v$ the model encodes a posterior at $v$, otherwise the prior. So nodes the model drops contribute zero rate. The $p_v$-weighted sum is the **expected description cost** under that stochastic gate."

- **Beat 3 (25 s) — what β does.**
  > "Sweeping β traces the **achievable** rate-distortion region for our model class — each β picks one point, and the family of points lies on a convex hull with slope $-1/\beta$. This isn't the Shannon $R(D)$ envelope — that would be the infimum over all encoders and decoders — but it's the proxy we can actually plot."

**Transition:** *"There's a useful decomposition of the rate term we'll need for the surprise story."*

---

## Slide 4 — Aggregate-posterior decomposition (75 s)

- **Beat 1 (30 s) — state the identity.**
  > "Hoffman–Johnson's 'ELBO surgery' shows the rate $\mathcal{R}$ splits cleanly into two non-negative pieces. **First**: $I_q(X;Z)$, the **genuine mutual information** between input and latent — the actual number of bits about $x_0$ that flow through the bottleneck. **Second**: the KL between the **aggregate posterior** $\bar q$ — the average of all per-sample posteriors — and the prior. That second piece is pure waste: bits we spent making the bottleneck the wrong shape, with no information transmitted."

- **Beat 2 (25 s) — why we care.**
  > "Why does this matter? Because the rate $\mathcal{R}$ being high can mean two completely different things. Either we're transmitting lots of useful information — $I_q$ large. Or we're just running $\bar q$ far from the prior — pure misalignment. We'll see in a few slides that these two parts are separately observable, and they tell very different stories."

- **Beat 3 (20 s) — IB connection.**
  > "This is the same machinery as Tishby's Information Bottleneck. There you have a relevance variable $Y$ and maximize $I(Z;Y) - \beta I(X;Z)$. In a VAE, reconstruction plays the role of relevance. The β is the same Lagrange multiplier."

**Transition:** *"That's the VAE side. Now let me cover the classical sampling theory we'll compare against."*

---

## Slide 5 — Graph signal sampling theory (75 s)

- **Beat 1 (20 s) — setup.**
  > "Graph $G$ with $N$ nodes. Decompose the Laplacian to get $N$ orthonormal eigenvectors $u_1, \ldots, u_N$. A **$K$-bandlimited signal** lives in the span of just the first $K$ of them — stack those into a matrix $U_K \in \mathbb{R}^{N \times K}$, and we write $x_0 = U_K \alpha$ with $\alpha$ a $K$-dimensional coefficient vector."

- **Beat 2 (30 s) — the theorem.**
  > "Anis–Gadde–Ortega: if you observe $x_0$ at a subset $S$ of nodes with $|S| \geq K$, and you call $U_K|_S$ the submatrix of $U_K$ with rows restricted to $S$, then $x_0$ is **uniquely recoverable** if and only if $\sigma_{\min}$ of $U_K|_S$ is positive. **What does $\sigma_{\min}$ mean here?** It's the smallest singular value — equivalent to asking 'does the linear system have a unique solution?'. The bigger it is, the more robust the recovery is to noise."

- **Beat 3 (15 s) — leverage scores.**
  > "The standard greedy heuristic for picking $S$ is **leverage scores**: $\ell_v$ is the diagonal of $U_K U_K^\top$ — i.e., how much energy the top-$K$ eigenvectors have at node $v$. Picking top-$N'$ by leverage is a great approximation of the $\sigma_{\min}$-optimal set."

- **Beat 4 (10 s) — bridge.**
  > "TopK pooling with continuous scores $p \in [0,1]$ is *exactly* a soft relaxation of 'pick a subset $S$.' So the question becomes: **does the learned $p$ converge to $\ell$?**"

**Transition:** *"Time for the experiment. Here's the data."*

---

## Slide 6 — Synthetic Dataset (30 s)

> "Fixed PyGSP sensor graph — 100 nodes scattered in $[0,1]^2$ with 8-nearest-neighbor edges. $K=15$-bandlimited Gaussian signals — $x_0 = U_K \alpha$ with $\alpha$ standard normal. Standard 2000 / 500 / 500 split."

[Point at figure]: *"These are what the signals look like on the graph — colored heatmap of $x_0$ at each node."*

**Transition:** *"Here's the model."*

---

## Slide 7 — Architecture (60 s)

[Walk the figure left-to-right, then bottom up.]

- **Beat 1 (15 s) — encoder, top half.**
  > "Two GCN layers on the **full** graph, then **TopK pool** — that produces the soft scores $p_v$ — then one more GCN on the **pooled** subgraph."

- **Beat 2 (15 s) — densification.**
  > "Important detail: the induced subgraph after pooling is often disconnected. So we densify via $(I+A)^p$ — at $p{=}1$ this just adds self-loops + the original edges; higher $p$ gives multi-hop receptive fields. This is what lets the post-pool GCN actually do useful work."

- **Beat 3 (15 s) — bottleneck.**
  > "At each retained node $v \in V'$, the encoder outputs mean $\mu_v$ and variance $\sigma_v^2$ — a Gaussian factor per node."

- **Beat 4 (15 s) — decoder.**
  > "The decoder **scatters** $z$ back to the full $N$ nodes, **zero-filling** at unselected positions. Then two GCNs plus an MLP head reconstruct $x_0$. Critically: **no skip connections**. All information must flow through the bottleneck — otherwise the KL would collapse to zero and the R-D trade-off would vanish."

**Transition:** *"Training is standard."*

---

## Slide 8 — Training a β-VAE (45 s)

> "Adam, cosine learning-rate decay, 1000 epochs. The critical detail is **linear β-annealing**: we ramp β from 0 to its target over the first 50 epochs. Without that, a large β on epoch 0 instantly collapses the posterior before the model has learned to reconstruct anything."

[Walk the 4-panel diagnostic at β=10⁻¹]:
- *"Top-left: the annealing schedule — clean linear ramp."*
- *"Top-right: reconstruction loss plateaus by ~epoch 400."*
- *"Bottom-left: rate decays to near-zero past warmup."*
- *"Bottom-right: gradient norm tames once cosine LR decay engages."*

> "All four panels look healthy. Training converges cleanly."

**Transition:** *"Now the main result — and the surprise."*

---

## Slide 9 — Empirical R–D Trace (75 s)

This is the climax of the talk. Slow down and let the audience see the trace.

- **Beat 1 (15 s) — orient the plot.**
  > "X-axis is rate $\mathcal{R}$, y-axis is distortion $\mathcal{D}$. Each point is one trained model, annotated with its β. We swept 12 values from $10^{-5}$ up to $10$."

- **Beat 2 (35 s) — walk the trace.**
  > "Start far to the right: at β=$10^{-5}$ the rate is enormous, around 28 nats per node. As β grows, rate drops sharply and distortion drops too — through $10^{-3}$, $10^{-2}$, and down to about $\beta=10^{-1}$ where distortion bottoms out around 0.044."
  >
  > *[pause]*
  >
  > "But look what happens past $\beta=1$: distortion climbs back up — 0.07, 0.11, 0.12. The trace **bends back on itself**. It's non-monotone."

- **Beat 3 (25 s) — resolve the tension.**
  > "The Shannon $R(D)$ curve — the true theoretical optimum — is provably monotonically decreasing and convex. So either we're seeing something contradictory with Shannon, or what we plotted isn't actually $R(D)$. It isn't: what we have is the **β-parametric trace** through achievable points. Shannon's $R(D)$ is the *lower envelope* of those points. The trace can bend, and ours does."

**Transition:** *"So β must be doing something more than just trading rate for distortion."*

---

## Slide 10 — β has two distinct roles (60 s)

- **Beat 1 (20 s) — plot reading.**
  > "Now plot rate and distortion **separately** as functions of β. Left panel: $\mathcal{R}(\beta)$ is cleanly **monotone** — bigger β, smaller rate. As expected. Right panel: $\mathcal{D}(\beta)$ is **U-shaped** — improves, hits a floor, then crashes."

- **Beat 2 (25 s) — Higgins–Burgess.**
  > "Higgins–Burgess put this clearly: β is doing **two jobs at once**. **Job one**: it narrows the information bottleneck — fewer bits get through. That's the monotone effect. **Job two**: it pulls the aggregate posterior $\bar q$ toward the prior — purely a shape-matching effect, no information about $x_0$. Only the first of those helps distortion monotonically."

- **Beat 3 (15 s) — reframe.**
  > "So we need to look inside $\mathcal{R}$ and see how much is useful information versus how much is shape matching."

**Transition:** *"Hoffman–Johnson decomposition, with empirics this time."*

---

## Slide 11 — Revisiting aggregate-posterior decomposition (60 s)

- **Beat 1 (30 s) — plot reading.**
  > "X-axis: β. **Blue curve**: $\mathrm{KL}(\bar q \| p)$ — the prior-mismatch piece from Hoffman–Johnson. **Orange curve**: MMD$^2$ between $\bar q$ and a standard Gaussian — same direction, just a non-parametric estimator."

- **Beat 2 (20 s) — what it tells us.**
  > "At small β — say $10^{-3}$ — $\mathrm{KL}(\bar q \| p)$ is **huge**, nearly 7 nats. Most of the 'rate' the model is paying at small β is *wasted* on running $\bar q$ far from the prior. By $\beta=10^{-1}$, $\mathrm{KL}(\bar q \| p)$ drops to about 0.4. Now almost all of $\mathcal{R}$ is genuine $I_q(X;Z)$ — useful information."

- **Beat 3 (10 s) — punchline.**
  > "This is *why* distortion improves in that moderate-β window: the model is reorganizing its rate budget away from prior misalignment and toward actual signal information."

**Transition:** *"And here's where the classical sampling theory ties in."*

---

## Slide 12 — Spectral alignment (75 s)

- **Beat 1 (15 s) — headline.**
  > "Here's the punchline of the whole talk: **rate pressure pushes the encoder onto the Anis–Gadde–Ortega optimum**. Two pieces of evidence in these two panels."

- **Beat 2 (25 s) — left panel.**
  > "Left panel measures how closely the learned scores $\bar p$ rank the nodes the same way the classical leverage scores $\ell$ do. **Spearman** rank correlation in purple, **Jaccard** overlap of the top-20 sets in green. Both climb from near-zero at $\beta=10^{-5}$ to a peak around $\beta=1$, then crash at posterior collapse."

- **Beat 3 (25 s) — right panel.**
  > "Right panel: $\sigma_{\min}$ of $U_K|_S$ for the **learned** selection set — i.e., is the learned $S$ even a *valid* uniqueness set under the classical theorem? Same shape: low at the rate-rich extreme, climbs through the moderate-β range, crashes at collapse. So not only does the learned set rank nodes correctly, it also remains classically recoverable."

- **Beat 4 (10 s) — synthesis.**
  > "Both panels say the same thing: rate pressure forces efficiency, and being efficient on this signal class means converging on the classical $\sigma_{\min}$-optimal set."

**Transition:** *"Let me zoom in on what this looks like spatially, at the sweet spot $\beta=10^{-1}$."*

---

## Slide 13 — Spectral co-alignment at the sweet spot (60 s)

- **Beat 1 (25 s) — spatial panels.**
  > "Left and right panels: **blue circles** are retention frequencies — how often the model picks each node — and the **orange shading** is the classical leverage score. They strongly co-locate. Spearman correlation here is 0.78 — within statistical noise of the asymptotic value."

- **Beat 2 (25 s) — middle panel.**
  > "Middle panel asks: how is the rate distributed *across the 15 frequency modes*? Each bar is the total $\bar p$-weighted energy on eigenvector $k$. The dashed line is the uniform reference: if the model selected nodes at random, every eigenvector would get the same mass. Instead, the **higher-frequency modes** — indices 9 through 15 — get disproportionately more. That's where the signal energy actually lives given $K=15$ bandwidth."

- **Beat 3 (10 s).**
  > "The model is **allocating rate to the modes that matter** — without ever being told what those modes are."

**Transition:** *"And one more visualization."*

---

## Slide 14 — Spectral co-alignment, cont. (eigenvector overlay) (45 s)

> "This is the eigenvector overlay. The colored field underneath is the top-$K$ eigenvectors of the Laplacian; the foreground markers are the learned selection. **At the R-D sweet spot, the selected nodes sit on the high-magnitude regions of those eigenvectors.** So the learned $\bar p$ doesn't just track leverage as a scalar summary — it tracks the entire bandlimited subspace $\mathrm{span}(U_K)$."

**Transition:** *"Sanity check: does reconstruction actually work?"*

---

## Slide 15 — Reconstruction at a sweet-spot (30 s)

> "At $\beta=10^{-1}$, the reconstruction $\hat x_0$ visually matches $x_0$ almost perfectly. We're using only **20 retained nodes out of 100** — a 5× reduction — and the model recovers the full signal."
>
> "For contrast: at $\beta=1$, the same plot would show mean-only outputs. Posterior collapse."

**Transition:** *"To summarize."*

---

## Slide 16 — Takeaways (65 s)

> "Three things to walk away with."

- **Beat 1 (20 s).**
  > "**Classical sampling theory falls out of a VAE.** We didn't tell the model anything about leverage scores or $\sigma_{\min}$. It discovered them. At moderate β, $\bar p \approx \ell$. That's a non-trivial finding — the model is optimizing a completely different objective."

- **Beat 2 (20 s).**
  > "**The R-D trace is non-monotone, but Shannon isn't violated.** β does two jobs at once: it narrows the bottleneck *and* pulls $\bar q$ onto the prior. Hoffman-Johnson decomposition cleanly separates 'useful rate' from 'prior mismatch.'"

- **Beat 3 (20 s).**
  > "**Distortion and spectral alignment co-improve**, because both are governed by the same quantity: $\sigma_{\min}(U_K|_S)$. That's literally the same number Anis-Gadde-Ortega's classical recipe maximizes. It's simultaneously a recoverability criterion — good distortion — and an efficiency criterion — good rate."

**Close (5 s):**
> "Thanks. Happy to take questions."

---

## Anticipated Q&A

| Question | One-line answer |
|---|---|
| **How is this different from PCA?** | PCA finds the $K$-best linear subspace in feature space. We find the $K$-best subset of nodes — preserving graph locality — and the decoder is non-linear via GCN message-passing. |
| **Why use a VAE rather than just solving $\sigma_{\min}$ maximization directly?** | (1) Classical $\sigma_{\min}$-optimal sampling is NP-hard; existing methods are greedy. (2) Classical is worst-case over the $K$-bandlimited class; the VAE adapts to the **data distribution**, which can be a much smaller submanifold. |
| **What if $K > N'$?** | No sampling set works — the bottleneck is too small for the signal class. We chose $K{=}15 < N'{=}20$ so the recoverability condition is satisfiable. Ablating on this ratio is planned future work. |
| **How long did training take?** | ~90 minutes on one RTX 3090 for the full 12-β sweep. |
| **Why is $\mathcal{R}_\text{MI}$ sometimes negative in your CSV?** | The MI estimator fits a diagonal Gaussian to $\bar q$ — it's a biased estimator, and the bias can dominate when $\bar q$ has structure outside the Gaussian fit. Negative values are an artifact, not a real negative MI. |
| **Is the non-monotone trace specific to your model?** | The non-monotone trace is expected for any β-VAE per Higgins–Burgess. What's specific to us is the *spectral alignment* story — that the same $\sigma_{\min}$ quantity governs both efficient rate and minimum distortion on graph signals. |
| **Why no skip connections?** | If we added skips, the decoder could reconstruct from the encoder features directly, the KL would collapse to zero for free, and the R-D trade-off would disappear. |
| **Why $\sigma$-score in TopK pool and not the PyG default?** | Default `tanh` gives scores in $[-1,1]$. Our spike-and-slab interpretation requires scores in $[0,1]$ (Bernoulli probabilities), so we switched to sigmoid. |
| **What about non-bandlimited signals?** | Future work — heat-diffused signals where bandlimitedness is approximate, and other classes where the manifold structure isn't a linear subspace of eigenvectors. |

---

## Pacing safety nets

- **If running long after slide 8:** skip slide 14 (eigenvector overlay) — its message overlaps with slide 13.
- **If running short:** expand slide 16 with future-work bullets (heat-diffused signals, ablations on $K$ / $N'$ / $p$, Gumbel-TopK for differentiable discrete selection).
- **Time hard-limit at slide 11:** if you're past 10 minutes and still on slide 11, jump directly to slide 12, then 16. Skip 13–15.

---

## Final delivery tips

- **Don't read bullets verbatim.** The bullets are anchors; the text above gives you the connective tissue.
- **Three pauses to plan**: after slide 2 ("Spoiler: yes"), after slide 9 ("the trace bends back on itself"), and after slide 12 ("rate pressure forces efficiency"). Each one is a "moment" for the audience.
- **Pointing protocol**: for figure slides, name the panel before describing it ("Left panel measures..."). Don't gesture vaguely.
- **Math on slide 3 and 4**: do *not* read the full equation aloud. Point at $\mathcal{D}$, say "distortion"; point at $\mathcal{R}$, say "rate." The equation is for the audience to glance at, not to listen to.
