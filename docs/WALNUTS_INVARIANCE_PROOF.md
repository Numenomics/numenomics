# Exact $\pi$-Invariance and Detailed Balance Proof for Multinomial WALNUTS-NUTS

This document proves detailed balance for the dynamical step and invariance for the position chain in exact real arithmetic. The deterministic selector is also covered by the Lean development in `Numenomics/pudding`. Section 3 gives a separate argument for the randomized extension.

---

## 1. Setup and Definitions

Let $\Omega \subseteq \mathbb{R}^d$ be an open support set equipped with a target probability density $\pi_q(q) = Z_q^{-1} \exp(-U(q))$, where $U \in C^2(\Omega; \mathbb{R})$ is the potential energy ($U(q) = -\log \tilde{\pi}(q)$) and $Z_q = \int_\Omega e^{-U(q)}\,\mathrm{d}q \in (0, \infty)$.

Let $M \in \mathbb{R}^{d \times d}$ be a fixed, symmetric positive-definite mass matrix (`LowRankDiagMetric`, frozen prior to production draw 0):
$$M^{-1} = D^{1/2}\!\left(I_d + \sum_{m=0}^{r-1} (\lambda_m - 1)\,u_m u_m^\top\right)\!D^{1/2}, \qquad M^{1/2} = D^{-1/2}\!\left(I_d + \sum_{m=0}^{r-1} (\lambda_m^{-1/2} - 1)\,u_m u_m^\top\right),$$
where $D = \operatorname{diag}(d_1, \dots, d_d)$ has $d_i > 0$, $\{u_m\}_{m=0}^{r-1}$ are orthonormal in $\mathbb{R}^d$, and $\lambda_m \in [0.05, 20.0]$. Because $(M^{1/2})^\top M^{-1} M^{1/2} = I_d$, drawing $z \sim \mathcal{N}(0, I_d)$ and setting $p = M^{1/2} z$ yields exact $p \sim \mathcal{N}(0, M)$ with kinetic energy $K(p) = \frac{1}{2} p^\top M^{-1} p = \frac{1}{2}\|z\|_2^2$.

Define the phase space $\mathcal{Z} := \Omega \times \mathbb{R}^d$, the separable Hamiltonian
$$H(q, p) := U(q) + K(p),$$
the canonical Gibbs probability measure
$$\pi(\mathrm{d}q, \mathrm{d}p) := Z^{-1} \exp(-H(q, p))\,\mathrm{d}q\,\mathrm{d}p = \pi_q(\mathrm{d}q) \otimes \mathcal{N}(\mathrm{d}p; 0, M),$$
and the canonical symplectic 2-form $\omega := \sum_{i=1}^d \mathrm{d}q_i \wedge \mathrm{d}p_i$ with Liouville volume form $\mu = \frac{1}{d!}\omega^{\wedge d} = \mathrm{d}q\,\mathrm{d}p$.

### Definition 1.1 (Momentum-Flip Involution)
Define $R : \mathcal{Z} \to \mathcal{Z}$ by
$$R(q, p) := (q, -p).$$
Clearly $R^2 = \mathrm{id}_{\mathcal{Z}}$, $|\det DR| = 1$, $K(-p) = K(p)$, and therefore $H \circ R = H$ and $\pi \circ R = \pi$.

### Definition 1.2 (Elementary and Dyadic Leapfrog Flows)
For any signed step size $\delta \in \mathbb{R} \setminus \{0\}$, the velocity-Verlet leapfrog map $\Phi_\delta : \mathcal{U}_\delta \to \mathcal{Z}$ is the composition $\Phi_\delta = A_{\delta/2} \circ B_\delta \circ A_{\delta/2}$ of three volume-preserving shears:
$$A_{\delta/2}(q, p) = \bigl(q,\, p - \tfrac{\delta}{2}\nabla U(q)\bigr), \qquad B_\delta(q, p) = \bigl(q + \delta M^{-1} p,\, p\bigr),$$
on the open domain $\mathcal{U}_\delta := \{(q, p) \in \mathcal{Z} : q + \delta M^{-1}(p - \frac{\delta}{2}\nabla U(q)) \in \Omega\}$.

Fix a macro-step size $h \in \mathbb{R} \setminus \{0\}$ (`h = dir * eps` with `dir` $\in \{-1, +1\}$ and `eps > 0`), a local Hamiltonian error tolerance $\delta_H > 0$ (`walnuts_delta_h`), and a maximum dyadic halving depth $k_{\max} \in \{0, 1, \dots, 10\}$ (`walnuts_max_halvings.min(10)`). For each $k \in \{0, 1, \dots, k_{\max}\}$, define the $2^k$-substep dyadic leapfrog map
$$\Phi_{h, k} := \underbrace{\Phi_{h / 2^k} \circ \cdots \circ \Phi_{h / 2^k}}_{2^k \text{ times}}$$
on its open domain $\mathcal{U}_{h, k} \subseteq \mathcal{Z}$ of starting states for which every intermediate substep $m \in \{1, \dots, 2^k\}$ remains in $\mathcal{U}_{h/2^k}$ with finite state, gradient, and Hamiltonian.

By elementary properties of velocity-Verlet, for every $k \ge 0$ and every $z \in \mathcal{U}_{h, k}$:
1. $\Phi_{h, k}$ is a $C^1$ symplectomorphism onto $\Phi_{h, k}(\mathcal{U}_{h, k}) = \mathcal{U}_{-h, k}$ with $|\det D\Phi_{h, k}(z)| = 1$.
2. Exact time-reversibility holds identically for all intermediate substeps:
   $$R \circ \Phi_{h, k} \circ R = \Phi_{-h, k} = \Phi_{h, k}^{-1}, \qquad \mathcal{U}_{-h, k} = R(\mathcal{U}_{h, k}).$$

### Definition 1.3 (Deterministic WALNUTS Level Selector, Symmetric Domain, and Integrator Map)
For each $k \in \{0, 1, \dots, k_{\max}\}$, define the level-$k$ acceptance predicate $P_{h, k}(z)$ on $\mathcal{Z}$ by
$$P_{h, k}(z) :\Longleftrightarrow z \in \mathcal{U}_{h, k} \;\land\; |H(\Phi_{h, k}(z)) - H(z)| \le \delta_H,$$
and the fallback predicate at $k = k_{\max}$ by
$$P^{\mathrm{fb}}_{h, k}(z) :\Longleftrightarrow \begin{cases} P_{h, k}(z) & \text{if } 0 \le k < k_{\max}, \\ z \in \mathcal{U}_{h, k_{\max}} & \text{if } k = k_{\max}. \end{cases}$$

Define the **forward level selector** $k^*(z; h) \in \{0, 1, \dots, k_{\max}\} \cup \{\infty\}$ as the smallest $k \in \{0, \dots, k_{\max}\}$ satisfying $P^{\mathrm{fb}}_{h, k}(z)$ (and $\infty$ if none exists, corresponding to `WalnutsStepOutcome::Divergent`):
$$k^*(z; h) := \min \bigl(\{k \in \{0, \dots, k_{\max}\} : P^{\mathrm{fb}}_{h, k}(z)\} \cup \{\infty\}\bigr).$$
(Equivalently, $k^*(z; h) = k$ iff $P_{h, j}(z)$ is false for all $0 \le j < k$, and $P^{\mathrm{fb}}_{h, k}(z)$ is true.)

Define the **symmetric WALNUTS domain** $D_h \subseteq \mathcal{Z}$ by
$$D_h := \Bigl\{z \in \mathcal{Z} : k := k^*(z; h) < \infty \;\land\; \forall j \in \{0, \dots, k-1\},\; \neg P_{h, j}\bigl(R(\Phi_{h, k}(z))\bigr)\Bigr\},$$
and the **WALNUTS macro-step map** $\Psi_h : D_h \to \mathcal{Z}$ by
$$\Psi_h(z) := \Phi_{h, k^*(z; h)}(z).$$

Notice how each branch of `walnuts_leapfrog_step` corresponds directly to $D_h$:
- $k^*(z; h) = \infty$: returns `WalnutsStepOutcome::Divergent` ($z \notin D_h$).
- $k^*(z; h) = k < \infty$ and $\exists j \in \{0, \dots, k-1\}$ with $P_{h, j}(R(\Phi_{h, k}(z)))$: returns `WalnutsStepOutcome::ReversibilityRejected` ($z \notin D_h$).
- $z \in D_h$: returns `WalnutsStepOutcome::Accepted` with state $\Psi_h(z) = \Phi_{h, k}(z)$ and level `halvings = k`.

Partition $D_h = \bigsqcup_{k=0}^{k_{\max}} D_{h, k}$ into disjoint level strata $D_{h, k} := \{z \in D_h : k^*(z; h) = k\}$.

---

## 2. Core Lemmas

### Lemma 1 (Piecewise Symplecticity and Lebesgue Volume Preservation a.e. on $D_h$)
Assume $U \in C^2(\Omega)$ and that for each $k \in \{0, \dots, k_{\max}\}$, the threshold hypersurface
$$\Sigma_{h, k} := \bigl\{z \in \mathcal{U}_{h, k} : |H(\Phi_{h, k}(z)) - H(z)| = \delta_H\bigr\}$$
has $2d$-dimensional Lebesgue measure zero ($\mu(\Sigma_{h, k}) = 0$, which holds generically for real-analytic or Morse-regular $U$ since $\delta_H > 0$ is a regular value of $z \mapsto |H(\Phi_{h, k}(z)) - H(z)|$ outside the measure-zero critical set). Then:
1. For each $k \in \{0, \dots, k_{\max}\}$, the interior $\operatorname{int}(D_{h, k})$ is open, $\mu(D_{h, k} \setminus \operatorname{int}(D_{h, k})) = 0$, and on $\operatorname{int}(D_{h, k})$ the map $\Psi_h$ coincides with the $C^1$ symplectomorphism $\Phi_{h, k}$.
2. $\Psi_h$ is symplectic on the full-measure open subset $\widetilde{D}_h := \bigsqcup_{k=0}^{k_{\max}} \operatorname{int}(D_{h, k}) \subseteq D_h$, and preserves Lebesgue measure on $D_h$: for every Borel set $A \subseteq D_h$,
   $$\mu(\Psi_h(A)) = \mu(A).$$

**Proof.**
Fix $k \in \{0, \dots, k_{\max}\}$. Because $\Phi_{h, j}$, $R$, and $H$ are continuous on the open sets $\mathcal{U}_{h, j}$, each strict-inequality set
$$\{z \in \mathcal{U}_{h, j} : |H(\Phi_{h, j}(z)) - H(z)| < \delta_H\} \quad\text{and}\quad \{z \in \mathcal{U}_{h, j} : |H(\Phi_{h, j}(z)) - H(z)| > \delta_H\}$$
is open, and the boundary of $\{z : P_{h, j}(z)\}$ inside $\mathcal{U}_{h, j}$ is contained in $\Sigma_{h, j}$. Similarly, for the backward check at level $j < k$, the boundary of $\{z \in \mathcal{U}_{h, k} : P_{h, j}(R(\Phi_{h, k}(z)))\}$ is contained in $\Phi_{h, k}^{-1}(R(\Sigma_{h, j}))$, which has measure zero because $\Phi_{h, k}$ and $R$ are $C^1$ diffeomorphisms with unit Jacobian determinant. Also $\partial \mathcal{U}_{h, j}$ has measure zero whenever $\partial\Omega$ has measure zero (and is empty when $\Omega = \mathbb{R}^d$, as on unconstrained parameter spaces).

Hence $D_{h, k} \setminus \operatorname{int}(D_{h, k})$ is contained in a finite union of measure-zero sets, so $\mu(D_{h, k} \setminus \operatorname{int}(D_{h, k})) = 0$. On $\operatorname{int}(D_{h, k})$, $k^*(\cdot; h) \equiv k$ is locally constant, so $\Psi_h|_{\operatorname{int}(D_{h, k})} = \Phi_{h, k}|_{\operatorname{int}(D_{h, k})}$ is a $C^1$ symplectomorphism with $|\det D\Psi_h(z)| = |\det D\Phi_{h, k}(z)| = 1$.

Finally, by Lemma 2 below, $\Psi_h$ is injective on $D_h$ (its inverse is $\Psi_{-h}$ on $D_{-h}$), so the images $\{\Psi_h(D_{h, k})\}_{k=0}^{k_{\max}}$ are pairwise disjoint. For any Borel set $A \subseteq D_h$,
$$\mu(\Psi_h(A)) = \sum_{k=0}^{k_{\max}} \mu\bigl(\Phi_{h, k}(A \cap \operatorname{int}(D_{h, k}))\bigr) = \sum_{k=0}^{k_{\max}} \int_{A \cap \operatorname{int}(D_{h, k})} |\det D\Phi_{h, k}(z)|\,\mathrm{d}\mu(z) = \mu(A). \qquad \square$$

---

### Lemma 2 (Exact Involution, Level Preservation, and Domain Closure)
For every signed macro-step $h \in \mathbb{R} \setminus \{0\}$ (both $h > 0$ and $h < 0$) and every $z \in \mathcal{Z}$:
1. **(Sign-Flip Identity of Predicates)** For all $j \in \{0, \dots, k_{\max}\}$ and all $w \in \mathcal{Z}$,
   $$P_{-h, j}(w) \iff P_{h, j}(R(w)), \qquad P^{\mathrm{fb}}_{-h, j}(w) \iff P^{\mathrm{fb}}_{h, j}(R(w)).$$
2. **(Exact Level Preservation & Domain Closure)**
   $$z \in D_h \iff \Psi_h(z) \in D_{-h} \iff R(\Psi_h(z)) \in D_h,$$
   and whenever $z \in D_h$ with $k = k^*(z; h)$ and $z' = \Psi_h(z)$:
   $$k^*(z'; -h) = k^*(R(z'); h) = k.$$
3. **(Exact Inverse and Involution)** For every $z \in D_h$,
   $$\Psi_{-h}(\Psi_h(z)) = z \qquad\text{and}\qquad (R \circ \Psi_h \circ R)(\Psi_h(z)) = z,$$
   equivalently $R \circ \Psi_h \circ R = \Psi_{-h} = \Psi_h^{-1}$ as bijections $D_h \leftrightarrow D_{-h}$ (and $R \circ \Psi_h : D_h \to R(D_{-h}) = D_h$ is an exact involution: $(R \circ \Psi_h)^2 = \mathrm{id}_{D_h}$).

**Proof.**
**Part 1.** By Definition 1.2, $\Phi_{-h, j} = R \circ \Phi_{h, j} \circ R$ and $\mathcal{U}_{-h, j} = R(\mathcal{U}_{h, j})$. Hence $w \in \mathcal{U}_{-h, j} \iff R(w) \in \mathcal{U}_{h, j}$. Moreover, since $H \circ R = H$,
$$\bigl|H(\Phi_{-h, j}(w)) - H(w)\bigr| = \bigl|H(R(\Phi_{h, j}(R(w)))) - H(R(w))\bigr| = \bigl|H(\Phi_{h, j}(R(w))) - H(R(w))\bigr|.$$
Therefore $P_{-h, j}(w) \iff P_{h, j}(R(w))$ and $P^{\mathrm{fb}}_{-h, j}(w) \iff P^{\mathrm{fb}}_{h, j}(R(w))$ identically for every $j \in \{0, \dots, k_{\max}\}$.

**Parts 2 & 3.** Let $z \in D_h$ with $k = k^*(z; h) \in \{0, \dots, k_{\max}\}$ and $z' := \Psi_h(z) = \Phi_{h, k}(z)$. We check all three regimes of $k$ explicitly:

- **Case $k = 0$:**
  Because $z \in D_{h, 0}$, we have $z \in \mathcal{U}_{h, 0}$ and $|H(z') - H(z)| \le \delta_H$. By exact time-reversibility of $\Phi_{h, 0}$, $R(z') \in \mathcal{U}_{h, 0}$ with $\Phi_{h, 0}(R(z')) = R(z)$ (every half-step momentum and endpoint is finite up to sign), and
  $$|H(\Phi_{h, 0}(R(z'))) - H(R(z'))| = |H(R(z)) - H(R(z'))| = |H(z) - H(z')| = |H(z') - H(z)| \le \delta_H.$$
  Hence $P_{h, 0}(R(z'))$ holds, so $k^*(R(z'); h) = 0$. The backward check set $\{0, \dots, k-1\} = \emptyset$ is vacuously satisfied, so $R(z') \in D_{h, 0}$ and $\Psi_h(R(z')) = \Phi_{h, 0}(R(z')) = R(z)$.

- **Case $1 \le k < k_{\max}$:**
  Because $z \in D_{h, k}$, we have:
  (a) $\neg P_{h, j}(z)$ for all $0 \le j < k$;
  (b) $z \in \mathcal{U}_{h, k}$ and $|H(z') - H(z)| \le \delta_H$;
  (c) $\neg P_{h, j}(R(z'))$ for all $0 \le j < k$ (enforced by the backward check loop `for j in 0..k`).
  Now evaluate the selector at $R(z')$ with step $+h$:
  - By (c), $P_{h, j}(R(z'))$ is false for all $0 \le j < k$.
  - At level $k$, by time-reversibility of $\Phi_{h, k}$, $R(z') \in \mathcal{U}_{h, k}$ with $\Phi_{h, k}(R(z')) = R(z)$ (all $2^k$ intermediate states of $\Phi_{h, k}(R(z'))$ are $R$ applied to the finite intermediate states of $\Phi_{h, k}(z)$ in reverse order), and $|H(R(z)) - H(R(z'))| = |H(z') - H(z)| \le \delta_H$, so $P_{h, k}(R(z'))$ is true.
  - Thus $k^*(R(z'); h) = k$.
  - The backward check from $R(\Phi_{h, k}(R(z'))) = R(R(z)) = z$ tests $\neg P_{h, j}(z)$ for all $0 \le j < k$, which holds by (a).
  Hence $R(z') \in D_{h, k}$ and $\Psi_h(R(z')) = \Phi_{h, k}(R(z')) = R(z)$.

- **Case $k = k_{\max}$ (including the fallback $|H(z') - H(z)| > \delta_H$):**
  Because $z \in D_{h, k_{\max}}$, we have:
  (a) $\neg P_{h, j}(z)$ for all $0 \le j < k_{\max}$;
  (b) $z \in \mathcal{U}_{h, k_{\max}}$ with finite $H(z)$ and $H(z')$ (whether $|H(z') - H(z)| \le \delta_H$ or $> \delta_H$);
  (c) $\neg P_{h, j}(R(z'))$ for all $0 \le j < k_{\max}$ (enforced by `for j in 0..k`).
  At $R(z')$ with step $+h$:
  - By (c), $P_{h, j}(R(z'))$ is false for all $0 \le j < k_{\max}$.
  - At $k = k_{\max}$, by time-reversibility of $\Phi_{h, k_{\max}}$, $R(z') \in \mathcal{U}_{h, k_{\max}}$ with $\Phi_{h, k_{\max}}(R(z')) = R(z)$ and finite Hamiltonian $H(R(z)) = H(z)$, so $P^{\mathrm{fb}}_{h, k_{\max}}(R(z'))$ holds unconditionally at $k = k_{\max}$ (whether $|H(z') - H(z)| \le \delta_H$ or $> \delta_H$).
  - Thus $k^*(R(z'); h) = k_{\max}$.
  - The backward check from $R(\Phi_{h, k_{\max}}(R(z'))) = z$ tests $\neg P_{h, j}(z)$ for all $0 \le j < k_{\max}$, which holds by (a).
  Hence $R(z') \in D_{h, k_{\max}}$ and $\Psi_h(R(z')) = R(z)$.

In all three cases, $z \in D_h \implies R(z') \in D_h$ with $k^*(R(z'); h) = k$ and $\Psi_h(R(z')) = R(z)$. By Part 1, replacing $(R(z'), +h)$ with $(z', -h)$ leaves every predicate $P$ and $P^{\mathrm{fb}}$ identical, and in the backward check $R(\Phi_{-h, k}(z')) = R(z)$, so:
$$R(z') \in D_h \iff z' \in D_{-h}, \qquad k^*(z'; -h) = k^*(R(z'); h) = k,$$
and
$$\Psi_{-h}(\Psi_h(z)) = \Phi_{-h, k}(z') = R\bigl(\Phi_{h, k}(R(z'))\bigr) = R(R(z)) = z.$$
Applying the same argument with $-h$ in place of $h$ proves the reverse implication $z' \in D_{-h} \implies z = \Psi_{-h}(z') \in D_h$. $\square$

### Remark 2.1 (Exact-Real Scope vs. IEEE-754 Binary64 Floating-Point Behavior)
Lemma 1, Lemma 2, and Theorem 1 are proved in **exact real arithmetic** (matching the standard theoretical scope of symplectic HMC and NUTS invariance proofs). In IEEE-754 binary64 arithmetic, one symmetry remains exact while two distinct finite-precision effects can break exact edge-level reversibility:
1. **Sign-flip symmetry on nonzero finite states:** In IEEE-754 binary64 round-to-nearest-even arithmetic, negation flips only the sign bit and addition/multiplication are odd-symmetric on nonzero finite operands (`(-a) + (-b) == -(a + b)`, `(-a) * b == -(a * b)`). Consequently, away from signed-zero edge cases (`+0.0` vs. `-0.0`, where IEEE-754 addition can flip zero's sign bit while preserving numeric value `0.0`), `leapfrog_step_in_place` satisfies $\hat{\Phi}_{-h, j}(q, p) = R(\hat{\Phi}_{h, j}(q, -p))$ up to zero-sign bits, so the backward check at $(q', -p')$ with step $+h$ evaluates the matching floating-point arithmetic predicates as the reverse tree call at $(q', p')$ with step $-h$.
2. **Threshold boundary shell ($k = 0$ and $k \ge 1$):** In exact real arithmetic, $|H(\Phi_{h, 0}(R(\Phi_{h, 0}(z)))) - H(R(\Phi_{h, 0}(z)))| = |H(\Phi_{h, 0}(z)) - H(z)|$ identically, so $k = 0$ never requires a backward check. In binary64, roundoff perturbs $\hat{\Phi}_{h, 0}(R(\hat{\Phi}_{h, 0}(z)))$ from $R(z)$ by $O(\varepsilon_{\mathrm{mach}}\|z\|)$ ($\varepsilon_{\mathrm{mach}} = 2^{-53} \approx 1.11 \times 10^{-16}$), which can cause a forward/reverse level mismatch inside an $O(\varepsilon_{\mathrm{mach}})$-thick shell around $\Sigma_{h, k}$.
3. **Open support-boundary rounding failures away from the energy threshold:** Even at $k = 0$ with zero energy error ($|H(z') - H(z)| = 0$), non-invertibility of floating-point addition can carry a state strictly inside an open support $\Omega$ to a state whose reverse step rounds onto $\partial\Omega$ and diverges. For example, on a uniform target on $\Omega = (0, 1)$ with $M = I$ and $h = 1$, starting at $(q, p) = (2^{-60}, 0.5)$ advances to $\hat{q}' = \mathrm{fl}(2^{-60} + 0.5) = 0.5 \in (0, 1)$ at level $k = 0$ with zero energy error, whereas the reverse step computes $\mathrm{fl}(0.5 - 0.5) = 0.0 \notin (0, 1)$ and returns `Divergent`. This support-boundary rounding asymmetry is inherent to floating-point leapfrog on open domains (affecting plain fixed-step HMC/NUTS identically to WALNUTS) and is outside the exact-real scope of Lemma 2 and Theorem 1.

---

## 3. Theorem 1: Exact Detailed Balance and $\pi$-Invariance of Multinomial WALNUTS-NUTS

### Randomized level selection

Freeze the metric, step size, depth limit, energy guards and selector before production. Assume independent ideal random draws and exact real arithmetic. Section 1.3 and Lemmas 1–2 describe the deterministic option (`walnuts_randomized = false`) and `walnuts_step_probe`. With WALNUTS enabled, the default production selector is the following randomized extension.

Write $K=k_{\max}$, $e_j(z,h)=|H(\Phi_{h,j}(z))-H(z)|$ and set $e_j=\infty$ when the trial leaves its domain. For each tested $j<K$, draw a fresh uniform and stop with probability
$$a_j(z,h)=\frac{1}{1+(e_j(z,h)/\delta_H)^6}.$$
At $K$ take any finite trial and fail otherwise. Thus the probability of realizing a particular finite edge labelled $k$ is
$$P_h(k\mid z)=a_k(z,h)\prod_{j<k}(1-a_j(z,h)).$$
A failed coarse trial contributes a continuation factor of one. A failed fallback terminates this doubling. The same holds for any selected edge violating the symmetric energy guard.

Suppose $z'=\Phi_{h,k}(z)$. By Definition 1.2 the reverse trial at level $k$ is finite and has the same absolute error. Its acceptance factor cancels even at the fallback. The log ratio for this realized edge is
$$\Delta\Lambda=\log\frac{P_{-h}(k\mid z')}{P_h(k\mid z)}
=\sum_{j<k}\left[\log(1-a_j(z',-h))-\log(1-a_j(z,h))\right].$$
Only the reverse coarse trials are needed. At $k=0$ the sum is empty and a single gradient suffices. A zero reverse continuation gives $\Delta\Lambda=-\infty$. The edge still contributes to the momentum, turning and energy checks. Every candidate reached through it has zero weight. For the deterministic option the surviving edges have probability one both ways by Lemma 2.

### Theorem 1

The dynamical step after momentum refreshment is reversible for the Gibbs measure $\pi$. Consequently, refreshing the momentum, taking that step and retaining only position leaves $\pi_q$ invariant.

**Step 1. Re-rooting a labelled block**

Fix an ordered block $B$ of phase points with one dyadic level label per edge, including the direction implied by the order. Treat repeated points as distinct indices. Let $F_B(i)$ be the product of the probabilities of realizing its labelled edges **oriented away from index $i$**. For a candidate $i$, define
$$w_B(i)=e^{-H(z_i)}F_B(i),\qquad W_B(A)=\sum_{i\in A}w_B(i).$$
For an actual start $s$ the product $F_B(s)$ is positive. Re-rooting at $i$ reverses precisely the edges on the path from $s$ to $i$. Therefore
$$\Lambda_i=\sum_{s\leadsto i}\Delta\Lambda=\log(F_B(i)/F_B(s)),\qquad
\exp(H(z_s)-H(z_i)+\Lambda_i)=w_B(i)/w_B(s).$$
The product telescopes one edge at a time. Extending the block multiplies all old weights by the same probability for the new edges. Hence ratios within an old block are unchanged. This argument also covers zero candidate weights without dividing by them.

`nuts_transition` starts both endpoint corrections at zero. Each doubling and each recursive half starts at the corresponding endpoint's correction. `build_tree` adds the edge correction to that value and carries both endpoints through each merge. Induction on the two halves gives multinomial selection with probabilities $w_B(i)/W_B(A)$ within a positive-weight subtree $A$. An all-zero subtree is never selected. The main tree always contains the start and has positive weight. `macro_alpha` only affects adaptation.

**Step 2. Symmetric merge gate**

A singleton is valid when its energy is finite. A dyadic block is valid if both halves are valid, the bridge edge satisfies $|H(z_{i+1})-H(z_i)|\le\Delta_{\max}$, the block energy diameter is at most $\Delta_{\max}$, and the generalized U-turn checks pass. These checks use the ordered block and its dyadic partition. For each tested interval $[l,r]$ the sum $\rho=\sum_{i=l}^r p_i$ must satisfy $\rho^\top M^{-1}p_l\ge0$ and $\rho^\top M^{-1}p_r\ge0$. The intervals are the whole block and, for halves of size at least two, each half extended by the nearest point of the other half.

Let $B=T\cup S$ join two adjacent blocks of size $2^d$. The proposal gate $G$ requires valid halves, the bridge edge and the merged energy diameter. The final U-turn check for $B$ governs further expansion **after** the proposal. These predicates are identical for either starting half. For a fixed start index the $d+1$ direction bits forming this alignment are uniquely determined and cost $2^{-(d+1)}$. Generating all its labels costs the additional factor $F_B(s)$. Earlier progressive selections have no effect on expansion from the endpoints.

**Step 3. Pairwise flux at a specified doubling**

Sum over alignments and labels. A given pair of phase points can occur in many of them. For one alignment, let $s\in T$ and $i\in S$, with $W_T=W_B(T)$ and $W_S=W_B(S)$. Let $Q(B)$ be the conditional probability of no later accepted replacement after the merge. It is one if the tree stops here. Otherwise the two constructions have identical endpoint states, partitions, turn checks and relative weights. Subsequent directions and level draws therefore give the same $Q(B)$ from either start. This remains true when an outer expansion fails.

On $G$ with both masses positive the joint flux density from $s$ to $i$ through this merge is
$$
2^{-(d+1)}\mathbf 1_G\, Q(B)\,
\underbrace{e^{-H(z_s)} F_B(s)}_{w_B(s)}
\min(1,W_S/W_T)\,\frac{w_B(i)}{W_S}
=
2^{-(d+1)}\mathbf 1_G\, Q(B)\,
\frac{\min(W_T,W_S)}{W_T W_S} w_B(s)w_B(i).
$$
This is symmetric. If the candidate or its half has zero mass the forward flux is zero, and generating the same labelled edges from that candidate also has probability zero. No reverse simulation of an impossible edge is required.

For fixed labels the change of variables from $z_s$ to $z_i$ is a composition of fixed-level volume-preserving maps (Definition 1.2). Integrating the flux identity and summing over all labelled alignments and possible last accepted doublings proves detailed balance. Remaining self-transitions are symmetric automatically.

**Step 4. Position marginal**

Detailed balance implies $\pi K_{\rm dyn}=\pi$. Independent Gaussian momentum refreshment preserves $\pi=\pi_q\otimes\mathcal N(0,M)$, so projection onto positions after the composed step preserves $\pi_q$. $\square$

## 4. Implementation checks

| Property | Implementation in `crates/numenomics-algo/src/nuts.rs` |
|---|---|
| Fixed-level volume preservation and inverse | `leapfrog_step_in_place` and `dyadic_trial` with opposite signed step sizes |
| Forward choices and coarse reverse probabilities | `walnuts_leapfrog_step` and `log_continue` evaluate the log continuation without subtracting nearly equal probabilities |
| Root-relative path weights | `start_log_path`, `log_path_minus` and `log_path_plus` in `build_tree` and `nuts_transition` |
| Symmetric gates | `step_delta_h.abs()`, subtree and merged energy diameters, `check_merged_no_u_turn` |
| Progressive selection | `choose_second` uses normalized subtree mass, `accept_prob` uses the new-to-main mass ratio capped at one |
| Failure diagnostics | `ReversibilityRejected` invalidates the subtree and increments `n_walnuts_reversibility_rejects`. Only numerical or energy-limit failures set `divergent` and increment `n_divergent` in production. |
| Finite arithmetic | Remark 2.1 applies. Floating-point acceptance probabilities and uniform draws have finite resolution, so the exact-real argument does not imply bitwise reversibility. |

## 5. References

1. **Betancourt, M. (2017).** *A Conceptual Introduction to Hamiltonian Monte Carlo.* arXiv:1701.02434.
2. **Bou-Rabee, N., Carpenter, B., Kleppe, T. S., & Liu, S. (2026).** [The Within-Orbit Adaptive Leapfrog No-U-Turn Sampler](https://jmlr.org/papers/v27/25-1452.html). JMLR 27(113), 1–64. The smooth sixth-power selector here extends the threshold rule.
3. **Durmus, A., Gruffaz, S., Kailas, M., Saksman, E., & Vihola, M. (2023).** *On the convergence of dynamic implementations of Hamiltonian Monte Carlo and the No U-Turn Sampler.* arXiv:2307.03460.
4. **Hoffman, M. D., & Gelman, A. (2014).** *The No-U-Turn Sampler: Adaptively Setting Path Lengths in Hamiltonian Monte Carlo.* JMLR 15, 1593–1623.
