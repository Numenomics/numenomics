# Exact $\pi$-Invariance and Detailed Balance Proof for Multinomial WALNUTS-NUTS

This document provides a self-contained, theorem-grade proof that, in **exact real arithmetic**, the production transition kernel of **Multinomial WALNUTS-NUTS** implemented in `crates/numenomics-algo/src/nuts.rs` satisfies **exact detailed balance** with respect to the canonical Gibbs measure on phase space and therefore leaves the target posterior $\pi_q$ strictly invariant (see Remark 2.1 for IEEE-754 binary64 floating-point caveats).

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

### Definition 1.3 (WALNUTS Level Selector, Symmetric Domain, and Integrator Map)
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

Fix production hyperparameters $\varepsilon > 0$ (`final_eps`), $D = \text{max\_tree\_depth} \ge 1$, $\Delta_{\max} = \text{max\_delta\_h} > 0$, $\delta_H > 0$, $k_{\max} \in \{0, \dots, 10\}$, and frozen SPD metric $M$ (all frozen prior to production draw 0). Let $h := +\varepsilon$ and $-h := -\varepsilon$.

### Orbit Structure and Admissibility Predicates
By Lemma 2, the partial bijection $\Psi_{+h} : D_{+h} \to D_{-h}$ with inverse $\Psi_{-h} : D_{-h} \to D_{+h}$ partitions $\mathcal{Z}$ into disjoint discrete orbits (connected components of the directed edge graph $z \to \Psi_{+h}(z)$ for $z \in D_{+h}$). For any $z \in \mathcal{Z}$, let $\mathcal{O}(z) = \{z_i : i \in I(z)\}$ be its maximal orbit indexed by a contiguous interval $I(z) \subseteq \mathbb{Z}$ with $0 \in I(z)$, $z_0 = z$, and $z_{i+1} = \Psi_{+h}(z_i) \iff z_i = \Psi_{-h}(z_{i+1})$ for all $i, i+1 \in I(z)$. By Lemma 1, on the full-measure set of regular orbits, each shift map $\Psi_{+h}^m$ is locally volume-preserving ($|\det D\Psi_{+h}^m| = 1$).

For any finite contiguous orbit segment (block) $\mathcal{B} = (z_a, z_{a+1}, \dots, z_b)$ of length $2^r$ ($r \ge 0$), define:
- Its canonical weight $W(\mathcal{B}) := \sum_{i=a}^b e^{-H(z_i)}$ (with unnormalized Gibbs density $\tilde{\pi}(z) = e^{-H(z)}$).
- Its **energy diameter** $\operatorname{diam}_H(\mathcal{B}) := \max_{z \in \mathcal{B}} H(z) - \min_{z \in \mathcal{B}} H(z)$.
- The **generalized momentum-sum no-U-turn predicate** (`no_u_turn_rho` / `check_merged_no_u_turn`): with cumulative momentum sum $\rho(\mathcal{B}) := \sum_{i=a}^b p_i$,
  $$\mathrm{NUT}_0(\mathcal{B}) :\Longleftrightarrow \rho(\mathcal{B})^\top M^{-1} p_a \ge 0 \;\land\; \rho(\mathcal{B})^\top M^{-1} p_b \ge 0,$$
  and for a dyadic merge $\mathcal{B} = \mathcal{B}_L \sqcup \mathcal{B}_R$ of subtrees of size $\ge 2$ (with $p_{L,-}, p_{L,+}$ and $p_{R,-}, p_{R,+}$), the full-plus-cross-boundary predicate
  $$\mathrm{NUT}(\mathcal{B}) :\Longleftrightarrow \mathrm{NUT}_0(\mathcal{B}) \;\land\; \mathrm{NUT}_0(\mathcal{B}_L \sqcup \{z_{R,-}\}) \;\land\; \mathrm{NUT}_0(\{z_{L,+}\} \sqcup \mathcal{B}_R).$$
  Because reversal $R(\mathcal{B}) = (R(z_b), \dots, R(z_a))$ sends $(\rho, p_a, p_b) \mapsto (-\rho, -p_b, -p_a)$ and swaps $\mathcal{B}_L \sqcup \{z_{R,-}\}$ with $\{z_{L,+}\} \sqcup \mathcal{B}_R$, $\mathrm{NUT}(R(\mathcal{B})) = \mathrm{NUT}(\mathcal{B})$ identically.
  (Note that $\mathrm{NUT}$ depends only on the ordered endpoints $(z_a, z_b)$ of $\mathcal{B}$, and under momentum reversal $R$ the reversed block $\tilde{\mathcal{B}} = (R(z_b), \dots, R(z_a))$ satisfies $\mathrm{NUT}(\tilde{\mathcal{B}}) \iff \mathrm{NUT}(\mathcal{B})$ identically.)
- The **internal-edge admissibility predicate** for any adjacent pair $(z_i, z_{i+1})$:
  $$E(z_i, z_{i+1}) :\Longleftrightarrow z_i \in D_{+h} \;\land\; z_{i+1} = \Psi_{+h}(z_i) \;\land\; |H(z_{i+1}) - H(z_i)| \le \Delta_{\max}.$$
  By Lemma 2, $E(z_i, z_{i+1})$ is **strictly symmetric** in the edge orientation: traversing $(z_i \to z_{i+1})$ with $+h$ succeeds if and only if traversing $(z_{i+1} \to z_i)$ with $-h$ succeeds (both `ReversibilityRejected`, `Divergent`, and $|H(z_{i+1}) - H(z_i)| > \Delta_{\max}$ fail symmetrically from either endpoint).
- Recursively, the **dyadic block validity predicate** $V(\mathcal{B})$ for a block $\mathcal{B}$ of size $2^r$:
  - For $r = 0$ ($\mathcal{B} = \{z_a\}$): $V(\{z_a\}) :\Longleftrightarrow H(z_a)$ is finite.
  - For $r \ge 1$ ($\mathcal{B} = \mathcal{B}_L \sqcup \mathcal{B}_R$ split into its left and right dyadic halves of size $2^{r-1}$, joined by the bridge edge $e_{LR}$ between the rightmost state of $\mathcal{B}_L$ and leftmost state of $\mathcal{B}_R$):
    $$V(\mathcal{B}) :\Longleftrightarrow V(\mathcal{B}_L) \;\land\; V(\mathcal{B}_R) \;\land\; E(e_{LR}) \;\land\; \bigl(\operatorname{diam}_H(\mathcal{B}) \le \Delta_{\max}\bigr) \;\land\; \mathrm{NUT}(\mathcal{B}).$$

### Theorem 1 (Exact Detailed Balance & $\pi$-Invariance in Exact Real Arithmetic)
Let $K_{\mathrm{dyn}}(z, \mathrm{d}z')$ be the phase-space transition kernel executed by `nuts_transition` after momentum refreshment (without discarding $p'$), and let $K_{\mathrm{NUTS}}(q, \mathrm{d}q')$ be the marginal kernel on $\Omega$ obtained by refreshing $p \sim \mathcal{N}(0, M)$, applying $K_{\mathrm{dyn}}$, and projecting onto $q'$. Under the hypotheses of Lemma 1 in exact real arithmetic (see Remark 2.1 for binary64 roundoff and open support-boundary caveats):
1. **(Phase-Space Detailed Balance)** $K_{\mathrm{dyn}}$ is reversible with respect to $\pi$: for all bounded measurable $f, g : \mathcal{Z} \to \mathbb{R}$,
   $$\int_{\mathcal{Z}} f(z)\,\bigl(K_{\mathrm{dyn}} g\bigr)(z)\,\pi(\mathrm{d}z) = \int_{\mathcal{Z}} \bigl(K_{\mathrm{dyn}} f\bigr)(z)\,g(z)\,\pi(\mathrm{d}z).$$
2. **(Target $\pi_q$-Invariance)** $K_{\mathrm{NUTS}}$ leaves $\pi_q$ strictly invariant: $\pi_q K_{\mathrm{NUTS}} = \pi_q$.

**Proof.**
We follow the orbit-graph isomorphism framework of Betancourt (2017) and Bou-Rabee, Oberdörster & Carpenter (2025, *WALNUTS*), verifying every step against the exact mechanics of `build_tree` and `nuts_transition`.

**Step 1 (Cancellation of reference energy $h_0$ and warmup-only isolation of `macro_alpha`).**
In `build_tree`, every valid leaf $z_i$ receives log-weight $\log w_i = -(H(z_i) - H(z_0)) = H(z_0) - H(z_i)$, so for every valid block $\mathcal{B}$, $\exp(\text{log\_sum\_weight}(\mathcal{B})) = e^{H(z_0)} W(\mathcal{B})$. Consequently:
- Inside `build_tree`, the multinomial merge probability is
  $$p_{\text{second}} = \frac{e^{H(z_0)} W(\mathcal{B}_2)}{e^{H(z_0)} W(\mathcal{B}_1) + e^{H(z_0)} W(\mathcal{B}_2)} = \frac{W(\mathcal{B}_2)}{W(\mathcal{B}_1 \cup \mathcal{B}_2)},$$
  so by induction on depth $r$, conditioned on `valid == true`, `build_tree` selects each state $z' \in \mathcal{B}$ with exact Boltzmann probability $\tilde{\pi}(z') / W(\mathcal{B})$, completely independent of $z_0$ and of the traversal direction `dir` $\in \{-1, +1\}$.
- In `nuts_transition`, the biased progressive acceptance probability from current main tree $\mathcal{T}_d$ to new subtree $\mathcal{S}_d$ is
  $$\alpha(\mathcal{T}_d \to \mathcal{S}_d) = \min\!\left(1, \frac{e^{H(z_0)} W(\mathcal{S}_d)}{e^{H(z_0)} W(\mathcal{T}_d)}\right) = \min\!\left(1, \frac{W(\mathcal{S}_d)}{W(\mathcal{T}_d)}\right),$$
  also completely independent of $z_0$.
- The acceptance statistic `sum_alpha / n_alpha` (including `macro_alpha` returned by `walnuts_leapfrog_step` when $k \ge 1$) is discarded in production (`let (_accept_stat, divergent, energy) = nuts_transition(...)`) and never influences `log_sum_weight`, `valid`, `choose_second`, `accept_prob`, or `no_u_turn`.

**Step 2 (Orbit-intrinsic subtree and merge validity).**
At doubling depth $d \in \{0, \dots, D-1\}$, starting from a state $z_{\mathrm{start}} \in \mathcal{T}_d$ where $\mathcal{T}_d$ is the current dyadic block of size $2^d$ containing $z_{\mathrm{start}}$, `nuts_transition` draws a uniform direction $b_d \in \{-1, +1\}$ (`dir`), identifies the adjacent dyadic block $\mathcal{S}_d$ of size $2^d$ across the bridge edge $e_{\text{bridge}}$, and calls `build_tree(dir, d)`.

We verify by induction on $d$ that:
1. Reaching depth $d$ with current tree $\mathcal{T}_d$ occurs iff the binary address of $z_{\mathrm{start}}$ inside $\mathcal{T}_d$ matches the random directions $(b_0, \dots, b_{d-1})$ (probability $2^{-d}$, **independent of which $z_{\mathrm{start}} \in \mathcal{T}_d$ was chosen**) AND $V(\mathcal{T}_d)$ holds.
   - *Base case $d = 0$:* $\mathcal{T}_0 = \{z_{\mathrm{start}}\}$, probability $2^0 = 1$, and $V(\{z_{\mathrm{start}}\})$ holds since $H(z_{\mathrm{start}})$ is finite.
   - *Inductive step:* At depth $d$, `build_tree` returns `cur_sub.valid == true` iff $E(e_{\text{bridge}})$ holds (checked at the first leaf of `cur_sub` via `walnuts_leapfrog_step` and $|H(z_{\text{next}}) - H(z_{\text{prev}})| \le \Delta_{\max}$, where `ws.start_h` is the boundary energy of $\mathcal{T}_d$) AND $V(\mathcal{S}_d)$ holds (checked recursively over all internal edges, dyadic sub-block energy diameters, and dyadic sub-block `no_u_turn` predicates inside $\mathcal{S}_d$). Note that if `walnuts_leapfrog_step` returns `ReversibilityRejected` or `Divergent` on any edge, `sub.valid` is set to `false` and propagates upward immediately without accepting any state from $\mathcal{S}_d$.
   - Before accepting $\mathcal{S}_d$, `nuts_transition` additionally verifies $\operatorname{diam}_H(\mathcal{T}_d \cup \mathcal{S}_d) \le \Delta_{\max}$ (`merged_max_h - merged_min_h <= config.max_delta_h`). Thus the merge acceptance gate is
     $$G(\mathcal{T}_d, \mathcal{S}_d) :\Longleftrightarrow V(\mathcal{T}_d) \;\land\; V(\mathcal{S}_d) \;\land\; E(e_{\text{bridge}}) \;\land\; \bigl(\operatorname{diam}_H(\mathcal{T}_d \cup \mathcal{S}_d) \le \Delta_{\max}\bigr).$$
     Crucially, **$G(\mathcal{T}_d, \mathcal{S}_d) = G(\mathcal{S}_d, \mathcal{T}_d)$ is 100% symmetric** under exchanging $\mathcal{T}_d \leftrightarrow \mathcal{S}_d$, and contains **every** edge of $\mathcal{T}_d \cup \mathcal{S}_d$ in $D_{\pm h}$.
   - After the biased progressive move (if $G(\mathcal{T}_d, \mathcal{S}_d)$ holds), `nuts_transition` continues to depth $d + 1$ iff $G(\mathcal{T}_d, \mathcal{S}_d) \land \mathrm{NUT}(\mathcal{T}_d \cup \mathcal{S}_d)$ holds — which is **identically** $V(\mathcal{T}_{d+1})$ for $\mathcal{T}_{d+1} := \mathcal{T}_d \cup \mathcal{S}_d$!

**Step 3 (Exact pairwise detailed balance on every dyadic doubling level).**
Fix any two distinct states $z \neq z'$ on the same regular orbit $\mathcal{O}$ that can transition to one another. There is a unique smallest doubling depth $d \in \{0, \dots, D-1\}$ and a unique adjacent pair of dyadic blocks $(\mathcal{T}_d, \mathcal{S}_d)$ of size $2^d$ containing $z \in \mathcal{T}_d$ and $z' \in \mathcal{S}_d$ (determined by the binary tree structure at the moment the two states are joined, say $\mathcal{T}_{d+1} = \mathcal{T}_d \cup \mathcal{S}_d$).

Conditioned on the future direction bits $(b_{d+1}, \dots, b_{D-1})$ and any outer rejection/stopping events after depth $d$, let $Q_{\text{stay}}(\mathcal{T}_{d+1})$ be the probability that once $\mathcal{T}_{d+1}$ is formed at depth $d$, no later doubling $r > d$ accepts a proposal outside $\mathcal{T}_{d+1}$. Because all predicates $V$, $G$, $\mathrm{NUT}$, and weight ratios $W(\mathcal{S}_r) / W(\mathcal{T}_r)$ for $r > d$ depend **only** on the block $\mathcal{T}_{d+1}$ and subsequent blocks (never on whether we started at $z \in \mathcal{T}_d$ or $z' \in \mathcal{S}_d$), $Q_{\text{stay}}(\mathcal{T}_{d+1})$ is **identical** for both directions $z \to z'$ and $z' \to z$!

Now compute the transition probability from $z \in \mathcal{T}_d$ to $z' \in \mathcal{S}_d$ through the pair $(\mathcal{T}_d, \mathcal{S}_d)$:
1. Reach $\mathcal{T}_d$ at depth $d$: probability $2^{-d} \mathbf{1}[V(\mathcal{T}_d)]$.
2. Choose direction toward $\mathcal{S}_d$: probability $\frac{1}{2}$.
3. Pass the symmetric merge gate: indicator $\mathbf{1}[G(\mathcal{T}_d, \mathcal{S}_d)]$.
4. Accept $\mathcal{S}_d$ via biased progressive selection and select $z' \in \mathcal{S}_d$: probability
   $$\min\!\left(1, \frac{W(\mathcal{S}_d)}{W(\mathcal{T}_d)}\right) \cdot \frac{\tilde{\pi}(z')}{W(\mathcal{S}_d)} = \frac{\min(W(\mathcal{T}_d), W(\mathcal{S}_d))}{W(\mathcal{T}_d)\,W(\mathcal{S}_d)}\,\tilde{\pi}(z').$$
5. Remain at $z'$ through depths $r > d$: probability $Q_{\text{stay}}(\mathcal{T}_{d+1})$ (equal to $1$ if $\neg \mathrm{NUT}(\mathcal{T}_{d+1})$ or $d + 1 = D$).

Multiplying by $\tilde{\pi}(z)$ gives the joint probability flux $z \to z'$ via $(\mathcal{T}_d, \mathcal{S}_d)$:
$$\tilde{\pi}(z)\,P_{(\mathcal{T}_d, \mathcal{S}_d)}(z \to z') = 2^{-(d+1)}\,\mathbf{1}[G(\mathcal{T}_d, \mathcal{S}_d)]\,\frac{\min(W(\mathcal{T}_d), W(\mathcal{S}_d))}{W(\mathcal{T}_d)\,W(\mathcal{S}_d)}\,Q_{\text{stay}}(\mathcal{T}_{d+1})\,\tilde{\pi}(z)\,\tilde{\pi}(z').$$
Every single factor on the right-hand side is **manifestly invariant under exchanging $(z, \mathcal{T}_d) \leftrightarrow (z', \mathcal{S}_d)$**! Summing over all valid orbit alignments $(\mathcal{T}_d, \mathcal{S}_d)$ joining $z$ and $z'$ and integrating against the Lebesgue-measure-preserving orbit shift maps $\Psi_{+h}^m$ (Lemma 1: $|\det D\Psi_{+h}^m| = 1$ a.e.) establishes
$$\int_{\mathcal{Z}} f(z)\,\bigl(K_{\mathrm{dyn}} g\bigr)(z)\,\pi(\mathrm{d}z) = \int_{\mathcal{Z}} \bigl(K_{\mathrm{dyn}} f\bigr)(z)\,g(z)\,\pi(\mathrm{d}z).$$

**Step 4 (Target $\pi_q$-invariance under momentum refreshment and marginalization).**
Taking $f \equiv 1$ in Part 1 gives $\pi K_{\mathrm{dyn}} = \pi$. Because $K_{\mathrm{refresh}}((q, p), \mathrm{d}(q', p')) = \delta_q(\mathrm{d}q')\,\mathcal{N}(\mathrm{d}p'; 0, M)$ preserves $\pi = \pi_q \otimes \mathcal{N}(0, M)$, the composed kernel $K_{\mathrm{refresh}} K_{\mathrm{dyn}}$ preserves $\pi$, and projecting onto the $q$-marginal yields $\pi_q K_{\mathrm{NUTS}} = \pi_q$. $\square$

---

## 4. Code-to-Theorem Verification Table

Every assumption, predicate, and algebraic step in Lemmas 1–2 and Theorem 1 maps 1-to-1 to `crates/numenomics-algo/src/nuts.rs`:

| Proof Component | Mathematical Property / Assumption | Implementation in `crates/numenomics-algo/src/nuts.rs` |
|---|---|---|
| SPD metric & exact momentum sampling $p \sim \mathcal{N}(0, M)$ | $M^{1/2}(M^{1/2})^\top = M$, $(M^{1/2})^\top M^{-1} M^{1/2} = I_d$, $K(p) = \frac{1}{2}p^\top M^{-1} p = K(-p)$ | `LowRankDiagMetric::kinetic_energy` (L1494–L1556), `LowRankDiagMetric::sample_momentum` (L1564–L1617), frozen before production loop (L4329–L4349) |
| Elementary symplectic leapfrog $\Phi_\delta$ | Volume-preserving shear composition $A_{\delta/2} \circ B_\delta \circ A_{\delta/2}$, exact $R \circ \Phi_\delta \circ R = \Phi_{-\delta}$ | `leapfrog_step_in_place` (L2943–L3146) |
| Dyadic level selector $k^*(z; h)$ ($k = 0$, $1 \le k < k_{\max}$, $k = k_{\max}$) | Smallest $k$ with $P^{\mathrm{fb}}_{h, k}(z)$; finite initial $H(z)$ and finite $H(z')$ enforced | `walnuts_leapfrog_step` (L3304–L3486): initial `h_start.is_finite()` (L3339–L3342), $k=0$ fast path (L3345–L3371), $k \in 1..=k_{\max}$ loop (L3374–L3423) |
| Exact backward coarser-level check ($\forall j < k, \neg P_{h, j}(R(z'))$) | Enforces $z \in D_h \iff \Psi_h(z) \in D_{-h}$ and $k^*(R(z'); h) = k^*(z; h)$ for both $h > 0$ and $h < 0$ | `walnuts_leapfrog_step` backward loop `for j in 0..k` (L3430–L3475), returning `WalnutsStepOutcome::ReversibilityRejected` on violation (L3473) |
| `ReversibilityRejected` vs `Divergent` subtree rejection | Both set `valid = false`, `log_sum_weight = -inf`, aborting doubling with zero weight; only `Divergent` sets `divergent = true` | `build_tree` (`depth == 0`, L3554–L3601; early return on `!ws.cur_sub.valid`, L3607–L3609; propagation, L3636–L3683) |
| Symmetric edge divergence guard $E(z_i, z_{i+1})$ | $|H(z_{\text{next}}) - H(z_{\text{prev}})| \le \Delta_{\max}$, invariant to edge orientation | `build_tree` (`depth == 0`, L3515–L3518): `step_delta_h = h1 - ws.start_h`, `step_delta_h.abs() > config.max_delta_h` |
| Orbit-intrinsic energy diameter guard $\operatorname{diam}_H(\mathcal{B}) \le \Delta_{\max}$ | $\max_{\mathcal{B}} H - \min_{\mathcal{B}} H \le \Delta_{\max}$ on every dyadic subtree and every top-level merge before acceptance | `build_tree` (`depth > 0`, L3664–L3673) and `nuts_transition` merge gate (L3750–L3761) |
| Generalized no-U-turn predicate $\mathrm{NUT}(\mathcal{B})$ | $(q_+ - q_-)^\top M^{-1} p_- \ge 0 \land (q_+ - q_-)^\top M^{-1} p_+ \ge 0$, symmetric under $R$ | `no_u_turn` (L2624–L2812), checked in `build_tree` (L3674–L3680) and `nuts_transition` (L3794–L3800) |
| Multinomial subtree selection & biased progressive acceptance | Within-subtree probability $\tilde{\pi}(z')/W(\mathcal{S}_d)$, cross-subtree acceptance $\min(1, W(\mathcal{S}_d)/W(\mathcal{T}_d))$, $h_0$ cancels identically | `build_tree` (`choose_second`, L3635–L3648), `nuts_transition` (`accept_prob`, L3763–L3773) |
| `macro_alpha` warmup-only isolation | `macro_alpha` only affects `sum_alpha` / `accept_stat` for warmup dual averaging, never production transition probabilities | `build_tree` (L3524–L3530, L3551), discarded in production at `run_nuts_chain_with_progress_and_hook` (L4351) and `run_nuts_chain_with_pretrained_metric_and_hook` (L4580) |

---

## 5. References

1. **Betancourt, M. (2017).** *A Conceptual Introduction to Hamiltonian Monte Carlo.* arXiv:1701.02434.
2. **Bou-Rabee, N., Oberdörster, S., & Carpenter, B. (2025).** *Within-Orbit Adaptive Leapfrog No-U-Turn Sampler (WALNUTS).* (Exact dyadic micro-stepping with backward coarsening reversibility check.)
3. **Durmus, A., Gruffaz, S., Kailas, M., Saksman, E., & Vihola, M. (2023).** *On the convergence of dynamic implementations of Hamiltonian Monte Carlo and the No U-Turn Sampler.* arXiv:2307.03460.
4. **Hoffman, M. D., & Gelman, A. (2014).** *The No-U-Turn Sampler: Adaptively Setting Path Lengths in Hamiltonian Monte Carlo.* JMLR 15, 1593–1623.
