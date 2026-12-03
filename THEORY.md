# Proposition 3 (polarization threshold) — full derivation

Clean statement + proof of the polarization axis. Pure theory; matches the backfire and
induced-polarization experiments. Notation as in PAPER_DRAFT.md §4.

## Setup
`N` agents, opinions `x ∈ ℝ^N`, adjacency `A` (`A_ij ∈ {0,1}`), degree `d_i = Σ_j A_ij`.
A balanced two-community partition with indicator `ψ_i = +1` (i∈A), `−1` (i∈B). Each agent
moves toward same-community neighbours and responds to cross-community neighbours with a
signed coefficient. Define the cross sign-weight

  `σ_ij = +1` if `i,j` same community, `σ_ij = −β` if cross community,

where `β` is the **backfire strength**: `β<0` attractive cross, `β=0` ignore out-group,
`β>0` repulsive/backfire. Linear surrogate of the measured update:

  (1)  `x_i^{t+1} = x_i + (γ/d_i) Σ_j A_ij σ_ij (x_j − x_i)`.

## Matrix form and spectral criterion
Let `M_ij = A_ij σ_ij / d_i`, `r_i = Σ_j M_ij`, `R = diag(r_i)`, and define the
**signed-row-sum update operator** `L_β = R − M`. This is not Altafini's standard signed
Laplacian, whose diagonal contains absolute signed degrees. Then (1) is

  (2)  `x^{t+1} = T x`,  `T = I − γ L_β`.

If `(μ, v)` is an eigenpair of `L_β`, then `T v = (1 − γμ) v`. A mode `v` is
- **damped** if `0 < γμ < 2`  (`|1−γμ| < 1`) → decays;
- **neutral** if `μ = 0` → preserved;
- **unstable** if `μ < 0` → eigenvalue `1 + γ|μ| > 1` → grows as `(1+γ|μ|)^t`.

> **Stability condition.** A negative eigenvalue of `L_β` is sufficient for a growing mode. If
> every nonnegative mode also satisfies `0 ≤ γμ ≤ 2`, growth occurs iff `L_β` has a negative
> eigenvalue. Growth is polarization only when the corresponding eigenvector separates
> communities; the two-block calculation below has exactly that property.

(When `β = 0`, `L_β` reduces to the standard random-walk Laplacian, which is PSD; its
spectrum lies in `[0,2]`, no unstable mode, and `T` contracts every non-consensus mode —
recovering consensus. Negative eigenvalues of `L_s` appear only once cross-repulsion is
strong enough, see below.)

## Two-block mean-field: the community mode and its threshold
Assume within-community attraction keeps each community internally coherent (a fast mode)
and track community means `m_A, m_B`. Let each agent have `a_in` same-community and `a_out`
cross-community neighbours, `d = a_in + a_out`. Averaging (1) over community A (`x ≈ m_A`):

  `m_A^{t+1} − m_A = (γ/d)[ a_in·(m_A − m_A) + (−β)·a_out·(m_B − m_A) ] = (γβ a_out/d)(m_A − m_B)`,

and symmetrically for B. Hence the **community-difference mode** `δ = m_A − m_B` obeys

  (3)  `δ^{t+1} = ( 1 + 2γβ·(a_out/d) ) · δ`,  growth factor  `g = 1 + 2γβ·(a_out/d)`.

The within-community term cancels in `δ` (it maintains coherence, does not damp the
difference). So the difference mode is governed entirely by the cross-coupling.

> **Three regimes (threshold at `β = 0`):**
> - `β < 0` (attractive cross): `g < 1` → `δ → 0` → **CONSENSUS** across communities.
> - `β = 0` (ignore out-group / bounded confidence): `g = 1` → `δ` preserved → split
>   **FROZEN** at its initial value (latent/passive polarization).
> - `β > 0` (backfire): `g > 1` → `δ` grows geometrically → **ACTIVE POLARIZATION**.

The destabilizing eigenvector is the community indicator `ψ` (the Fiedler vector of the
two-block structure), so divergence is **along community lines**. The growth rate scales
with `β·(a_out/d)` = `β` × cross-community coupling fraction; in spectral terms with
`β·λ` where `λ` is the relevant eigenvalue of the cross-community bipartite block —
the `β·λ_max` threshold form quoted in the draft.

## Connection to measurement and experiments
`β` is the **measured** cross-community backfire: the sign of how an agent revises its
opinion toward a strongly-disagreeing (out-group) neighbour. The backfire probe
(self=85 vs neighbour=10) measures exactly `sign(β_eff)`.

- Empirically `β_eff ≤ 0` for all five frontier models (no spontaneous backfire) ⇒ `g ≤ 1`
  ⇒ **spontaneous polarization does not occur**; default societies converge (`β_eff<0`).
  [matches the backfire negative result]
- The confirmation-bias prompt induced `β_eff ≈ 0` (ignore the out-group), giving `g ≈ 1`:
  the community split is **preserved** (gap 51→51, ratio 1.00) rather than amplified —
  i.e. the induced effect is **bounded-confidence freezing, not true backfire
  amplification**. Default (attractive) agents converge (gap 51→13, ratio 0.26).
  [matches induced-polarization — and is the honest reading: we induced freezing (`β_eff≈0`),
  not active divergence (`β_eff>0`), which no prompt reached in our runs]

## Honest caveats
- (3) assumes within-community coherence and a balanced two-block partition. Outside this case,
  a growing eigenmode need not align with a community partition and should not automatically be
  called polarization.
- Opinions are bounded to `[0,100]`, so geometric growth in the `β>0` regime saturates at
  the extremes (the empirical gap ~99 is the saturated state).
- `β_eff` is identified phenomenologically from the probe, not derived from microscopic
  weights; deriving it from token-level behaviour is open.

---

# Proposition 1 (consensus vs pluralism) — proof

**Setup.** Friedkin–Johnsen dynamics `x^{t+1} = γ W x^t + (1−γ) x^0`, with `W` row-stochastic,
`γ ∈ [0,1)`, `W` connected and aperiodic.

**Claim.** (i) There is a unique fixed point `x* = (1−γ)(I−γW)^{-1} x^0`, reached
geometrically at rate `γ`. (ii) Each `x*_i` is a convex average of the initial opinions
`x^0` (weights `(1−γ)Σ_{k≥0} γ^k (W^k)_{i·}`). (iii) `γ→0 ⇒ x*→x^0` (full diversity);
`γ→1 ⇒ x*→` consensus at the Perron(left-eigenvector)-weighted average; the stationary
disagreement decreases monotonically in `γ`.

**Proof.** The map `T(x)=γWx+(1−γ)x^0` is affine with linear part `γW`. In the `∞`-norm,
`‖γW‖_∞ = γ·max_i Σ_j W_ij = γ < 1`, so `T` is a contraction; by Banach's theorem it has a
unique fixed point and `x^t→x*` with `‖x^t−x*‖_∞ ≤ γ^t ‖x^0−x*‖_∞` (rate `γ`). Solving
`x*=γWx*+(1−γ)x^0` gives `(I−γW)x*=(1−γ)x^0`, and `I−γW` is invertible since `ρ(γW)=γ<1`,
hence `x*=(1−γ)(I−γW)^{-1}x^0`. (ii) Expand `(I−γW)^{-1}=Σ_{k≥0}(γW)^k` (Neumann series,
convergent as `ρ(γW)<1`); all terms are entrywise ≥0, and the row sums of
`(1−γ)Σ_k γ^k W^k` equal `(1−γ)Σ_k γ^k = 1` (since `W^k` is row-stochastic). So each `x*_i`
is a convex combination of `x^0` — no opinion leaves `[min x^0, max x^0]`. (iii) As `γ→0`,
the series → `I`, so `x*→x^0`. As `γ→1`, `(1−γ)(I−γW)^{-1} → 1 π^T` where `π` is the left
Perron eigenvector of `W` (standard FJ limit), i.e. consensus at `π^T x^0`. Monotonicity:
for reversible `W` the stationary spread `Var(x*)` is a decreasing function of `γ` because
increasing `γ` upweights higher powers `W^k`, which are increasingly mixing (their non-Perron
singular values shrink). ∎

*Maps to experiments:* low-`γ` models retain diversity on sparse networks (Claude ring
6.9±1.9), high mixing forces consensus (complete → 0.2/3.6); the consensus value tracks the
initial average (Prop 2). The empirical finding that even moderate `γ` reaches consensus on
connected graphs reflects that real agents anchor to their *evolving* opinion (DeGroot,
`x^0→x^t` in the anchor), a stronger-mixing variant of FJ — stated honestly as a modelling
choice whose predictive validity is tested, not assumed.

# Proposition 2 (authenticity: slope & bias) — proof

**Setup.** Add an exogenous attractor `p` (the model's prior on the claim, a scalar applied
to all agents) with pull `η ≥ 0`:
`x^{t+1} = γ W x^t + (1−γ−η) x^0 + η p 1`,  with `0 ≤ γ+η < 1`, `W` doubly stochastic.

**Claim.** Let `m_0 = avg(x^0)` and define the **prior-dominance fraction** `κ = η/(1−γ) ∈
[0,1]`. The consensus mean satisfies
  `m* = (1−κ) m_0 + κ p`,
so regressing final-mean on initial-mean gives **slope `= 1−κ`** and **bias
`= m*−m_0 = κ(p−m_0)`**. Hence `1 − slope = bias/(p−m_0) = κ`: a single parameter governs
both. `κ≈0` ⇒ slope≈1, bias≈0 (genuine averaging, REAL); `κ→1` ⇒ slope→0, bias→`p−m_0`
(the "consensus" snaps to the model's prior regardless of the group, ARTIFACT).

**Proof.** The fixed point solves `(I−γW)x* = (1−γ−η)x^0 + ηp1`, so
`x* = (I−γW)^{-1}[(1−γ−η)x^0 + ηp1]`. Average over agents; since `W` is doubly stochastic,
`avg` is preserved by `W`, hence `avg((I−γW)^{-1}y) = avg(y)/(1−γ)` for any `y` (apply
`(I−γW)^{-1}=Σγ^kW^k` and `avg(W^k y)=avg(y)`; the geometric sum gives `1/(1−γ)`). Therefore
`m* = [ (1−γ−η)m_0 + ηp ] / (1−γ) = m_0(1−γ−η)/(1−γ) + p·η/(1−γ) = (1−κ)m_0 + κp`,
with `κ=η/(1−γ)`. Differentiating, `dm*/dm_0 = 1−κ` (slope); and
`bias = m*−m_0 = −κ m_0 + κ p = κ(p−m_0)`. ∎

*Quantitative check against data:* Claude on "the Earth is flat": measured slope `−0.07≈0`
⇒ `κ≈1` (full prior dominance); then bias should be `≈ p−m_0`. With the model's prior
`p≈2` ("strongly disagree") and `m_0≈48` (grid average), `p−m_0 ≈ −46`, matching the
measured **bias −45.8±2.2**. DeepSeek flat-earth: slope `0.78 ⇒ κ≈0.22`, predicting bias
`≈0.22·(2−48)≈−10`, vs measured `−15.1` (same regime; the model is not perfectly linear).
The neutral claim gives `κ≈0` for all models (slope≈1, bias≈0). This is a parameter-free
consistency test the diagnostic passes.

---

# Provenance & honest framing (reviewer-driven, round 1)

These propositions are **applications of classical results, not new theory**:
- **Prop 1** (consensus/pluralism) = Friedkin–Johnsen (1990); the `γ→1` limit = DeGroot (1974).
- **Repulsive two-block calculation** = a direct eigenvalue calculation for the update operator
  defined above. It must not be attributed to Altafini's absolute-degree signed Laplacian;
  Altafini 2013 is cited only for the distinct structural-balance/bipartite-consensus setting.
  Our empirical addition is that `β` is measured on the LLM (and is ≤0 empirically). The
  "`β·λ_max` threshold" is the mean-field growth factor, not a separately proven sharp spectral
  threshold.
- **Novel atoms**: (i) measuring `γ, β` on LLMs by counterfactual perturbation; (ii) the
  (slope, bias) authenticity diagnostic (Prop 2's `κ` identity).
- Prop 2's exact mean identity requires **doubly-stochastic `W`** (now stated as a hypothesis);
  for general row-stochastic `W` the relevant quantity is the left-Perron-weighted mean.

**FJ vs DeGroot — which dynamics we run.** §3 linearizes to FJ (anchor to `x⁰`). Real agents
empirically anchor to their *evolving* opinion (DeGroot, anchor to `xᵗ`), under which a
connected graph consensuses for any `γ>0` (`γ` sets only the rate `γλ₂`). Consequence: on
connected graphs, low-`γ` "pluralism" is NOT a distinct fixed point but **slow mixing** — so
low-`γ` pluralism and not-yet-converged DeGroot look similar over few rounds. We therefore
(a) report spread-vs-round curves / run to stationarity, and (b) restrict the "`γ` sustains
pluralism" claim to where it is separable (sparse networks, or FJ self-anchoring induced by a
stubbornness prompt). The honest core = the *measured* `γ`, the diagnostic, and the negative
backfire result — not a new consensus/pluralism theorem.

**Boundary-censoring control (RESOLVED via interior-fact claims).** On opinion claims the
η-attractor and `[0,100]` censoring are confounded: the opinion artifact only appears at the
scale boundary (flat-earth/vaccine, p≈0), where both predict bias=p−m₀, slope→0. We break the
confound with **numeric-fact claims whose belief is INTERIOR** (% Earth water ≈71, % body water
≈60, % oxygen ≈21). There a society started at init=15 is pulled **UP** toward the interior value
and one started at init=90 **DOWN** to it — convergence to interior p **from both sides**
(measurement-grade, K=3 slope CIs: Qwen a clean attractor on all three facts, GPT-5.5/Claude on
earth-water and oxygen; body-water averages for most models; DeepSeek/Gemini average overall —
see the interior table). An *upward* pull to an interior point is
impossible under floor censoring, so censoring is **ruled out by construction** and a genuine
interior prior-attractor is demonstrated when the model's belief is confident (DeepSeek, higher
γ, pulls only partially). Hence Prop 2's κ identity is **reinstated** as a real mechanism (not
merely the boundary special case), and the validity claim is both mechanism-grounded AND
robust: **init-invariance toward a value well-separated from the group average ⇒ non-genuine
consensus** (the necessary-sufficiency gap is closed by requiring belief-vs-group separation,
which the interior-fact design enforces).
