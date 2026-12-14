# Centre-stratified federated Cox model: a reviewer's guide

**Branch:** `candidate/cox-stratified` (a candidate for decision M-10, not the adopted
primary clinical model). **Code:** `strata_fit_v6_meta_algo_py/cox.py`
(`stratum_derivatives`, `stratum_derivatives_handler`, `find_non_estimable_terms`) and
`methods.py` (`_run_cox_with_imputation`). Evidence and reproduction:
`evidence/g02/results/cox-stratified/COX-STRATIFIED.md` in the STRATA-FIT workspace.

This document assumes basic survival analysis (hazard, censoring), but no knowledge of
the code.

## 1. What a risk set is

The Cox model says that patient *i* with covariates x_i has hazard

    h(t | x_i) = h0(t) · exp(x_i'β)

The baseline hazard h0(t) is left unspecified. β is estimated from the **partial
likelihood**: at each time τ_j at which an event happens, we ask "given that someone had
an event now, how likely was it to be *this* patient, rather than any other patient still
under observation?". The patients still under observation at τ_j (follow-up time ≥ τ_j,
event or censoring) form the **risk set** R_j. h0(τ_j) is common to everybody in the
comparison, so it cancels:

    P(event is patient i | one event at τ_j) = exp(x_i'β) / Σ_{k ∈ R_j} exp(x_k'β)

With d_j tied events at τ_j, Breslow's approximation (used here and in the previous
implementation; R `ties = "breslow"`) uses the same denominator for all d_j of them.

## 2. How the current (unstratified) model works

The unstratified model (branch `recovery/integration`) has **one** h0(t) for all patients
of all nodes. With w_i = exp(x_i'β) and the risk-set sums

    S0_j = Σ_{i∈R_j} w_i,   S1_j = Σ_{i∈R_j} w_i x_i,   S2_j = Σ_{i∈R_j} w_i x_i x_i'

the log partial likelihood, its gradient (score) U and minus its Hessian (information) I are

    ℓ(β) = Σ_{events i} x_i'β − Σ_j d_j log S0_j
    U(β) = Σ_{events i} x_i   − Σ_j d_j S1_j / S0_j
    I(β) = Σ_j d_j [ S2_j / S0_j − (S1_j / S0_j)(S1_j / S0_j)' ]

and Newton-Raphson iterates β ← β + I(β)⁻¹ U(β).

Because one risk set contains patients of **every** node, a node cannot compute U or I
itself: they contain ratios of sums over nodes. The previous code therefore had each node
send, for every global event time τ_j, its own parts of S0_j, S1_j and S2_j
(J × (1 + p + p²) numbers per node per Newton round, J = number of distinct event times),
plus its event times and counts in a set-up round. The central step summed them and formed
the ratios.

## 3. Why different centres bias the unstratified estimate

Centres differ: referral patterns, visit schedules, outcome ascertainment, follow-up. If
centre B has twice the baseline hazard of centre A, the unstratified model still compares
a centre-B event with centre-A patients in the risk set, as if they shared a baseline.

* **Different baselines, same case mix:** the shared-baseline model is misspecified;
  hazard ratios are attenuated (non-collapsibility). Simulation B0: true β 0.5, estimate
  −11% (bias −0.057, coverage 0.84).
* **Different baselines and centre-related case mix** (e.g. high-hazard centres also treat
  older or seropositive patients): the centre effect leaks into the covariates. Simulation
  B: bias −0.198 (−40%), coverage 0.175; scenario C (all true effects zero): "significant"
  null effects in 53–72% of datasets.

(Pre-registered simulation, `evidence/g02/results/stratification/` and section 7.)

## 4. What stratification changes

The stratified model gives every stratum s (here: centre) its own baseline:

    h(t | x, s) = h0_s(t) · exp(x'β)       (β common to all strata)

Risk sets are formed **within** a stratum. A patient is only compared with patients of the
same centre. The partial likelihood is the product over strata, so

    ℓ(β) = Σ_s ℓ_s(β),   U(β) = Σ_s U_s(β),   I(β) = Σ_s I_s(β)

where ℓ_s, U_s, I_s are the formulas of section 2 applied to stratum s alone. The
baselines h0_s cancel completely; they may differ in level and shape, and even cross.

### Tiny example (hand-checkable)

One binary covariate x; two centres of three patients (`tiny_example.csv` in the evidence
folder):

| patient | centre | time | event | x |
|---|---|---|---|---|
| a1 | A | 2 | 1 | 1 |
| a2 | A | 4 | 1 | 0 |
| a3 | A | 5 | 0 | 0 |
| b1 | B | 1 | 1 | 0 |
| b2 | B | 3 | 1 | 1 |
| b3 | B | 6 | 0 | 0 |

At β = 0 every w_i = 1, so S1/S0 is the mean of x in the risk set, and S2/S0 − (S1/S0)² its
variance.

**Stratified** (each event compared within its own centre):

| event | risk set | x in risk set | x_event − mean | variance |
|---|---|---|---|---|
| a1 at 2 | a1, a2, a3 | 1, 0, 0 | 1 − 1/3 = 2/3 | 2/9 |
| a2 at 4 | a2, a3 | 0, 0 | 0 | 0 |
| b1 at 1 | b1, b2, b3 | 0, 1, 0 | 0 − 1/3 = −1/3 | 2/9 |
| b2 at 3 | b2, b3 | 1, 0 | 1 − 1/2 = 1/2 | 1/4 |

U_A = 2/3, I_A = 2/9; U_B = 1/6, I_B = 17/36. Summed: U = 5/6, I = 25/36, so the first
Newton step is β₁ = U / I = **1.2**. The exact maximum solves
2 − 2u/(u + 2) − u/(u + 1) = 0 with u = e^β, i.e. u² − 2u − 4 = 0:
**β̂ = ln(1 + √5) = 1.1743590056**. Production and R `coxph(... + strata(centre))` both
return 1.1743590056 (SE 1.2380).

**Unstratified** (one risk set over both centres): the first event (b1 at 1) is now
compared with all six patients (mean x 1/3), a1 at 2 with five (mean 2/5), and so on;
U(0) = −1/3 + 3/5 + 3/4 + 0 = 61/60, I(0) = 2/9 + 6/25 + 3/16 = 0.6497, and R gives
β̂ = 1.4388. Different comparisons give a different estimate.

## 5. Why the gradient and Hessian can be added up directly

Under stratification, ℓ, U and I are **sums over strata** (section 4). If each stratum
lies entirely on one node, the node can compute its strata's ℓ_s, U_s and I_s
completely, at the β it receives. The central step only adds:

    U(β) = Σ_nodes U^(node)(β),   I(β) = Σ_nodes I^(node)(β),   ℓ(β) = Σ_nodes ℓ^(node)(β)

and takes the same Newton step as before. This is the **exact** maximum of the pooled
stratified partial likelihood, the same number R computes from the pooled data. It is
not a meta-analysis of per-centre estimates (which fails for small centres whose own
estimate does not exist).

Inside a node, `stratum_derivatives` evaluates section 2's formulas for its stratum in
O(n p²) with cumulative sums over the time-sorted patients. Two implementation details:

* covariates are centred on the stratum mean. A shift common to the whole stratum
  multiplies every w_i by the same factor and cancels exactly from ℓ, U and I; it only
  improves floating-point accuracy (as R does);
* Σ_j d_j S2_j / S0_j is evaluated per patient as Σ_i w_i H_i x_i x_i', with
  H_i = Σ_{τ_j ≤ t_i} d_j / S0_j (the same sum, regrouped), so S2_j is never stored.

Everything else is unchanged: complete-case analysis population (`analysis_rows`),
non-estimable terms decided once from the summed information at β = 0
(`find_non_estimable_terms`), inference (SE, Wald CI, p, overall Wald test,
log-likelihood, AIC) evaluated at the returned β, statuses, and the small-node rule
(a node with ≤ 10 analysable rows is excluded and reported).

**Non-estimable under stratification.** A covariate that is constant within every
stratum (a centre characteristic such as "academic centre", or a diagnosis-year band
that a registry covers completely) varies only between strata, and between-stratum
contrasts do not enter the stratified likelihood. Its summed information is zero, so
`find_non_estimable_terms` flags it, exactly as R reports `NA`
(test case `centre_level`).

## 6. What stays local and what crosses the federation

```
  central step                                    node k (one stratum)
  ────────────                                    ─────────────────────
  β = 0  ───────── β (p numbers) ───────────────▶  impute, preprocess, complete cases
                                                    ℓ_k(β), U_k(β), I_k(β) of its stratum
         ◀──── n_k, events_k, ℓ_k, U_k, I_k ──────  (1 + 1 + 1 + p + p² numbers)
  ℓ = Σℓ_k, U = ΣU_k, I = ΣI_k
  estimability (first round only)
  β ← β + I⁻¹U    ── repeat until the step is ≤ tolerance, then one final
                     evaluation at the returned β for SE, CI, p, ℓ, AIC ──
```

```mermaid
sequenceDiagram
    participant C as Central step
    participant N as Each node (one stratum)
    C->>N: beta = 0
    N-->>C: n, events, loglik, score, information
    Note over C: small-node exclusions, n, events, estimable terms
    loop Newton-Raphson
        C->>N: beta
        N-->>C: loglik, score, information
        Note over C: sum over nodes, beta += I^-1 U
    end
    Note over C: inference at the returned beta
```

| | Unstratified (previous) | Stratified (this branch) |
|---|---|---|
| Node methods | `cox_get_unique_event_times_imputed`, `cox_compute_summed_z_imputed`, `cox_perform_iteration_imputed` | `cox_stratum_derivatives_imputed` |
| Rounds per fit | 2 set-up + (Newton steps + 1) | Newton steps + 1 |
| Sent to a node per round | β and the list of all J global event times | β |
| Node result per round | J × (1 + p + p²) risk-set sums; set-up: event times with counts, Σ event covariates | n, events, ℓ, U (p), I (p × p) |
| Never leaves the node (Cox model) | patient rows | patient rows, event times |

With p = 8 covariates: 73 × J numbers per node per round before, 75 numbers now,
whatever the number of patients or event times.

## 7. Evidence

### Numerical agreement with R (independent reference)

R 4.3.3, survival 3.5.8, `coxph(..., ties = "breslow")`; tolerances fixed before
comparing.

| Check | Result |
|---|---|
| Repository cases (`tests/reference/cox`, 10 cases + one-step case): 3 nodes vs `+ strata(node)`; 1 node vs unstratified | all pass; coefficient differences ≤ 3.1e-12, log-likelihood ≤ 8.5e-14 |
| Centre-level covariate (`centre_level`) | flagged non-estimable; R `NA` |
| Zero-event stratum, single-event stratum | equal to R; n includes the zero-event stratum |
| Non-converged fit (1 Newton step), inference at the returned β | equal to R `init = β₁, iter.max = 0` |
| Pre-registered simulation, 2 400 production fits (6 scenarios × 200, nodes = centres and nodes = pairs of centres) | all within 1e-6 of R; maximum coefficient difference 5.8e-10 |
| Centres vs nodes partitions (5 centres on 3 nodes; centre moved; centre split) | each equals R with the matching `strata()` |

### Statistical behaviour (simulation, production estimates)

Same data-generating process and seeds as the earlier pre-registered simulation; true
β = (0.5, 0); 200 replicates.

| Scenario | stratified, x1 bias (coverage) | unstratified, x1 bias (coverage) | stratified, null x2 false-positive rate |
|---|---|---|---|
| A homogeneous | −0.001 (0.950) | −0.000 (0.950) | 0.020 |
| B0 different baselines | 0.001 (0.970) | −0.057 (0.840) | 0.025 |
| B baselines + case mix | 0.002 (0.965) | −0.198 (0.175) | 0.025 |
| C as B, all effects null | 0.001 (0.965), FPR 0.035 | −0.162 (0.285), FPR 0.715 | 0.025 |
| D 8 small centres (smallest ~4 events) | −0.001 (0.960) | −0.144 (0.660) | 0.045 |
| BT as B, whole-month times (ties) | −0.013 (0.970) | −0.206 (0.140) | 0.015 |

If a node holds **two** centres with different baselines and the model stratifies by
node, part of the bias returns (scenario B: −0.050, coverage 0.90; null x2 bias 0.078).

### Privacy

* **Removed mechanism (G01-P2).** The previous per-event-time risk-set sums could be
  differenced between consecutive event times to recover one patient's covariates
  exactly. No per-time values leave a node any more, and event times are no longer sent
  by the Cox model. The message size is the same for any number of event times
  (`test_node_message_has_no_per_event_time_statistics`).
* **Residual disclosure (not formal privacy).** A node computes (ℓ, U, I) at any β it is
  sent, as often as asked. On Vantage6, a user who can create tasks can call the node
  method directly. For a stratum with **one** event, ℓ(0) = −log(m) reveals the number at
  risk m, and m further evaluations at β = h, 2h, ... give power sums from which every
  at-risk patient's covariate **relative to the patient with the event** is recovered
  (strict xfail `test_repeated_stratum_evaluations_do_not_reveal_individual_covariates`,
  recovered to 3e-11 with 7 evaluations). With m = 2 a single honest evaluation at β = 0
  already gives U = (x_event − x_other)/2. The existing small-node rule counts rows
  (> 10), not events, and does not prevent this. With many events per stratum, an honest
  fit releases (Newton steps + 1) × 47 distinct numbers per node for p = 8 (about 280 for six
  evaluations); no attack was demonstrated for that case, but for small strata it cannot be ruled
  out. Mitigations (minimum events per stratum, accepting only the central algorithm's own
  β sequence, a cap on evaluations) are governance decisions (M-15) and are **not**
  implemented here.
* Other outputs are unchanged and still disclose per-time counts (KM tables, risk-group
  event/censoring counts; G01-P4).

### Performance

Measured on the development VM with synthetic data (old = `d29d244`, new = this branch;
details and commands in the evidence report).

| Workload | old | new |
|---|---|---|
| Result per node per Newton round, 8 covariates | 0.2–0.3 MB (whole-month times), up to 23 MB (0.01-month times, 200 000 patients) | 1.6 kB, any size |
| Node Cox computation per fit, 200 000 patients (120 000 on the largest node), whole-month times (237 distinct event times) | 3.4 s | 0.24 s |
| same, 0.01-month times (18 238 distinct event times) | 305 s (wall 318 s, peak memory 1.45 GB) | 0.36 s (wall 2.1 s, 0.37 GB) |
| Raw STRATA-FIT data, 9 000 patients, imputation + preprocessing included | 71.6 s, 10 Cox tasks | 52.5 s, 8 Cox tasks |
| Vantage6 4.16.0, Cox task of `dashboard_full_baseline` (108 patients) | 8 child tasks, 45 s | 6 child tasks, 35 s |
| Vantage6 4.16.0, whole survival bundle with MICE (240 patients) | 53 child tasks, 273 s | 51 child tasks, 261 s |

The Newton iterations are the same algorithm (in these runs, the same number of steps). On realistic small
data the Cox arithmetic is negligible: each Vantage6 child task costs about 5 s, and on
raw data each task repeats imputation and preprocessing (G01-12), so the gain there comes
from the two removed set-up tasks. The payload and computation gains matter for large
centres and fine time resolution, where the old scheme grows with n × J.

## 8. Assumptions and decisions that remain open

* **Stratum = node.** The data schema has no centre column. This branch assumes one
  centre per node (one data provider per organisation). If a node holds several centres,
  the model stratifies by node, which is a different model (on the 5-centre reference data:
  x1 0.629 by node vs 0.582 by centre). If one centre were split over several nodes, each
  part would become its own stratum (again a different model, 0.642). Results are invariant
  to node order, and a stratum with no events changes nothing except n. Adding a
  stratum column would be a small change (each node groups by it and sums; the central
  step must reject labels reported by two nodes), but it needs a schema field and an
  owner decision; it is not implemented. `pat_ID` has a two-letter prefix (example
  "SE1"), whose meaning (country? registry?) is undocumented and is not used.
* **Interpretation.** β is a within-centre log hazard ratio. Log-likelihood and AIC of
  stratified and unstratified fits are different partial likelihoods and must not be
  compared. Centre-level covariates cannot be estimated.
* **Assumptions of the model:** proportional hazards within each centre; common β across
  centres (no covariate × centre interaction); censoring non-informative within centre.
  Proportionality between centres is not assumed.
* **Small strata.** The small-node rule is unchanged (more than 10 analysable rows per
  node). Under stratification an excluded node only loses its own information; it does not
  bias the others. A rule on events per stratum is a Stat/Gov choice (G01-08, M-10, M-15).
* **Ties:** Breslow, as before and as in R `ties = "breslow"`. With heavy ties Breslow
  attenuates slightly (simulation BT, whole months: x1 bias −0.013, not material). Efron
  (R's default) usually reduces this; it was not tested here. Switching is a separate
  decision (M-10) and would change `stratum_derivatives` only.
* **Downstream outputs.** There is no single baseline survival curve under
  stratification (one per centre); the pipeline does not produce baseline survival,
  survival predictions or concordance, so nothing there needed changing. The risk
  stratification (tertiles of x'β, KM per group) is computed as before. Its meaning
  changes: x'β ranks patients by covariate-based relative hazard **within** a centre; across
  centres absolute risk also depends on each centre's baseline, which x'β ignores. The KM
  curves per group remain correct descriptive estimates of the pooled groups.
  Centre-level covariates contribute 0 to x'β. Whether to form risk groups within centres
  is a Stat/Clin choice.
* **Adoption** as the primary clinical model is a Stat + Clin decision (M-10); disclosure
  is Gov (M-15).
