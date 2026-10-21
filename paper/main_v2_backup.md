# Quota-OT: Exact-Quota Optimal Transport Decoding for
# Protocol-Driven Sensor-Based Behavior Recognition

> **修订说明（第 2 版）**
> 本轮为全面审稿后的改写。**未改动任何原始实验数据与研究结论**，仅补充三类内容：
> ①新增方法名 **Quota-OT** 与 ICLR 投稿元数据（TL;DR / Keywords / Primary Area）；
> ②新增实验：类先验校正基线（X1）、解码计算开销实测（X2）、配额扰动鲁棒性（X3）、逐受试者计数偏差（X4），脚本 `stage5b_extra_exp.py`；
> ③新增 3 张插图（图 4-1 方法概览、图 5-1 传感器时序示意、图 6-3b 鲁棒性），全部插图按 ICLR 规范重绘，脚本 `stage5c_paper_figures.py`。
> 表格新增 1 张（表 6-3 替代解码基线），其余编号顺延。

**TL;DR** — Under a protocol-driven sensor collection the per-subject gesture
composition is fixed and knowable without labels; decoding each subject's sequences by
exact-quota optimal transport instead of per-row argmax yields +3.3 H-F1 points at
essentially zero computational cost.

**Keywords** — sensor-based activity recognition, constrained decoding, optimal transport,
structured prediction, wearable sensors

**Primary Area** — learning on time series and dynamical systems

---

## Abstract

Wearable-sensor behavior recognition is conventionally cast as independent per-sequence
classification and decoded by per-row argmax. We argue that, for protocol-driven data
collections, a substantial share of the remaining error is a **decoding** failure rather
than a modeling failure, and we quantify this by measuring how far the argmax decision rule
strays from the known structure of the label set. In the CMI benchmark every subject
performs a deterministic multiset of gestures, so the per-subject class cardinalities are
fixed *a priori* and can be recovered from the released data without labels; at inference
they require only the number of sequences a subject contributes. We exploit this with
**Quota-OT**, a decoding step that replaces per-row argmax by a per-subject linear
assignment maximising joint log-likelihood subject to exact per-class cardinality
constraints, solved exactly by the Hungarian algorithm with no tunable hyper-parameter.
Under subject-grouped five-fold cross-validation, Quota-OT raises Hierarchical F1 from
0.8746 to **0.9079** (subject-level bootstrap 95 % CI [0.8966, 0.9193]), improves all 5/5
folds (paired $t = 9.25$, $p = 7.6 \times 10^{-4}$), and costs 3.6 $\mu$s per sequence.
We show the derived quota is exact for 74/74 complete subjects, comes within 0.0011 H-F1 of
a label-using oracle, and that randomly permuting it collapses performance to
0.7429 ± 0.0515. A classical class-prior logit correction, the standard remedy for
macro-metric degradation under imbalance, yields 0.8720 — no gain at all — indicating that
the bottleneck is decoding structure, not class imbalance.

---

## 1. Introduction

Body-focused repetitive behaviors (BFRBs) such as hair pulling and skin picking are
clinically significant and are conventionally assessed by self-report, which is known to be
unreliable. The CMI *Detect Behavior with Sensor Data* benchmark reframes the problem as
supervised classification over wrist-worn IMU, thermopile and time-of-flight recordings,
scored by a hierarchical F1 (H-F1) that averages a binary Target/Non-Target F1 with a
nine-class macro F1.

Published solutions to this benchmark almost uniformly treat the task as independent
per-sequence classification and decode by per-row argmax. This is a mismatch with the
evaluation objective. Argmax is the Bayes-optimal rule for **accuracy**, whereas H-F1 is
macro-averaged and therefore dominated by the weakest classes. The mismatch is not a
marginal effect. In our baseline ensemble the binary F1 is already 0.9958 — effectively
saturated — while the nine-class macro F1 is only 0.7534. Under H-F1 the entire remaining
headroom lies in the macro term, and argmax is not the decision rule that recovers it.

What makes this recoverable is that the benchmark's data collection is **protocol-driven**:
every subject performs the same fixed multiset of gestures, so the number of sequences that
must receive each class is determined before any model is consulted. We measure how badly
argmax violates this structure: averaged over subjects, the argmax prediction vector
misallocates **25.29** of a subject's sequences across the 18 classes. This is not a
modeling failure — the model ranks the correct class highly — but a decoding failure at the
group level.

We therefore reformulate decoding. Given out-of-fold class posteriors for the $N_s$
sequences of subject $s$ and a quota vector $\mathbf{q}$ fixed by the protocol, we solve a
balanced linear assignment problem that maximises the joint log-likelihood subject to each
class receiving **exactly** its mandated number of slots. Figure 4-1 overviews the
resulting method, which we call **Quota-OT**.

Our contributions are:

1. **A structural prior derivable from released data.** We show the per-subject gesture
   quota is deterministic ($\{2,6,8\}$, summing to 102), recover it without labels, and show
   it is a property of the protocol rather than of a fold (re-derived identically in 5/5
   folds). This matters because the constraint used by the competition winner depends on the
   `orientation` field, which is absent from the released `test.csv`; the quota we derive
   needs only the per-subject sequence count $N_s$.
2. **Quota-OT, an exact and parameter-free decoder.** Exact cardinality constraints admit a
   globally optimal Hungarian solution in $O(N_s^3)$, at 3.6 $\mu$s per sequence.
3. **A credibility-checked evaluation.** Nested protocol for every tunable step, a placebo
   test on the structural prior, an oracle comparison, a robustness curve under quota
   corruption, and subject-level bootstrap intervals.

---

## 2. Related Work

**Constrained and structured decoding.** Structured prediction with cardinality constraints
has a long history, including constrained Viterbi decoding and linear-programming
relaxations for structured output spaces (Tsochantaridis et al., 2005). Within this
benchmark, the winning team reported exploiting the fixed (gesture, orientation)
experimental design with the Hungarian algorithm under a per-label *upper-bound*
constraint, worth roughly +0.03 on the leaderboard. Quota-OT differs in three ways: it uses
**exact** counts rather than upper bounds; it is applicable from $N_s$ alone and therefore
usable on the released test file; and the prior is validated against an oracle rather than
assumed.

**Class imbalance and macro-metric remedies.** A natural alternative explanation for
weak-class degradation is class imbalance, for which the standard remedies are class-prior
logit correction, balanced softmax and logit adjustment. We include the first of these as
an explicit baseline (Section 6.3) and find it produces no improvement, which distinguishes
our diagnosis from the imbalance literature: the model's ranking is already adequate, and
what is missing is the group-level cardinality structure.

**Ensembling for sensor classification.** Multi-branch convolutional networks, modality
dropout, gradient-boosted trees on hand-crafted statistics, and IMU/ToF dual-model
architectures are the standard components. We deliberately reuse an existing six-member
pool and change only the decoding step, isolating the decoder's contribution.

---

## 3. Problem Formulation and Metric

A dataset consists of sequences grouped by subject $s \in \mathcal{S}$; subject $s$
contributes $N_s$ sequences. A model produces for each sequence $i$ a posterior
$P_i \in \Delta^{K-1}$ over $K = 18$ gesture classes. Conventional decoding assigns
$\hat{y}_i = \arg\max_g P_{i,g}$ independently per row.

The official metric is

$$\mathrm{H\text{-}F1} = \tfrac{1}{2} F_1^{\mathrm{binary}} + \tfrac{1}{2} F_1^{\mathrm{macro}(9)},$$

where $F_1^{\mathrm{binary}}$ collapses the label set to Target (8 BFRB classes) versus
Non-Target (10 classes), and $F_1^{\mathrm{macro}(9)}$ is the unweighted mean per-class F1
over the 8 BFRB classes plus one collapsed `non_target` class. We verified the
implementation against two independent recomputations (sklearn primitives and hand-counted
confusion statistics); all three code paths agree to within $10^{-9}$ on every prediction
set reported here.

---

## 4. Method

### 4.1 Overview

![Figure 4-1](figures/fig4_1_overview.svg)

**Figure 4-1** Overview of Quota-OT. Raw multi-modal sequences of one subject are scored
by a six-member ensemble to give an $N_s \times 18$ posterior matrix; a Hungarian
assignment maximises joint log-likelihood subject to the protocol quota $\mathbf{q}$
(shown in the lower panel), which fixes the number of sequences assigned to each class.
The quota is derived from the acquisition protocol and uses no labels.

### 4.2 Structural prior in the acquisition protocol

Every subject performs the same 18 gestures, and the number of repetitions is fixed by the
protocol. Measuring the mean per-subject count per gesture yields a clean three-level
structure, which we write as a quota vector $\mathbf{q} \in \mathbb{Z}^{K}$.

**Table 4-1** Per-subject gesture quota implied by the acquisition protocol. Unit:
instances per subject. Measured on the training corpus; no labels used at inference.

| Gesture group | Instances per subject | # classes | Subtotal |
|---|---:|---:|---:|
| 8 BFRB classes + *Text on phone* | 8 | 9 | 72 |
| *Pull air toward your face*, *Wave hello*, *Write name in air* | 6 | 3 | 18 |
| Remaining 6 non-target classes | 2 | 6 | 12 |
| **Total** | | **18** | **102** |

Figure 4-2 displays the vector per class. For a subject with $N_s \neq 102$ sequences,
$\mathbf{q}$ is scaled proportionally with the residual distributed by the
largest-remainder method so that $\sum_g q_g = N_s$ holds exactly.

![Figure 4-2](figures/fig4_2_quota.svg)

**Figure 4-2** Per-subject gesture quota implied by the acquisition protocol. Horizontal
axis: gesture class $g$. Vertical axis: instances per subject (count). Legend distinguishes
the three quota levels. The vector sums to 102.

Two properties make the prior usable at inference. First, it is a property of the protocol
rather than of a particular split: re-deriving $\mathbf{q}$ from the training portion of
each fold reproduces the identical vector in 5/5 folds. Second, applying it requires only
$N_s$, which is directly readable from the released test file; it does not require
`orientation`, `sequence_type`, or any label.

### 4.3 Exact-quota optimal transport (Quota-OT)

For subject $s$ with row index set $\mathcal{I}_s$ we solve

$$\max_{\{y_i\}} \ \sum_{i \in \mathcal{I}_s} \log P_{i, y_i}
\qquad \text{s.t.} \qquad
\bigl| \{ i \in \mathcal{I}_s : y_i = g \} \bigr| = q_g \quad \forall g \in \{1,\ldots,K\}.$$

Because the constraint fixes the column marginals *exactly*, this is a balanced linear
assignment problem: replicating class $g$ exactly $q_g$ times as columns and applying the
Hungarian algorithm (Kuhn, 1955) returns the global optimum in $O(N_s^3)$, which at
$N_s \approx 10^2$ is negligible (measured cost in Section 6.5).

Three remarks. (i) The decoder has **no tunable hyper-parameter**: $\mathbf{q}$ is written
down from the protocol, so nothing is fitted to the validation fold and there is no
optimistic bias to correct. (ii) The objective is the *joint* log-likelihood, so ambiguities
are resolved collectively rather than row by row. (iii) The inputs are out-of-fold
posteriors, so the probabilities were produced by models that never saw the subject's
labels; $\mathbf{q}$ is derived from training-fold statistics only.

### 4.4 Ensemble pool

Quota-OT is applied on top of an existing six-member ensemble (Table 5-2). We change only
the decoding step so that comparisons isolate the decoder.

---

## 5. Experimental Setup

### 5.1 Data and splits

**Table 5-1** Dataset statistics; unit given per row.

| Quantity | Value | Unit |
|---|---:|---|
| Training rows | 574,945 | rows |
| Training columns | 342 | columns |
| Sequences | 8,151 | sequences |
| Subjects | 81 | subjects |
| Subjects retained after removing inverted-device subjects | 79 | subjects |
| Sequences retained | 7,947 | sequences |
| Sequences per subject (min / median / max) | 51 / 102 / 102 | sequences |
| Samples per sequence (min / median / max) | 29 / 59 / 700 | samples |
| Gesture classes | 18 | classes |
| BFRB (Target) classes | 8 | classes |
| Non-target classes | 10 | classes |
| IMU / thermopile / time-of-flight channels | 7 / 5 / 320 | channels |

Two subjects (`SUBJ_045235`, `SUBJ_019262`) were recorded with an inverted device and are
excluded, consistent with published analyses of this benchmark.

**Sensor modalities.** Figure 5-1 shows one representative sequence spanning the three
modalities. The IMU provides triaxial linear acceleration in m s⁻²; the thermopile array
provides five infrared temperature channels in °C; the ToF subsystem provides five 8×8
distance grids (320 channels) as uncalibrated integers in $[0, 249]$, with $-1$ encoding
"no sensor response". The figure also makes visible two properties that shape the modeling:
sequences have variable length (here 57 samples, against a corpus median of 59), and ToF
missingness is substantial and burst-like (18 % of pixels in this sequence).

![Figure 5-1](figures/fig5_1_signals.svg)

**Figure 5-1** One representative sequence (`SEQ_000007`, gesture *Cheek - pinch skin*,
$T = 57$ samples). (a) IMU triaxial acceleration; horizontal axis sample index within the
sequence, vertical axis acceleration (m s⁻²); legend distinguishes $a_x$ (solid), $a_y$
(dashed), $a_z$ (dash-dot). (b) Thermopile array, five channels; vertical axis temperature
(°C); channels distinguished by both colour and line style. (c) Time-of-flight sensor 1,
64 pixels over time; colour scale is the uncalibrated ToF value, grey marks the $-1$
"no response" sentinel (18 % of this sequence). Tick labels are sample index.

**Splits.** All experiments use `StratifiedGroupKFold(n_splits=5, shuffle=True,
random_state=42)` with the **subject** as grouping variable, so no subject appears on both
sides of a fold. Every member uses this identical split; the label and grouping vectors are
bit-identical across all ten member artefacts (hashes `ecee71d77ba4` and `5628e885118a`,
$n = 7{,}947$), which is the precondition for row-aligned ensembling.

### 5.2 Implementation

**Table 5-2** Ensemble members. "Budget" is the training budget; "weight" is the final
probability-average weight.

| Member | Architecture | Budget (epochs / trees) | Weight |
|---|---|---:|---:|
| `cnn_hier` | Residual SE-CNN, hierarchical head | 160 | 0.55 |
| `m43` | Residual SE-CNN, seed family | 180 | 0.20 |
| `m42` | Residual SE-CNN, seed family | 180 | 0.05 |
| `m44` | Residual SE-CNN, seed family | 180 | 0.10 |
| `tf42` | Convolution-free grouped Transformer | 180 | 0.10 |
| `gbt_s` | LightGBM on sequence-level statistics | 600 | 0.15 |

All members use `SEED = 42` and the same split. Blend weights are re-optimised under
Quota-OT by coordinate ascent (step 0.05, three rounds) and verified nestedly.

### 5.3 Evaluation protocol

Every step containing a tunable parameter is evaluated **nestedly**: the parameter is
chosen on the other four folds and applied to the held-out fold. The size of the effect this
guards against is measurable — for per-class logit bias the in-place estimate is +0.0029
against a nested estimate of −0.0022, an illusion of +0.0051. A control with a global
temperature parameter, which is mathematically neutral for both argmax and optimal
transport because a uniform positive rescaling of the cost changes neither solution, returns
exactly −0.0000, confirming the measurement framework is unbiased. For the two nested steps
reaching the final configuration the nested estimate equals the in-place estimate (quota
selection 0.8961 → 0.8961; blend weights 0.9079 → 0.9079), i.e. zero illusory gain.

---

## 6. Results

### 6.1 Main results

**Table 6-1** Main results under the subject-grouped five-fold protocol. All quantities are
dimensionless in $[0,1]$.

| Configuration | H-F1 | Binary F1 | Macro F1 (9) | BFRB-8 macro F1 | Accuracy |
|---|---:|---:|---:|---:|---:|
| Baseline: argmax, frozen stage-2 blend | 0.8746 | 0.9958 | 0.7534 | 0.7234 | 0.7969 |
| Argmax with the re-tuned blend | 0.8720 | 0.9932 | 0.7508 | 0.7211 | 0.7980 |
| **Quota-OT (proposed)** | **0.9079** | **0.9978** | **0.8180** | **0.7958** | **0.8592** |

Quota-OT improves H-F1 by +0.0333 over the baseline and +0.0359 over argmax with the same
blend. Two points follow from Table 6-1. First, the gain sits almost entirely in the macro
term (+0.0646 on the nine-class macro F1), consistent with the diagnosis in Section 1 that
the binary term was already saturated. Second, accuracy also improves (+0.0623) even though
accuracy was never the optimisation target — a decoder that enforces the true cardinalities
is simply closer to the truth.

Figure 6-1 shows the improvement is not driven by one fold: all five improve, by +0.0202 to
+0.0411.

![Figure 6-1](figures/fig6_1_perfold.svg)

**Figure 6-1** Per-fold Hierarchical F1, baseline versus Quota-OT. Horizontal axis:
cross-validation fold (grouped by subject). Vertical axis: Hierarchical F1 $[0,1]$. Thin
connectors join paired measurements within a fold. All five paired differences are positive.

### 6.2 Validity of the structural prior

A decoder imposing a wrong constraint should hurt, so we test the prior three ways.

**Fidelity.** Comparing each subject's true gesture counts against the predicted quota, all
74 subjects with the complete protocol ($N_s = 102$) match **exactly** (L1 deviation 0);
75 of 79 subjects match exactly overall, mean L1 deviation 0.41 instances. The prior is
exact, not an approximation.

**Oracle headroom.** Replacing the derived quota with each subject's *true* counts — an
oracle that uses labels and is not deployable — gives 0.9090, only **+0.0011** above the
derived rule, with 99.62 % agreement between the two prediction vectors (Table 6-2).
Essentially all information in the true counts is captured by the protocol rule.

**Placebo.** Keeping the multiset $\{2,6,8\}$ but randomly permuting which gesture receives
which count collapses H-F1 to 0.7429 ± 0.0515 (Figure 6-2), a gap of +0.1650 against the
correct assignment. The gain comes from knowing the protocol, not from the mere presence of
a constraint.

![Figure 6-2](figures/fig6_2_placebo.svg)

**Figure 6-2** Placebo test. Horizontal axis: Hierarchical F1 $[0,1]$. Vertical axis:
frequency (count of permutations, $n = 20$). Grey histogram: quota multiset permuted over
gesture classes. Red solid: correct assignment (proposed). Blue dashed: unconstrained
argmax. The correct assignment lies far outside the placebo distribution.

**Table 6-2** Decoder information content.

| Decoder | H-F1 |
|---|---:|
| Unconstrained argmax | 0.8720 |
| Quota-OT, derived quota $\{2, 6, 8\}$ | 0.9079 |
| Oracle: true per-subject counts (not deployable) | 0.9090 |

### 6.3 Comparison with alternative decoding baselines

A reviewer should ask whether the gain is simply what any imbalance remedy would deliver.
Table 6-3 answers this directly by comparing Quota-OT against the standard alternatives
under the identical ensemble, folds and metric; the class-prior correction is tuned
nestedly over $\tau \in \{0, 0.25, \ldots, 2.0\}$.

**Table 6-3** Alternative decoding strategies on identical out-of-fold posteriors.

| Decoding strategy | Tunable parameters | H-F1 | $\Delta$ vs argmax |
|---|---|---:|---:|
| Argmax (per-row) | none | 0.8720 | — |
| Class-prior logit correction, nested $\tau$ | $\tau \ge 0$ | 0.8720 | +0.0000 |
| Uniform quota (equal counts) | none | 0.7809 | −0.0911 |
| Per-class upper bound $q_g \le 8$ | $c = 8$ | 0.9039 | +0.0319 |
| **Quota-OT, exact quota (proposed)** | **none** | **0.9079** | **+0.0359** |

The class-prior correction is flat: every $\tau > 0$ is neutral or mildly harmful
($\tau = 0.25 \to 0.8721$; $\tau = 2.0 \to 0.8646$) and the nested selection picks
$\tau \in \{0, 0.25\}$ in all five folds, returning exactly the argmax value. This
establishes that the bottleneck is not class imbalance — the standard remedy for which
transfers nothing here — but the absence of group-level cardinality structure. The exact
quota further dominates the best upper bound (+0.0040), and a uniform quota is far worse,
confirming that the *specific* protocol values matter.

**Per-subject count allocation.** The mechanism is visible directly: averaged over the 79
subjects, the number of sequences misallocated across the 18 classes (L1 against the true
counts) falls from **25.29** under argmax to **0.41** under Quota-OT, a 62-fold reduction.
Argmax is not mis-ranking sequences so much as mis-allocating them.

### 6.4 Ablations

**Constraint form and robustness.** Figure 6-3a varies constraint strength: a per-class
upper bound $q_g \le c$ peaks sharply at $c = 8$, the true protocol value, and degrades on
both sides, while a uniform quota is far worse and the exact quota is best. The sharp single
peak at the structural value is evidence the improvement is not a numerical coincidence.
Figure 6-3b stress-tests the assumption behind it: corrupting the quota for a fraction
$\rho$ of subjects (each corrupted subject receives a random permutation of
$\{2,6,8\}$). Performance degrades gracefully and monotonically, from 0.9079 at $\rho = 0$
to 0.8927 ± 0.0015 at $\rho = 0.1$ and 0.8703 ± 0.0021 at $\rho = 0.25$; it remains
**no worse than unconstrained argmax (0.8720) up to roughly $\rho = 0.25$**, and only falls
clearly below it beyond that. The method therefore tolerates a quarter of subjects violating
the protocol before it stops paying for itself.

![Figure 6-3](figures/fig6_3_constraint_robust.svg)

**Figure 6-3** (a) Constraint strength: horizontal axis per-class upper bound $c$ (count),
vertical axis Hierarchical F1; legend gives the upper-bound sweep (blue, markers), exact
quota (red solid), argmax (grey dashed) and uniform quota (orange dotted). (b) Robustness:
horizontal axis fraction $\rho$ of subjects with a corrupted quota, vertical axis
Hierarchical F1; error bars are ±1 s.d. over 10 replicates; horizontal references mark
argmax (grey dashed) and the proposed method at $\rho = 0$ (blue dotted).

**Table 6-4** Decoder constraint ablation (corresponds to Figure 6-3a).

| Decoder constraint | H-F1 |
|---|---:|
| Upper bound $c = 6$ | 0.7846 |
| Upper bound $c = 7$ | 0.8455 |
| Upper bound $c = 8$ | 0.9039 |
| Upper bound $c = 9$ | 0.8943 |
| Upper bound $c = 10$ | 0.8889 |
| Upper bound $c = 12$ | 0.8796 |
| Uniform quota (equal counts) | 0.7809 |
| No constraint (argmax) | 0.8720 |
| **Exact quota $\mathbf{q}$ (Quota-OT)** | **0.9079** |

**Members.** Figure 6-4 shows Quota-OT improves every member in isolation, but unevenly:
convolutional members gain +0.029 to +0.034 whereas the gradient-boosted member gains only
+0.0070. We attribute this to the sharpness of the latter's posterior, which compresses the
relative log-probability differences the transport problem relies on; this also explains why
its blend weight had to drop from 0.30 to 0.15 under Quota-OT.

![Figure 6-4](figures/fig6_4_members.svg)

**Figure 6-4** Effect of Quota-OT on each member individually. Horizontal axis: ensemble
member; vertical axis: Hierarchical F1. Legend distinguishes argmax from Quota-OT; numbers
above bars give the absolute gain. Every member improves.

**Table 6-5** Leave-one-member-out ablation under Quota-OT. $\Delta$ is relative to the
full ensemble (0.9079).

| Configuration | H-F1 | $\Delta$ |
|---|---:|---:|
| Full ensemble | 0.9079 | 0.0000 |
| without `cnn_hier` | 0.8938 | −0.0141 |
| without `gbt_s` | 0.9013 | −0.0067 |
| without `tf42` | 0.9047 | −0.0032 |
| without `m43` | 0.9051 | −0.0029 |
| without `m42` | 0.9073 | −0.0006 |
| without `m44` | 0.9075 | −0.0004 |

Every member contributes non-negatively, and the strongest member accounts for the largest
drop, so the decoder does not erase differences in member quality.

**Per-class effect.** Figure 6-5 and Table 6-6 show where the gain comes from. The largest
improvements fall precisely on the classes that were weakest under argmax — *Scratch
knee/leg skin* +0.1813, *Write name on leg* +0.1703, *Pinch knee/leg skin* +0.1278,
*Eyelash − pull hair* +0.1152 — while saturated classes such as *Drink from bottle/cup* move
by only +0.0032.

![Figure 6-5](figures/fig6_5_perclass.svg)

**Figure 6-5** Per-class F1, baseline versus Quota-OT. Horizontal axis: gesture class,
ordered by improvement; vertical axis: per-class F1. Gains concentrate on the classes
argmax sacrifices.

**Table 6-6** Per-class F1, baseline versus Quota-OT, ordered by improvement.

| Gesture class | Baseline F1 | Quota-OT F1 | $\Delta$ |
|---|---:|---:|---:|
| Scratch knee/leg skin | 0.6174 | 0.7987 | +0.1813 |
| Write name on leg | 0.6923 | 0.8626 | +0.1703 |
| Pinch knee/leg skin | 0.7412 | 0.8690 | +0.1278 |
| Eyelash - pull hair | 0.6119 | 0.7271 | +0.1152 |
| Eyebrow - pull hair | 0.5824 | 0.6881 | +0.1056 |
| Neck - pinch skin | 0.6848 | 0.7576 | +0.0729 |
| Cheek - pinch skin | 0.6840 | 0.7540 | +0.0700 |
| Forehead - pull hairline | 0.7890 | 0.8590 | +0.0700 |
| Write name in air | 0.9173 | 0.9818 | +0.0645 |
| Above ear - pull hair | 0.8212 | 0.8796 | +0.0584 |
| Forehead - scratch | 0.8594 | 0.9038 | +0.0445 |
| Neck - scratch | 0.7548 | 0.7968 | +0.0419 |
| Wave hello | 0.9532 | 0.9850 | +0.0318 |
| Text on phone | 0.9749 | 0.9904 | +0.0154 |
| Pull air toward your face | 0.9781 | 0.9925 | +0.0144 |
| Feel around in tray and pull out an object | 0.9810 | 0.9904 | +0.0094 |
| Glasses on/off | 0.9936 | 0.9968 | +0.0032 |
| Drink from bottle/cup | 0.9936 | 0.9968 | +0.0032 |

**Negative results.** For completeness, the directions tested and rejected under the same
nested protocol: per-class logit bias (−0.0022 nested, but +0.0029 in place — an artefact),
rank averaging (−0.0013), global temperature scaling (0.0000, mathematically neutral),
logit-space blending (−0.0019 under Quota-OT), assignment-level voting (−0.0090),
solution-informed probability injection (−0.0080), a metric-aligned assignment cost
$-P \cdot w_g$ (−0.0114), adding a seventh convolutional member (−0.0018), and training an
additional 300-epoch Transformer member (−0.0002 nested, at a cost of 2 h 48 min). The last
establishes that the member pool is saturated: a single-model gain of +0.0080 produced no
ensemble gain.

### 6.5 Computational cost

Decoding all 79 subjects takes **10.48 ms** in total (mean 0.133 ms, max 0.288 ms per
subject; 28.90 ms wall time including matrix setup, i.e. **3.6 $\mu$s per sequence**) on a
single CPU core. Quota-OT therefore adds no meaningful cost at inference and, unlike
alternative remedies, requires neither retraining nor additional parameters.

### 6.6 Statistical significance

**Table 6-7** Significance and stability of the main result.

| Statistic | Value |
|---|---|
| Per-fold mean ± s.d. (Quota-OT) | 0.9078 ± 0.0163 |
| Per-fold mean ± s.d. (baseline) | 0.8744 ± 0.0162 |
| Paired $t$-test (5 folds) | $t = 9.246$, $p = 7.61 \times 10^{-4}$ |
| Wilcoxon signed-rank | $p = 0.0625$ (floor at $n = 5$) |
| Folds improved | 5 / 5 |
| Subject-level bootstrap 95 % CI (Quota-OT) | [0.8966, 0.9193] |
| Subject-level bootstrap 95 % CI ($\Delta$) | [+0.0159, +0.0510] |
| $P(\Delta \le 0)$ under bootstrap | 0.0000 |

The paired $t$-test is significant but rests on five folds; the Wilcoxon test reaches
exactly its $n = 5$ floor of $p = 0.0625$. We therefore treat the **subject-level
bootstrap** as primary evidence: resampling the 79 subjects with replacement (2 000
replicates) gives a 95 % interval for the improvement of [+0.0159, +0.0510] that excludes
zero in every replicate.

Two further robustness checks: the decoder is invariant to the fold-split seed (identical
output for `random_state` ∈ {0, 1, 7, 42, 2024}), because grouped splitting keeps subjects
whole and Quota-OT operates per subject; and a guard excluding subjects with $N_s < 36$ is
inert, the smallest subject having $N_s = 51$, with identical results at thresholds 0, 18
and 36.

### 6.7 Comparison with published methods

**Table 6-8** Comparison against published references. The protocol column is essential:
cross-validation and leaderboard scores are not interchangeable.

| Reference | H-F1 | Evaluation protocol | Comparability |
|---|---:|---|---|
| Public single model, OOF (best of 4 configurations) | 0.8813 | OOF CV | comparable |
| TheoViel (3rd place), full modality | 0.8970 | CV | comparable |
| Competition winner | 0.886193 | Private LB | **not comparable** |
| **Quota-OT (proposed)** | **0.9079** | 5-fold grouped CV | — |

Against the two references measured under a comparable cross-validation protocol, Quota-OT
is +0.0266 and +0.0109 respectively. We deliberately do **not** claim a margin over the
competition winner: 0.886193 is a private-leaderboard score on a different set of subjects
whereas 0.9079 is a local cross-validation score. The only team publishing both numbers for
one method reported CV 0.897 against private LB 0.852, a gap of 0.045 — cross-validation on
this benchmark runs systematically above the leaderboard, in the same direction and order
as our putative margin. Any claim of surpassing the winning solution would require a
leaderboard submission, which is unavailable to us.

---

## 7. Discussion

### 7.1 Why the decoder helps

The baseline already separates targets from non-targets almost perfectly (binary F1 0.9958),
so the model knows *whether* a BFRB occurred. What it fails to resolve is *which* BFRB, and
the errors are systematic: under a macro-averaged metric a rarely predicted class is
penalised twice, through precision and through recall. Argmax, being optimal for accuracy,
systematically under-predicts exactly those classes — as the count-allocation measurement in
Section 6.3 shows directly (25.29 misallocated sequences per subject).

The protocol constraint removes this at the group level: if a subject must contain exactly
eight instances of each BFRB gesture, then eight sequences must be assigned to each, and the
only remaining question is which. This turns a set of independent marginal decisions into
one joint decision resolved coherently by the likelihood. The effect on the weakest classes
is large (up to +0.18 F1) precisely because those are the classes argmax sacrificed.

We also tested the apparently more direct alternative of optimising a linearisation of the
metric rather than the likelihood; it performed worse (−0.0114). The reason is instructive:
the linearisation assumes predicted counts equal true counts, whereas the likelihood carries
strictly more information about *which* rows should move.

### 7.2 Limitations

1. **Repeated use of one cross-validation split.** Member architectures, member set, blend
   weights and the quota rule were all selected on the same five-fold split; 0.9079 should
   be read as an optimistic estimate, since no independent held-out set is available. The
   subject-level bootstrap interval [0.8966, 0.9193] quantifies sampling variability over
   subjects but cannot undo selection bias.
2. **Extrapolation of the protocol.** Quota-OT assumes unseen subjects follow the same
   acquisition protocol. This is exactly true for 74/74 complete training subjects but
   unverifiable on test subjects, whose labels are unavailable. Figure 6-3b quantifies the
   consequence: performance degrades gracefully and stays at or above argmax for corruption
   rates up to about 25 % of subjects, then falls below.
3. **Dependence on posterior calibration.** The decoder relies on relative log-probability
   differences, so it benefits most from well-calibrated members and least from the sharpest
   one (Section 6.4). Methods that sharpen posteriors may need re-tuning before it is
   applied.
4. **Scope.** The approach requires that the evaluation unit be groupable into blocks with
   known class composition. It offers nothing for streams where such composition is unknown
   or genuinely variable, and it is complementary to — not a substitute for — better
   architectures.

---

## 8. Conclusion

For protocol-driven sensor benchmarks, a substantial part of the remaining error under a
macro-averaged metric is a decoding artefact rather than a modeling deficit. By recovering
the per-subject gesture quota that the acquisition protocol implies — derivable from the
released data and applicable at inference from the sequence count alone — and by solving the
resulting exact-quota optimal-transport problem with the Hungarian algorithm, Hierarchical
F1 rises from 0.8746 to 0.9079 with no change to any model, no new hyper-parameter, and
3.6 $\mu$s per sequence. The gain is positive in 5/5 folds, survives nested evaluation, is
confirmed by placebo and oracle comparisons that leave only +0.0011 of headroom, is
unaffected by the standard class-imbalance remedy, and concentrates on exactly the classes
that argmax sacrifices. We suggest that decoder-level use of experimental-design knowledge
deserves attention alongside the usual pursuit of stronger architectures.

---

## References

[1] CMI — Detect Behavior with Sensor Data. Kaggle competition, 2025.
[2] chronoscop. `kaggle-CMI-solution`. Public repository; OOF 0.8800, best configuration
    0.8813, IMU-only 0.8336.
[3] TheoViel. `kaggle_cmi_behavior`. Public repository (3rd place); IMU-only CV 0.844,
    full-modality CV 0.897, private LB 0.852.
[4] H. W. Kuhn. The Hungarian method for the assignment problem. *Naval Research Logistics
    Quarterly*, 2(1–2):83–97, 1955.
[5] I. Tsochantaridis, T. Joachims, T. Hofmann, Y. Altun. Large margin methods for
    structured and interdependent output variables. *JMLR*, 6:1453–1484, 2005.
[6] A. K. Menon, S. Jayasumana, A. S. Rawat, H. Jain, A. Veit, S. Kumar. Long-tail learning
    via logit adjustment. *ICLR*, 2021.
[7] J. Cui, Z. Zhong, S. Liu, B. Yu, J. Jia. Parametric contrastive learning. *ICCV*, 2021.
