# OriOT: Orientation-Aware Optimal-Transport Decoding for Protocol-Driven Sensor-Based Behavior Recognition

**LI Huanrong** — City University of Hong Kong, Hong Kong SAR, China

## Abstract

Per-row argmax is optimal for accuracy but not for the macro-averaged Hierarchical F1 (H-F1) of the CMI benchmark, where much of the remaining error is a *decoding* failure that group-level constraints can recover — and on this benchmark those constraints are supplied by the acquisition protocol. We cast constrained decoding as one balanced assignment per subject over a *slot multiset* and study two slot structures. **Quota-OT** replicates each gesture by its exact protocol quota and lifts H-F1 from $0.8720$ to $0.9079$, but fixes only *how many* sequences each class receives, not *which*. We therefore quantify the finer structure of the protocol — $3{,}947$ of the $4{,}000$ realised (subject, gesture, posture) triples contain **exactly two** sequences — and show that the posture, although absent from the released test file, is predictable from the IMU signal alone at **92.84%** out-of-fold accuracy via quaternion rotation of the measured acceleration. **OriOT** decodes over the realised (gesture, posture) slots with cost $-\log P_{\text{gesture}} - \lambda\log
P_{\text{posture}}$. Soft fusion is the load-bearing choice: because posture enters as a likelihood term rather than a hard partition, OriOT with a 92.84%-accurate posture model attains H-F1 $\mathbf{0.9416}$ (bootstrap 95% CI $[0.9301, 0.9524]$) against $0.9436$ for hard bucketing given the *oracle* posture. All decoders consume the *same* fixed posterior, so only the decoder changes: OriOT improves all 8 BFRB classes by $+0.043$ to $+0.106$ F1 over Quota-OT and wins $5/5$ folds ($t = 11.93$, $p = 2.8\times10^{-4}$; paired bootstrap $\Delta = +0.0337$, 95% CI $[0.0280, 0.0394]$) at about $8\,\mu$s per sequence, while re-fitting the blend weights moves the result by $-0.0002$.


## 1. Introduction

Body-focused repetitive behaviors (BFRBs) such as hair pulling and skin picking are clinically significant and are conventionally assessed by unreliable self-report. The CMI *Detect Behavior with Sensor Data* benchmark [<https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data>} reframes the problem as supervised sequence classification over wrist-worn IMU, thermopile and time-of-flight recordings (Chen et al., 2021; Ismail Fawaz et al., 2019), scored by a hierarchical F1 (H-F1) averaging a binary Target/Non-Target F1 with a nine-class macro F1.

The macro term is where the difficulty lives: our ensemble already reaches a binary F1 of $0.9932$ — effectively saturated — while the nine-class macro F1 is only $0.751$; essentially all remaining headroom is in resolving *which* BFRB occurred, and argmax is not the decision rule that recovers it.

The competition winner already exploited part of this: it used the fixed (gesture, orientation) design with a Hungarian assignment under per-label *upper bounds*. Section 4.3 shows that the bound can be tightened to an *exact* equality — the protocol fixes the per-subject gesture multiset completely — and that doing so (**Quota-OT**) already raises H-F1 from $0.8720$ to $0.9079$. That gain is large but quickly exhausted: exact quotas pin down *how many* sequences each class receives and say nothing about *which* sequence goes where, so what remains is a pure within-class assignment problem.

The contribution of this paper is to carry the constraint one level down, to the (gesture, posture) cell at which the protocol actually operates, while facing the fact that **the posture is unavailable at test time**. Two obstacles must be cleared first, and clearing them is half the paper: the cell-level prior must be shown to be real (Section 4.2), and the posture must be shown to be recoverable from a signal the test file actually contains (Section 4.4).


**Contributions.** 
1. **One formulation, two decoders.** Protocol-driven decoding as a single balanced assignment per subject over a *slot multiset* (Section 4.1), making Quota-OT and OriOT one algorithm with different slot structures and their comparison a controlled experiment on one shared posterior.

2. **Quota-OT: exact-quota gesture decoding.** Tightening the winner's per-label upper bound to an exact equality, with the quota derived from the released data and re-deriving identically in $5/5$ folds; H-F1 $0.8720 \to 0.9079$.

3. **The cell-level structural prior, quantified.** $3{,}947$ of $4{,}000$ realised (subject, gesture, posture) triples contain exactly 2 sequences and 53 contain 1; every complete subject realises exactly 51 of the $18\times4=72$ candidate pairs (Table A3, Figure A1).

4. **Posture is decodable from the signal the test file does provide:** a 46-feature LightGBM on the gravity vector obtained by quaternion rotation of the measured acceleration reaches $92.84\%$ out-of-fold accuracy, using only channels present in the released test set.

5. **OriOT, a soft-fusion decoder:** the same assignment over (gesture, posture) slots with cost $-\log P_{g} - \lambda \log P_{o}$, posture entering as evidence rather than as a hard partition, so posture errors are absorbed by the gesture likelihood instead of corrupting the constraint.

6. **A credibility-checked evaluation:** nestedly chosen $\lambda$, blend weights frozen across decoders, paired subject-level bootstrap, sensitivity curves, oracle comparisons, and an explicit statement of what a local cross-validation number does and does not imply about the leaderboard.


The main text carries the figures and tables the argument depends on; the appendix holds only supplementary reference material: dataset and ToF-missingness detail (Appendix A), ensemble members and the weight-fitting control (Appendix B), the cell-level structural prior (Appendix C), per-class and significance results (Appendix D), and robustness to a mis-specified slot multiset (Appendix E).


## 2. Related Work


**Constrained and structured decoding.** 
Cardinality-constrained structured prediction has a long history (Tsochantaridis et al., 2005); with per-row-decomposable costs and exact column marginals the problem reduces to a balanced linear assignment with an exact Hungarian solution (Kuhn, 1955). Differentiable relaxations (Niculae et al., 2018; Mensch and Blondel, 2018) and structured losses such as the Wasserstein loss (Frogner et al., 2015) fold the constraint into *training*. We do the opposite: the posterior is frozen and the constraint is imposed at *decoding* time, where it is satisfied exactly and at no training cost. Within this benchmark, the winning team used the fixed (gesture, orientation) design with a Hungarian assignment under per-label upper bounds, and several top-10 teams used related subject-level constraints, so assignment decoding as such is *not* our claim. The claims are the quantified *exactness* of the structural prior (upper bounds tightened to equalities), the recovery of the missing posture variable from the IMU signal alone, and the soft-fusion mechanism that makes a cell-level constraint usable when the posture is *predicted* rather than observed.


**Optimal transport with exact marginals.** 
Entropy-regularised transport (Cuturi, 2013; Peyré and Cuturi, 2019) relaxes the marginal constraints and returns an approximate coupling, and Sinkhorn-type algorithms have been extended to constrained (Tang et al., 2025) and time-series (Wang et al., 2025) settings. None of that machinery is needed here: the slot multiset pins the column marginals to small integers, so the problem is a *balanced* assignment solved exactly by the Hungarian algorithm (Kuhn, 1955) in $O(N_s^3)$ — no regularisation parameter, no relaxation gap, no convergence check — which is the sense in which ``optimal transport'' is meant here and what makes the decoder a drop-in replacement for argmax.


**Posture and orientation estimation.** 
Recovering device attitude from inertial data is classical (Madgwick, 2010). We need no such machinery: the corpus ships per-sample quaternions, so the gravity direction in the world frame is a closed-form rotation of the measured acceleration (Section 4.4).


**Sensor backbones and ensembling.** 
The members come from the convolutional and attention families standard in sensor time-series classification (Nie et al., 2023; Wu et al., 2023; Luo and Wang, 2024) plus a gradient-boosted model on sequence statistics, combined by a probability average (Huang et al., 2017). Nothing here depends on which backbones are used: Section 4.6 fixes the posterior once and every decoder consumes the same matrix, so the contribution is orthogonal to backbone engineering (Chen et al., 2021; Ismail Fawaz et al., 2019).


**Class imbalance, calibration and macro-metric remedies.** 
Class-prior logit correction (Menon et al., 2021), parametric reweighting (Cui et al., 2021) and the broader imbalance literature (He and Garcia, 2009) address the macro term through the *model* rather than the decoder; under our protocol the standard logit correction produced no improvement ($0.8720$, identical to argmax), which locates the bottleneck in group-level structure. Our decoder does depend on calibration (Guo et al., 2017), since it consumes relative log-probability differences, but a *uniform* rescaling of the cost changes no argmin, so the decoder is invariant to that form of miscalibration, verified numerically in Section 5.3.


## 3. Problem Formulation and Metric

Sequences are grouped by subject $s \in \mathcal{S}$, contributing $N_s$ sequences each; a model produces a posterior $P_i \in \Delta^{K-1}$ over $K=18$ gesture classes and the posture model produces $P^{o}_i \in \Delta^{3}$ over $O=4$ postures per sequence $i$, decoded conventionally by $\hat{y}_i = \arg\max_g P_{i,g}$. The official metric is


$$\hfone = \tfrac{1}{2}\,F_1^{\mathrm{binary}} + \tfrac{1}{2}\,F_1^{\mathrm{macro}(9)},$$

where $F_1^{\mathrm{binary}}$ collapses labels to Target (8 BFRB classes) versus Non-Target (10 classes) and $F_1^{\mathrm{macro}(9)}$ averages per-class F1 over the 8 BFRB classes plus a collapsed `non_target` class. Our metric implementation agrees with two independent recomputations to within $10^{-9}$ on every prediction set reported here.


## 4. Method


![Figure 1](figures/fig4_1_overview.png)

*Figure 1.* Overview of the decoding framework. One subject's $N_s$ sequences are scored by a six-member ensemble to give an $N_s\times18$ gesture posterior and by the posture model to give an $N_s\times4$ posture posterior. A *slot multiset* of exactly $N_s$ slots is built from the acquisition protocol — Quota-OT: one slot per protocol repetition of each gesture; OriOT: one slot per repetition of each realised (gesture, posture) pair — with cost $-\log P_{i,g}$ or $-\log P_{i,g}-\lambda\log P^{o}_{i,o}$, and one Hungarian solve returns the assignment. Right: decoded composition for one subject — argmax mis-allocates whole classes; the constrained decoders recover it.


### 4.1 Constrained assignment decoding over a slot multiset

All three decoders compared here are instances of one formulation (Figure 1). Fix a subject $s$ with row index set $\mathcal{I}_s$, $|\mathcal{I}_s| = N_s$, and a gesture posterior $P_i \in \Delta^{K-1}$ over the $K = 18$ classes for every $i \in \mathcal{I}_s$. A *slot multiset* $\mathcal{M}_s = \{m_1,\dots,m_{N_s}\}$ is a multiset of exactly $N_s$ slots in which each slot $m$ carries a gesture label $g(m)$ and, optionally, a posture label $o(m)$; it encodes everything the decoder is permitted to assume about the composition of that subject's block. Given a per-row, per-slot cost $C_{i,m}$, the decoder returns the bijection $\pi : \mathcal{I}_s \to
\mathcal{M}_s$ minimising


$$\sum_{i \in \mathcal{I}_s} C_{i, \pi(i)} ,$$

a balanced linear assignment solved exactly by the Hungarian algorithm (Kuhn, 1955) in $O(N_s^3)$. Because every slot must be filled exactly once, the column marginals are fixed by construction: the protocol enters as an *equality* constraint, so there is no Lagrange multiplier to tune, no relaxation gap, and no trade-off between fit and constraint satisfaction. Exactly two choices determine a decoder — **which** slot multiset is used and **what** the cost is; Table 1 places the three decoders we evaluate in that design space. All decode the identical posterior of Section 4.6 under identical folds, making Section 6 a controlled comparison of the decoder alone.


*Table 1.* The three decoders as instances of Eq. (2).

| Decoder | Slot multiset $\mathcal{M}_s$ | Cost $C_{i,m}$ |
|---|---|---|
| Argmax | none (rows decoded independently) | $-\log P_{i,g}$, no coupling |
| Quota-OT (Sec. 4.3) | $q_g$ copies of gesture $g$ | $-\log P_{i,g(m)}$ |
| OriOT (Sec. 4.5) | $c_{go}$ copies of pair $(g,o)$ | $-\log P_{i,g(m)} - \lambda\log P^{o}_{i,o(m)}$ |


### 4.2 Structural prior in the acquisition protocol

Every subject performs the same 18 gestures a fixed number of times — eight instances each of the 8 BFRB classes and *Text on phone*, six each of three further gestures, two each of the remaining six (102 in total; Table A3, Appendix C) — and the repetitions are split across the realised postures almost perfectly regularly.

The cell counts are equally rigid: $3{,}947$ of the $4{,}000$ realised (subject, gesture, posture) triples contain exactly two sequences and $53$ contain one (summing to $7{,}947$), and every complete subject realises exactly 51 of the $18\times4=72$ candidate pairs (Appendix C). Two properties make the prior usable at inference: it belongs to the protocol rather than to a split (re-deriving both the quota and the realised-pair set from the training portion of each fold reproduces them identically in $5/5$ folds), and applying the quota requires only $N_s$ whereas the cell-level prior additionally requires the *posture*, which the released test file does not contain — Section 4.4 shows it can be predicted, and Section 4.5 how to use the prediction without betting the decoder on it.


### 4.3 Quota-OT: gesture-level slots

The protocol fixes the multiset of gestures in a subject's block by design rather than by label statistics. We take $\qvec = (q_1,\dots,q_{18})$ to be that per-subject count vector (Table A3, Appendix C), derived from the *training* subjects of each fold and rescaled by largest remainder when a subject realises fewer than 102 sequences, so that $\sum_g q_g = N_s$ holds exactly. Quota-OT instantiates Eq. (2) with one slot per protocol repetition, $\mathcal{M}_s = \{\,g,\dots,g\ |\ q_g\ \text{copies},\
g=1,\dots,18\,\}$, and the cost $C_{i,m} = -\log P_{i,g(m)}$:


$$\max_{\{y_i\}} \ \sum_{i \in \mathcal{I}_s} \log P_{i, y_i}
  \quad \text{s.t.} \quad
  \bigl|\{ i \in \mathcal{I}_s : y_i = g \}\bigr| = q_g \ \ \forall g .$$

The problem is *balanced* precisely because $\sum_g q_g = N_s$, so it is an assignment and not a transportation problem with slack; the Hungarian algorithm (Kuhn, 1955) returns the global optimum in $O(N_s^3)$, milliseconds for $N_s = 102$.


**Relation to the winning solution.** 
The winner imposed per-label *upper bounds*; exact equality is a strictly stronger prior, justified because the count is fixed by the protocol rather than merely bounded by it, and worth $+0.0359$ H-F1 over argmax on our splits (Table 2); Appendix E quantifies what a mis-specified quota costs. What Quota-OT adds beyond the winner's decoder is therefore not the assignment itself but the exactness of the marginals and the quantification of where they come from.


**What Quota-OT cannot do — and why OriOT exists.** 
Quota-OT determines the decoded *composition* of a subject's block almost perfectly: the L1 distance between decoded and true per-class counts falls from $25.29$ under argmax to $0.405$. But within a class the assignment is still driven only by $-\log P_{i,g}$, whose value is *identical* across all $q_g$ slots of gesture $g$; Eq. (3) is therefore indifferent to *which* candidate sequence is placed in a class. With eight mutually confusable BFRB gestures each required exactly eight times, that indifference is exactly where the remaining error lives — a within-class problem that no refinement at the gesture level can address, and which needs a second attribute along which the slots can be distinguished (Sections 4.2–4.5).


### 4.4 Posture prediction from the IMU signal

The released training data contain per-sample quaternions; the test file contains the same IMU channels. Rotating the measured acceleration $\mathbf{a}_i$ by the quaternion $\mathbf{q}_i$ yields the gravity direction in the world frame, $\mathbf{g}_i = R(\mathbf{q}_i)\,\mathbf{a}_i$, which separates *how the subject is sitting* (world-frame gravity) from *how the device is strapped on* (device-frame gravity, also a feature). From 46 per-sequence summary features, a LightGBM classifier (1,500 trees, learning rate 0.04, 63 leaves, early stopping 100) reaches **92.84%** out-of-fold posture accuracy (per-fold $0.905$–$0.953$; per-class recall in Figure A2, Appendix D). Only channels present in the released test set are used, so the posture posterior is available at inference. This is not a contribution in itself — a four-way posture classifier is an easy problem — but a precondition: without it the cell-level prior of Section 4.2 is unusable, since the released test file does not contain the posture.


### 4.5 OriOT: (gesture, posture) slots with soft fusion

OriOT keeps Eq. (2) and refines the slot multiset from gestures to the (gesture, posture) cells of Section 4.2. Let $\mathcal{P} = \{(g,o)\}$ be the realised pairs with protocol count $c_{go}$ (2 in $3{,}947$ triples, 1 in 53). For subject $s$ the slot multiset $\mathcal{M}_s$ contains $c_{go}$ copies of each pair, scaled by largest remainder so that $|\mathcal{M}_s| = N_s$ exactly; pairs absent from the training-derived set are never offered as slots. The cost of assigning sequence $i$ to slot $m$ is


$$C_{i,m} \;=\; -\log P_{i, g(m)} \;-\; \lambda \, \log P^{o}_{i, o(m)},$$

where $P^{o}_{i}$ is the posture posterior of Section 4.4, and the optimal bijection is returned by one Hungarian solve. $\lambda$ is the single tunable hyper-parameter of the decoder; it is chosen nestedly (Section 5.3) and equals $0.75$ in $5/5$ folds.

Two properties matter. First, this is *not* a posture classifier bolted onto a gesture classifier: the two posteriors enter one additive cost, so either can outvote the other while the cardinality constraints stay exact. Second, $\lambda = 0$ yields the (gesture, posture) slot *structure* with no posture *evidence*, which is how Section 6.2 attributes the gain to evidence rather than to extra capacity.


**Why soft fusion rather than hard bucketing.** 
The natural alternative — partition each subject's sequences by *predicted* posture and solve a capped assignment per bucket — converts every posture error into a wrong constraint. Soft fusion instead treats the posture posterior as evidence: a confident gesture likelihood outvotes a mistaken posture term, while a gesture ambiguous between two postures is resolved by the posture term (quantified in Section 6.2).


### 4.6 The posterior being decoded

Both decoders are applied on top of a six-member probability-average ensemble (Table A2, Appendix B), fitted once out-of-fold; the resulting posterior matrix is shared by every decoder in Section 6, which changes only the decoding step and therefore isolates it.


## 5. Experimental Setup


### 5.1 Data and splits


**Data.** 
Two subjects recorded with an inverted device are excluded, consistent with published analyses of this benchmark, leaving 79 subjects and $7{,}947$ sequences (from 81 and $8{,}151$), $574{,}945$ rows $\times$ 341 columns, 18 gesture classes (8 BFRB, 10 non-target) and 7 IMU + 5 thermopile + 320 time-of-flight channels; full statistics in Table A1, Appendix A.


**Sensors.** 
The IMU provides triaxial linear acceleration, the thermopile array five infrared temperature channels, and the ToF subsystem five $8\times8$ distance grids (320 channels), with $-1$ encoding ``no sensor response''; ToF missingness, substantial and burst-like, is quantified in Appendix A.


**Splits.** 
All experiments use `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` with the **subject** as grouping variable, so no subject appears on both sides of a fold.


### 5.2 Implementation

All members use `SEED=42` and the same split. The posterior is a probability average of six members — four residual SE-CNN variants (`cnn_hier`, `m43`, `m44`, `m42`), a LightGBM on sequence-level statistics (`gbt_s`) and a convolution-free grouped Transformer (`tf42`); architectures, budgets and weights are tabulated in Appendix B. The blend weights were fitted once — during the Quota-OT stage, before OriOT existed — and are then **held fixed across all three decoders**: every row of Table 2 decodes one and the same posterior matrix under one and the same folds, so any difference is attributable to the decoder alone rather than to a posterior re-optimised for whichever decoder happened to win; the re-fitting control in Appendix B confirms it does not flatter OriOT.


### 5.3 Evaluation protocol

Every tunable object is evaluated **nestedly**: the parameter is chosen on the other four folds and applied to the held-out fold. With the posterior held fixed, the only tunable object left is $\lambda$, selected over $\lambda \in \{0.25, 0.5, 0.75, 1.0, 1.5, 2.0\}$: for each outer fold every candidate is decoded — the slot multiset always derived from the *training* subjects of that fold, so no row ever contributes to the constraint that decodes it — scored on the four training folds, and the winner applied to the held-out fold. The selection returns $\lambda=0.75$ in $5/5$ folds, and the nested estimate ($0.9416$) equals the in-place value, i.e.\ zero illusory gain; the $\lambda$ surface is flat near the optimum ($0.9403$ at $\lambda=0.5$, $0.9406$ at $\lambda=1.0$). A control with a global temperature parameter, mathematically neutral for assignment decoding, returns exactly 0, confirming the measurement framework is unbiased.


## 6. Results


### 6.1 Main results


*Table 2.* Main results under the subject-grouped five-fold protocol; all quantities dimensionless in $[0,1]$.

| Configuration (identical posterior throughout) | H-F1 | Bin.\ F1 | Macro (9) | BFRB-8 | Acc. |
|---|---|---|---|---|---|
| Argmax (unconstrained, Sec. 4.1) | 0.8720 | 0.9932 | 0.7508 | 0.7211 | 0.7980 |
| Quota-OT (Sec. 4.3), gesture quota only | 0.9079 | 0.9978 | 0.8180 | 0.7958 | 0.8592 |
| {OriOT (Sec. 4.5, $\lambda=0.75$ nested)} | **0.9416** | **0.9968** | **0.8864** | **0.8729** | **0.9061** |

Every row of Table 2 decodes the *same* posterior matrix under the *same* folds, so the differences across rows are caused by the decoder alone: OriOT improves H-F1 by $+0.0696$ over argmax and $+0.0337$ over Quota-OT. The gain lands almost entirely in the macro term of Eq. (1) — binary F1 is saturated throughout ($0.993$–$0.998$), macro F1 rises $0.751 \to 0.886$ — and is not driven by one fold: all five improve (Figure 2), by $+0.024$ to $+0.041$.


![Figure 2](figures/fig6_1_perfold.png)

*Figure 2.* Per-fold Hierarchical F1 for argmax, Quota-OT and OriOT; folds are grouped by subject. All five paired Quota-OT $\to$ OriOT differences are positive.


### 6.2 Isolating the contribution of the posture term

Table 3 separates the (gesture, posture) slot *structure* from the posture *evidence* by ablating the cost; three things follow.


*Table 3.* Decoder information content; every row decodes the identical posterior. Rows 3–7 are OriOT variants, so this is a decoder ablation.

| Decoder | Posture used | H-F1 |
|---|---|---|
| Argmax (unconstrained) | none | 0.8720 |
| Quota-OT (Sec. 4.3) | none | 0.9079 |
| OriOT slots, $\lambda=0$ (posture ignored) | structure only | 0.9082 |
| {OriOT, $\lambda=0.75$ (proposed)} | **predicted** | **0.9416** |
| OriOT with the blend re-fitted under OriOT | predicted | 0.9414 |
| OriOT, oracle posture | oracle | 0.9450 |
| Hard bucket + cap 2, oracle posture | oracle | 0.9436 |
| Hard bucket + cap 2, *predicted* posture | predicted | 0.9119 |

First, the slot structure alone is worth almost nothing ($+0.0003$ over Quota-OT): with $\lambda=0$ the posture dimension adds capacity but no information, and the entire $+0.0337$ comes from the posture *evidence* term. Second, the gain is not ensemble re-fitting: the fixed-posterior configuration ($0.9416$) is $0.0002$ *above* the re-fitted variant. Third, the oracle rows bound a perfect posture model at $+0.0034$, and the last two rows state Section 4.5's argument in numbers: the same hard-bucket decoder scores $0.9436$ with the oracle posture but $0.9119$ with the predicted one, whereas soft fusion recovers $0.9416$, retaining $96\%$ of the value of an oracle hard partition.


### 6.3 Per-class effect


![Figure 3](figures/fig6_5_perclass.png)

*Figure 3.* Per-class F1 under identical out-of-fold posteriors, ordered by the OriOT $-$ Quota-OT difference; the eight BFRB classes (left) all improve, the ten non-target classes (right) are unchanged or marginally lower.

Under identical posteriors the gains fall precisely on the BFRB classes that remain hardest after gesture-quota decoding (Figure 3): all eight improve, by $+0.043$ to $+0.106$ F1, averaging $+0.077$ — the largest gain is *Eyebrow - pull hair* ($0.688 \to 0.795$). The ten non-target classes average $-0.003$ and none loses more than $0.013$; those small losses sit in classes already above $0.96$, exactly the trade a macro metric rewards. The mechanism is visible directly in the counts: sequences misallocated per subject (L1 against the true per-class counts) fall from $25.29$ under argmax to $0.405$ under Quota-OT and $0.380$ under OriOT — allocation was already near-exact, and the posture term decides *which* sequence goes to *which* slot.


### 6.4 Robustness: how wrong can the posture be?


![Figure 4](figures/fig6_6_orisens.png)

*Figure 4.* Sensitivity to orientation-prediction error. Horizontal axis: probability that a sequence's posture label is flipped to a random other posture. Blue: OriOT with soft fusion. Orange dashed: hard bucketing given the *oracle* posture (independent of the horizontal axis). Grey dotted: Quota-OT (posture-free baseline). Shaded band: the $7.16\%$ error rate achieved by the Section 4.4 classifier.

The posture classifier of Section 4.4 predicts the four postures at $0.905$–$0.953$ per-fold accuracy (overall $0.9284$), with no class below $0.90$ recall and the errors concentrated on the two seated postures, the pair whose gesture sets overlap most (Appendix D). At that $7.16\%$ error rate (shaded band in Figure 4) OriOT lands at $0.9416$, degrading monotonically ($0.8987$ at $10\%$ error) and crossing Quota-OT at roughly $8$–$9\%$: it pays for itself whenever the posture classifier is better than ${\sim}91\%$ accurate, and stays above the oracle-constrained hard bucket ($0.9436$) up to about $1\%$ error.


### 6.5 Statistical significance

Per-fold H-F1 is $0.9078 \pm 0.0163$ under Quota-OT and $0.9416 \pm 0.0112$ under OriOT, with $5/5$ folds improved; the paired $t$-test gives $t = 11.926$, $p = 2.83\times10^{-4}$. The **paired** subject-level bootstrap — the same resampled subjects score both decoders; an unpaired interval here is about twice as wide — gives $\Delta = +0.0337$, 95% CI $[+0.0280, +0.0394]$, with $P(\Delta \le 0) = 0$ (0 of $B = 4{,}000$ replicates). Decoding is invariant to the fold-split seed because grouped splitting keeps subjects whole; the full battery, including the Wilcoxon floor at $n=5$ and the per-decoder CIs, is Table A4, Appendix D.


### 6.6 Ablations

Under leave-one-member-out every member contributes non-negatively except `m42`, whose removal is worth $+0.0006$; the largest drop is $-0.0112$ (`cnn_hier`), so the decoder does not erase differences in member quality. Since members and weights are shared by all three decoders, this characterises the *posterior* rather than the decoder (Table A5, Appendix D, which also lists the further directions tested and rejected under the same protocol: hard bucketing by predicted posture, per-class logit bias, rank averaging, assignment-level voting and a metric-aligned assignment cost).


**Computational cost.** 
Decoding all 79 subjects takes **61–94ms** in total ({7.7–11.9$\mu$s per sequence}) on a single CPU core, including slot construction; the posture model adds one LightGBM inference per sequence, so OriOT adds no meaningful inference cost and no retraining.


### 6.7 Positioning against published methods

Table A6 (Appendix D) separates external references — a public single model at $0.8813$ out-of-fold and the third-place solution at $0.8970$ CV, both comparable in protocol — from the three decoders of this work; Quota-OT already sits above every comparable external reference, so the ladder $0.8720 \to 0.9079 \to 0.9416$ is not a race against weak baselines. We do **not** claim a margin over the competition winner: $0.886193$ is a private-leaderboard score on different subjects and $0.9416$ a local CV score; the one team publishing both for one method reported CV $0.897$ against private LB $0.852$, and discounting ours by that gap gives ${\approx}\,0.897$, inside the extrapolation's uncertainty.


## 7. Discussion


### 7.1 Why the posture term helps

After gesture-quota decoding the residual errors are confusions the quota cannot separate: the question is no longer *how many* but *which*, and the hardest are between gestures performed in different postures (pulling an eyebrow versus pinching a cheek versus scratching the neck). The posture posterior is near-orthogonal evidence for exactly these — it is computed from the gravity direction, which the members' short temporal kernels do not reliably exploit — and folding it into the assignment resolves the ambiguity collectively, while the exact cardinality constraints stop any class from being over- or under-filled. Soft fusion dominates hard bucketing for the same reason ensembling dominates hard prediction: a hard partition turns each 7% posture error into a wrong constraint, whereas a likelihood term is outvoted when the gesture evidence is strong.


### 7.2 Limitations

1. **One cross-validation split, used repeatedly and sequentially.** The members, the blend weights and both decoders were all developed on this same five-fold split. Holding the posterior fixed removes the *ensemble*-selection confound and the nested protocol removes the *parameter*-selection bias, but neither removes *method*-selection (winner's-curse) bias; $0.9416$ is an estimate on this split, and the bootstrap interval cannot undo it.

2. **Both decoders are ours.** Quota-OT is not an external reference point, so the $0.9079 \to 0.9416$ step is an internal comparison — made as auditable as we can (identical posterior, identical folds, one nestedly chosen parameter, a re-fitting control worth $-0.0002$), but the external anchors in Table A6 remain the only independent points of reference.

3. **Extrapolation of the protocol.** OriOT assumes unseen subjects follow the same acquisition protocol — exactly true for all complete training subjects, unverifiable on test subjects. Figure 4 and Appendix E bound violations expressed as posture error and gesture-count corruption respectively; both are measured under Quota-OT, and neither speaks to a test set whose protocol itself differs.

4. **Dependence on posterior calibration.** The decoder relies on relative log-probability differences; the sharpest member required weight reduction under both Quota-OT and OriOT.

5. **Streaming evaluation.** The official gateway streams test sequences in a **randomised per-run order**, so a decoder requiring the full per-subject count $N_s$ up front is not literally implementable online; buffering a subject's sequences until its count stabilises recovers both the quota and the cell prior. All reported numbers assume the offline setting.

6. **Scope.** The approach requires the evaluation unit to be groupable into blocks with known (class, context) composition; it complements rather than substitutes for better architectures.



## 8. Conclusion

For protocol-driven sensor benchmarks, the acquisition protocol determines far more of the answer than per-row decoding uses. We cast constrained decoding as one balanced assignment per subject over a *slot multiset* derived from that protocol and studied two slot structures under a single shared posterior: exact gesture quotas (Quota-OT, H-F1 $0.8720 \to 0.9079$) and the realised (gesture, posture) cells, each containing exactly two sequences (OriOT, $\to \mathbf{0.9416}$). Moving between them required showing that the posture — absent from the released test file — is recoverable from the IMU signal at 92.8% accuracy, and then using it as evidence rather than as a partition. OriOT improves all 8 BFRB classes and all 5 folds, survives nested selection and a paired subject-level bootstrap ($\Delta = +0.0337$, 95% CI $[0.0280, 0.0394]$), and re-fitting the ensemble changes the number by $-0.0002$: the gain belongs to the decoder. Decoder-level use of experimental-design knowledge — including context variables the test set does not contain but the signal does — deserves attention alongside the pursuit of stronger architectures.


## Reproducibility Statement

The benchmark data are released publicly by the competition organisers and are used unmodified. Every number in this paper is produced by scripts `stage1_*`–`stage6h_*` in the project root and is persisted to {outputs/stage*/{*}.json}; the main results of Table 2 and Table 3 come from `outputs/stage6/stage6h_freeze.json` and `stage6h_freeze_pred.npy`, and the ablation of Table A5 (Appendix D) from `stage6h_loo.json`. All member models use `SEED=42` and the identical `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` split grouped by subject; the label and grouping vectors are hash-checked to be bit-identical across all member artefacts. The decoder itself is deterministic and depends on no random seed: it is one call to `scipy.optimize.linear_sum_assignment` per subject, and we verified that its output is invariant to the fold-split seed (`random_state` $\in \{0,1,7,42,2024\}$). Hyper-parameters are given in Section 4.4 (posture model: 1{,}500 trees, learning rate 0.04, 63 leaves, early stopping 100, 46 features) and Section 5.3 ($\lambda \in \{0.25, 0.5, 0.75, 1.0, 1.5, 2.0\}$, selected nestedly). No result in this paper was obtained from a leaderboard submission.


## Ethics Statement

This work uses only the publicly released CMI competition corpus, in which identities are anonymised to subject identifiers and no medical records are provided. BFRBs are clinically significant behaviors, but the models here are research prototypes for benchmark classification: their outputs are not diagnoses, and nothing in this paper is intended for clinical use. The protocol-level prior we exploit is a property of the acquisition design rather than of individual subjects, and no per-subject behavioral profile is inferred beyond the competition labels.


## LLM Disclosure

All experiments, data processing and analyses were designed and executed by the author. Large language models were used as writing and engineering assistants — for polishing prose, for {} formatting, and for help with boilerplate analysis scripts. Every scientific decision, every reported number, and the final text were reviewed by the author, who takes full responsibility for the content.


## References

- Chen, K., Zhang, D., Yao, L., Guo, B., Yu, Z., and Liu, Y. (2021). Deep learning for sensor-based human activity recognition: Overview, challenges, and opportunities. *ACM Computing Surveys*, 54(4), 1-40.
- Cui, J., Zhong, Z., Liu, S., Yu, B., and Jia, J. (2021). Parametric contrastive learning. *IEEE/CVF International Conference on Computer Vision (ICCV)*, 715-724.
- Cuturi, M. (2013). Sinkhorn distances: Lightspeed computation of optimal transport. *Advances in Neural Information Processing Systems (NeurIPS)*, 26, 2292-2300.
- Frogner, C., Zhang, C., Mobahi, H., Araya, M., and Poggio, T. A. (2015). Learning with a Wasserstein loss. *Advances in Neural Information Processing Systems (NeurIPS)*, 28.
- Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On calibration of modern neural networks. *International Conference on Machine Learning (ICML)*, 70, 1321-1330.
- He, H. and Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering*, 21(9), 1263-1284.
- Huang, G., Li, Y., Pleiss, G., Liu, Z., Hopcroft, J. E., and Weinberger, K. Q. (2017). Snapshot ensembles: Train 1, get M for free. *International Conference on Learning Representations (ICLR)*.
- Ismail Fawaz, H., Forestier, G., Weber, J., Idoumghar, L., and Muller, P. (2019). Deep learning for time series classification: A review. *Data Mining and Knowledge Discovery*, 33(4), 917-963.
- Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly*, 2(1--2), 83-97.
- Luo, D. and Wang, X. (2024). ModernTCN: A modern pure convolution structure for general time series analysis. *International Conference on Learning Representations (ICLR)*.
- Madgwick, S. (2010). An Efficient Orientation Filter for Inertial and Inertial/Magnetic Sensor Arrays. *University of Bristol*.
- Menon, A. K., Jayasumana, S., Rawat, A. S., Jain, H., Veit, A., and Kumar, S. (2021). Long-tail learning via logit adjustment. *International Conference on Learning Representations (ICLR)*.
- Mensch, A. and Blondel, M. (2018). Differentiable dynamic programming for structured prediction and attention. *International Conference on Machine Learning (ICML)*, 80.
- Niculae, V., Martins, A. F. T., Blondel, M., and Cardie, C. (2018). SparseMAP: Differentiable sparse structured inference. *International Conference on Machine Learning (ICML)*, 80.
- Nie, Y., Nguyen, N. H., Sinthong, P., and Kalagnanam, J. (2023). A time series is worth 64 words: Long-term forecasting with transformers. *International Conference on Learning Representations (ICLR)*.
- Peyré, G. and Cuturi, M. (2019). Computational optimal transport: With applications to data science. *Foundations and Trends in Machine Learning*, 12(4--5), 354-607.
- Tang, X., Rahmanian, H., Shavlovsky, M., Thekumparampil, K. K., Xiao, T., and Ying, L. (2025). A Sinkhorn-type algorithm for constrained optimal transport. *International Conference on Learning Representations (ICLR)*.
- Tsochantaridis, I., Joachims, T., Hofmann, T., and Altun, Y. (2005). Large margin methods for structured and interdependent output variables. *Journal of Machine Learning Research*, 6, 1453-1484.
- Wang, H., Li, Z., Li, H., Chen, X., Gong, M., Chen, B., and Chen, Z. (2025). Optimal transport for time series imputation. *International Conference on Learning Representations (ICLR)*.
- Wu, H., Hu, T., Liu, Y., Zhou, H., Wang, J., and Long, M. (2023). TimesNet: Temporal 2D-variation modeling for general time series analysis. *International Conference on Learning Representations (ICLR)*.

## A. Dataset and sensor detail


*Table A1.* Dataset statistics; unit given per row.

| Quantity | Value | Unit |
|---|---|---|
| Training rows | 574,945 | rows |
| Training columns | 341 | columns |
| Sequences | 8,151 | sequences |
| Subjects | 81 | subjects |
| Subjects retained after removing inverted-device subjects | 79 | subjects |
| Sequences retained | 7,947 | sequences |
| Sequences per subject (min / median / max) | 51 / 102 / 102 | sequences |
| Samples per sequence (min / median / max) | 29 / 59 / 700 | samples |
| Gesture classes / BFRB (Target) / Non-target | 18 / 8 / 10 | classes |
| IMU / thermopile / time-of-flight channels | 7 / 5 / 320 | channels |

The ToF subsystem is the least reliable modality and the one most often dropped by published solutions. We quantify it over a representative sequence: $41.9\%$ of its 320 ToF channels carry the $-1$ sentinel (the worst of the five sensors contributes 50.8%). Because the missingness is burst-like — whole frames drop out rather than individual pixels — it must be measured over the entire 320-channel block; measuring a single pixel of a single sensor understates it by more than a factor of two.


## B. Ensemble members


*Table A2.* Ensemble members. ``Budget'' is the training budget; ``weight'' is the frozen probability-average weight. The blend renormalises by the sum of the weights ($1.15$), so the effective convex weights are $0.48 / 0.17 / 0.13 /
0.09 / 0.09 / 0.04$; only the ratios matter — a per-row constant in the cost leaves an assignment optimal and leaves argmax unchanged, so the normalisation is immaterial to every decoder in this paper.

| Member | Architecture | Budget | Weight |
|---|---|---|---|
| `cnn_hier` | Residual SE-CNN, hierarchical head | 160 | 0.55 |
| `m43` | Residual SE-CNN, seed family | 180 | 0.20 |
| `gbt_s` | LightGBM on sequence-level statistics | 600 | 0.15 |
| `m44` | Residual SE-CNN, seed family | 180 | 0.10 |
| `tf42` | Convolution-free grouped Transformer | 180 | 0.10 |
| `m42` | Residual SE-CNN, seed family | 180 | 0.05 |

The weights in Table A2 are fitted once and then shared by every decoder in the paper; the weight column is therefore not a decoder hyper-parameter. As a control we also re-fit the weights *under* OriOT by coordinate ascent (step 0.05, three rounds): `m42` falls to zero and the result is $0.9414$, $0.0002$ *below* the frozen configuration, which is why Section 5 reports the frozen one.


## C. Structural prior at the cell level


*Table A3.* Structure of the acquisition protocol. Top block: per-subject gesture quota (unit: instances per subject), derived from the training corpus; at inference only $N_s$ is needed. Bottom block: cell-level structure — a ``triple'' is a (subject, gesture, posture) combination with at least one sequence.

| Gesture group | Instances | # classes | Subtotal |
|---|---|---|---|
| 8 BFRB classes + *Text on phone* | 8 | 9 | 72 |
| *Pull air toward your face*, *Wave hello*, *Write name in air* | 6 | 3 | 18 |
| Remaining 6 non-target classes | 2 | 6 | 12 |
| **Total** |  | **18** | **102** |
| {4}{l}{*Cell-level structure*} |  |  |  |
| Realised triples with exactly 2 sequences | {3}{r}{3,947} |  |  |
| Realised triples with exactly 1 sequence | {3}{r}{53} |  |  |
| Total sequences | {3}{r}{7,947 \ ($=3{,}947\times2+53$)} |  |  |
| Realised (gesture, posture) pairs per complete subject | {3}{r}{51 of 72} |  |  |
| Subjects realising exactly 51 pairs | {3}{r}{76 of 79} |  |  |


![Figure A1](figures/fig4_3_cells.png)

*Figure A1.* Mean sequences per (gesture, posture) cell over subjects realising the pair. Blue: realised cells (mean 2.0); grey dash: pair never performed by any subject. Each gesture is performed in a fixed subset of the four postures, at exactly two repetitions each.

Section 4.2 uses these two artefacts to support the claim that the protocol fixes not merely the gesture quota but the (gesture, posture) cell counts.


## D. Additional results


### D.1 The posture classifier


![Figure A2](figures/fig6_7_oriacc.png)

*Figure A2.* Posture classifier: per-class recall (out-of-fold; $n$ = sequences per class). Overall accuracy 0.9284. Recall is above 0.90 in every class.


### D.2 Per-class effect

Figure 3 (main text) plots the per-class effect; the exact values underlying it are, for the eight BFRB classes (argmax / Quota-OT / OriOT): *Eyebrow - pull hair* $0.5794/0.6881/0.7945$, *Cheek - pinch skin* $0.6761/0.7540/0.8530$, *Eyelash - pull hair* $0.6109/0.7271/0.8205$, *Neck - pinch skin* $0.6803/0.7576/0.8510$, *Neck - scratch* $0.7549/0.7968/0.8750$, *Forehead - pull hairline* $0.7826/0.8590/0.9135$, *Above ear - pull hair* $0.8182/0.8796/0.9287$, *Forehead - scratch* $0.8659/0.9038/0.9471$. Among the ten non-target classes the largest movement is *Write name in air* ($0.9818 \to 0.9687$); four classes are exactly unchanged.


### D.3 Test battery for the main comparison


*Table A4.* Significance and stability of the main result (OriOT, nested $\lambda$, vs. Quota-OT; identical fixed posterior, identical folds).

| Statistic | Value |
|---|---|
| Per-fold mean $\pm$ s.d. (Quota-OT) | $0.9078 \pm 0.0163$ |
| Per-fold mean $\pm$ s.d. (OriOT) | $0.9416 \pm 0.0112$ |
| Paired $t$-test (5 folds) | $t = 11.926$, $p = 2.83\times10^{-4}$ |
| Wilcoxon signed-rank | $p = 0.0625$ (floor at $n=5$) |
| Folds improved | $5/5$ |
| Subject-level bootstrap 95% CI (Quota-OT) | $[0.8965, 0.9189]$ |
| Subject-level bootstrap 95% CI (OriOT) | $[0.9301, 0.9524]$ |
| **Paired bootstrap** $\Delta$, 95% CI ($B=4{,}000$) | $\mathbf{+0.0337\ [+0.0280, +0.0394]}$ |
| $P(\Delta \le 0)$ under paired bootstrap | $0.0000$ (0 of 4,000 replicates) |


### D.4 Leave-one-member-out and rejected directions


*Table A5.* Auxiliary ablations under the same fixed-posterior protocol. Top block: leave-one-member-out under OriOT; $\Delta$ is relative to the full ensemble ($0.9416$, $\lambda=0.75$). The member set and weights are those of the fixed posterior shared by all decoders, so this block characterises the posterior, not the decoder. Bottom block: decoding directions tested and rejected, $\Delta$ relative to OriOT.

| Configuration | H-F1 | $\Delta$ |
|---|---|---|
| Full ensemble (posterior fixed) | 0.9416 | 0.0000 |
| without `m43` | 0.9412 | $-0.0004$ |
| without `m44` | 0.9405 | $-0.0011$ |
| without `tf42` | 0.9402 | $-0.0014$ |
| without `gbt_s` | 0.9363 | $-0.0053$ |
| without `cnn_hier` | 0.9304 | $-0.0112$ |
| without `m42` | 0.9422 | $+0.0006$ |
| {3}{l}{*Rejected directions*} |  |  |
| Hard bucketing by *predicted* posture | — | $-0.0297$ |
| Per-class logit bias (nested) | — | $-0.0022$ |
| Rank averaging | — | $-0.0013$ |
| Assignment-level voting | — | $-0.0090$ |
| Metric-aligned assignment cost | — | $-0.0114$ |


### D.5 Positioning against published methods


*Table A6.* Positioning. External references are listed above the rule, the three decoders of this work below it. The protocol column is essential: cross-validation and leaderboard scores are not interchangeable — every row of the lower block is a local 5-fold grouped CV number on the same posterior.

| Reference | H-F1 | Evaluation protocol |
|---|---|---|
| Public single model, OOF *(external)* | 0.8813 | OOF CV |
| TheoViel, 3rd place, full modality *(external)* | 0.8970 | CV |
| Competition winner *(external)* | 0.886193 | Private LB (**not comparable**) |
| Argmax *(this work)* | 0.8720 | 5-fold grouped CV |
| Quota-OT *(this work)* | 0.9079 | 5-fold grouped CV |
| **OriOT *(this work)*** | **0.9416** | 5-fold grouped CV |


## E. Robustness to a mis-specified slot multiset

Section 6 bounds the cost of posture error. This section bounds the complementary failure: the slot multiset itself is wrong. All numbers below are computed with the Quota-OT decoder on the same fixed posterior; the OriOT analogue of Table A7 is not measured and is left as future work.


*Table A7.* Sensitivity of Quota-OT to a mis-specified slot multiset. Top block: the quota vector is replaced by the stated alternative (argmax $= 0.8720$). Bottom block: the quota is randomly permuted across gestures for a fraction $\rho$ of subjects (mean $\pm$ s.d. over seeds).

| Slot multiset | H-F1 |
|---|---|
| Exact protocol quota $\{2, 6, 8\}$ (proposed) | 0.9079 |
| Quota derived per subject from the true labels (oracle) | 0.9090 |
| Uniform quota, $102/18$ per class | 0.7809 |
| Swap the quota of the 8-instance and 6-instance groups | 0.8480 |
| Swap the quota of the 2-instance and 4-instance groups | 0.8469 |
| $\rho = 0$ (proposed) | $0.9079 \pm 0.0000$ |
| $\rho = 0.10$ | $0.8927 \pm 0.0015$ |
| $\rho = 0.25$ | $0.8703 \pm 0.0021$ |
| $\rho = 0.50$ | $0.8299 \pm 0.0039$ |
| $\rho = 0.75$ | $0.7877 \pm 0.0066$ |
| $\rho = 1.00$ | $0.7464 \pm 0.0074$ |

Two readings matter. First, the quota has to be attached to the *right* gesture: a placebo in which the quota vector is permuted across the 18 classes gives $0.7429 \pm 0.0502$ (min $0.6377$, max $0.8194$, $n=20$ permutations) against $0.9079$ for the correct assignment — a gap of $0.165$, so the gain is not an artefact of merely imposing a count. Second, degradation is graceful: Table A7 crosses the unconstrained argmax baseline ($0.8720$) at about $\rho \approx 0.2$ of subjects with a corrupted quota, and even with every quota wrong the decoder stays far above the uniform-quota variant ($0.7809$). The decoder is also near-exact on the training distribution: $75$ of $79$ subjects ($94.9\%$) get a decoded composition that matches the truth exactly, $96.2\%$ within an L1 distance of 2, and the derived quota agrees with the label-derived oracle quota on $99.62\%$ of sequences, leaving only $0.0011$ of headroom to the oracle ($0.9090$).
