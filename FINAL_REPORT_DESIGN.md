# Source Influence After Context Compression

**Frozen Deletion, Effect Rescaling, and the Limits of Attribution Fidelity**

Final research report · 28 November 2026

## 1. Overview

The project establishes that the source-removal protocol materially changes attribution fidelity under context compression. The broad unscaled improvement replicates across the tested readers and selectors, but development-only effect rescaling substantially narrows it. The final evidence supports a conditional protocol advantage rather than a universally faithful attribution method, a pairing-specific training breakthrough, or a demonstrated answer-quality or efficiency improvement.

In the four-reader generalization study, frozen deletion lowered unscaled source-effect MAE in all six primary dataset–selector comparisons at a 512-token budget. The reductions were 20.8–26.8% for BM25 and 10.6–13.3% for extractive RECOMP. The prospective fresh-cohort study then evaluated development-only effect rescaling on two fixed readers and two datasets. At 512 tokens, three of four rescaled comparisons favored frozen deletion against both recomputation and zero prediction. MuSiQue BM25 remained inconclusive. Consequently, both predefined all-settings acceptance criteria were unmet.

The final result is a replicated intervention-protocol effect with a limited rescaling-robust advantage. It is not evidence of improved answer accuracy, uniquely correct causal source credit, or a pairing-specific training benefit. All 32 final GPU shards, both model smokes and the frozen final analysis completed successfully. There are no pending final-study result cells.

## 2. Introduction

Context compression shortens the information supplied to a language model. In an extractive system, a selector chooses sentences from a larger collection of passages and packs them into a limited memory. This changes both the evidence available for answering and the information available for auditing the answer.

A source-deletion audit measures how a fixed answer's score changes when one source is removed. In the full-context setting, the operation removes that source from the supplied passages. A compressed pipeline introduces another choice: remove its selected chunks from the existing memory, or run selection and packing again. Repeated selection may introduce new chunks, displace surviving chunks or change their positions.

For example, original notes may contain sources A and B. Removing A without replacement leaves B. Repacking may instead leave B and add information from C. Both operations remove A, but they change different model inputs. The question is whether either operation more closely reproduces deletion effects in the full context.

The full-context effect is a declared reference rather than ground-truth reasoning. A source can support an answer without receiving a large deletion effect, particularly when other passages or the model's stored knowledge supply the same information. Source influence and answer correctness are therefore evaluated separately.

## 3. Related Work

ContextCite studies the contribution of supplied context to generated responses [1](https://arxiv.org/abs/2409.00729). AttriBoT approximates leave-one-out influence using caching, hierarchical attribution and proxy models [2](https://arxiv.org/abs/2411.15102). These methods establish the attribution setting and important efficiency baselines. The present results do not establish an efficiency advantage over an optimized AttriBoT implementation.

RECOMP provides extractive and abstractive compressors for retrieval-augmented language models [3](https://arxiv.org/abs/2310.04408). This study uses its released extractive sentence scorer with a source-aware packing adapter. The Attribution–Compression Frontier evaluates citation support against compressed text and retrieved source spans [5](https://arxiv.org/abs/2609.14245). Citation support differs from the fixed-answer likelihood effects measured here.

Intervention choice is also an established concern. ICE shows that explanation evaluations depend on removal and replacement operators [4](https://arxiv.org/abs/2603.18579). Related tool-space work directly compares deleting recorded evidence with rerunning a tool chain [6](https://arxiv.org/abs/2609.34151). Local deletion versus re-execution is not a new distinction in general. The contribution here is a controlled comparison for budgeted evidence selection, with common answer targets and replication across fixed readers, benchmarks and selectors.

## 4. Method

### Reference measurement

For each question, the reader generates an answer from the full source context. Those answer tokens remain fixed throughout the attribution measurements, even when they do not match the dataset answer. A source effect is the difference in their mean token log probability before and after source removal. The full-context effect provides the reference.

Absolute differences between compressed and reference effects are averaged over source deletions within a question and then over questions. Lower mean absolute error (MAE) indicates closer agreement with the reference. Singleton deletions define the main metric; two predetermined source-pair deletions per question provide a secondary diagnostic.

### Deletion policies

Both compressed protocols begin with identical factual memory for a given selector. Frozen deletion removes the selected chunks owned by the deleted source. Recomputed deletion removes the source from the candidate pool and repeats the relevant selection and packing operations. Their original compressed score is therefore shared.

![Source-removal measurements. Each row compares the same answer before and after the indicated operation. The two compressed protocols share their original memory and factual score.](figures/report/method_flow.png)

**Figure 1.** Source-removal measurements. Each row compares the same answer before and after the indicated operation. The two compressed protocols share their original memory and factual score.

BM25 has three evaluated policies: frozen deletion, repacking under the original candidate ranking, and repacking after refitting the ranking. The intermediate policy separates fixed-ranking refill from the additional ranking refit. Extractive RECOMP scores sentences independently; its recomputed policy repacks surviving candidates without a corpus-dependent ranking refit.

A source with no selected chunks has exactly zero frozen effect. This does not establish that its full-context influence is zero. A recomputation effect is not automatically spurious either: it may be appropriate for a system-removal question in which selection is intended to run again.

### Execution and uncertainty

The main study uses pinned model revisions, FP32 reader and encoder weights, forced math attention, disabled TF32 and explicit causal masks. Repeated factual scores and sampled re-executed raw-deletion endpoints are checked before results are interpreted. Main intervals bootstrap question identities after averaging paired error differences across the four fixed readers. Shared questions across readers are not independent observations.


### Formal target and development-only rescaling

Let $C$ denote the supplied sources, $D_i C$ remove source $i$, and $y=(y_1,\ldots,y_T)$ be the fixed answer generated from the raw factual context. The question and chat template are held fixed. Define

$$
s_\theta(y;C)=\frac{1}{T}\sum_{t=1}^{T}\log p_\theta(y_t\mid C,y_{<t}),\qquad
\delta_i^{\mathrm{raw}}=s_\theta(y;C)-s_\theta(y;D_iC).
$$

For selector $S_b$ with token budget $b$, frozen removal $F_i$ retains surviving factual chunks, while recomputation applies selection to the surviving source pool:

$$
\delta_i^{F}=s_\theta(y;S_b(C))-s_\theta(y;F_i(S_b(C))),\qquad
\delta_i^{R}=s_\theta(y;S_b(C))-s_\theta(y;S_b(D_iC)).
$$

The primary error first averages singleton absolute discrepancies within a question and then averages questions. A separate nonnegative scale is fitted for each reader, dataset, budget and policy:

$$
\widehat\alpha_p=\arg\min_{\alpha\geq0}\frac{1}{|\mathcal D_{\mathrm{dev}}|}
\sum_{q\in\mathcal D_{\mathrm{dev}}}\frac{1}{n_q}\sum_{i=1}^{n_q}
\left|\alpha\delta_{qi}^{p}-\delta_{qi}^{\mathrm{raw}}\right|.
$$

The weighted-median solution permits shrinkage, zero prediction and upscaling; it does not constrain the coefficient to be at most one. No test effects are used to fit coefficients. Fitting uses raw-context development effects, so it is not a cost-free deployment procedure or language-model probability calibration. A positive scalar changes magnitudes without improving source ordering.

## 5. Experiments and Results

### 5.1 Experimental history

| Experiment | Scope | Final interpretation |
| --- | --- | --- |
| Replay prototype | 120 mixed cases; 12 online checks | No established efficiency win over cheap source-ID tracing. |
| Source-local abstractive compression | Early development profiles | No demonstrated advantage over strong lexical selection. |
| Anchored paired-effect training | Three matched-state seeds; 96 development questions | No reliable pairing-specific advantage over unpaired supervision. Earlier unmatched warm-up comparison was confounded. |
| FP32 budget frontier | Hotpot 96; MuSiQue 32 per reader | Larger budgets helped Hotpot, not consistently MuSiQue. |
| Position/replacement diagnostics | Two readers; two benchmarks; 24 questions each | Numerical-equivalence gate failed in 3/1,440 deletions; no accepted pure mechanism claim. |
| Hotpot selection and RECOMP follow-up | Same 400 questions; two readers | Fixed-ranking refill and additional BM25 refitting both raised unscaled error; their relative dominance was unresolved. |
| Four-reader generalization | 840 questions; 3,360 reader–question evaluations; 512 tokens | All six primary unscaled reader-average contrasts favored frozen deletion. |
| Fresh rescaling and budgets | 644 new questions; 1,288 reader–question evaluations; four budgets | Complete: 32/32 shards. Three of four primary rescaled cells favorable; both all-settings criteria unmet. |

Earlier adaptive development experiments, reused Hotpot follow-ups, and prospective fresh cohorts retain separate evidential status. Their measurements are not pooled into a single independent confirmation count. Across the two principal matrices there are 4,648 reader–question evaluations; this includes repeated readers, reused Hotpot questions and fresh-study development examples, and is not a count of independent held-out observations.

### 5.2 Four-reader generalization at 512 tokens

The fixed readers are Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3 and Qwen2.5-14B-Instruct, spanning three model families. The cohorts contain HotpotQA 400, MuSiQue 240 and 2Wiki 200 questions: 840 questions and 3,360 reader–question evaluations. Hotpot is a reused replication cohort. Both selectors use the same 512-token answerer-position cap.

| Dataset | Selector | Frozen MAE | Recomputed MAE | Reduction | Paired 95% CI |
| --- | --- | --- | --- | --- | --- |
| Hotpot (400) | BM25 | 0.4705 | 0.6346 | 25.9% | [-0.2308, -0.1116] |
| Hotpot (400) | RECOMP | 0.5018 | 0.5785 | 13.3% | [-0.1074, -0.0499] |
| MuSiQue (240) | BM25 | 0.2816 | 0.3847 | 26.8% | [-0.1450, -0.0694] |
| MuSiQue (240) | RECOMP | 0.2791 | 0.3209 | 13.0% | [-0.0565, -0.0282] |
| 2Wiki (200) | BM25 | 0.4307 | 0.5440 | 20.8% | [-0.1739, -0.0606] |
| 2Wiki (200) | RECOMP | 0.4292 | 0.4799 | 10.6% | [-0.0954, -0.0137] |

**Table 1.** Four-reader mean singleton MAE before effect rescaling. The paired interval is for frozen-minus-recomputed error. All six primary intervals favor frozen deletion. Reductions are ratios of averaged MAEs, not averages of percentages.

![Four-reader unscaled results](figures/report/completed_results.png)

**Figure 2.** The original four-reader study. Negative paired differences favor frozen deletion; the zero vertical line indicates equal protocol error, not zero-effect prediction. The numerical appendix contains all per-reader errors, paired contrasts, source-pair results, answer F1 and ranking diagnostics.

### 5.3 Fresh-cohort rescaling study

The new cohorts contain MuSiQue 324 questions (84 development, 240 held-out test) and 2Wiki 320 (80 development, 240 held-out test). Normalized questions were excluded against the project's existing data before selection. Source-document overlap, pretraining overlap and complete selector-training overlap were not audited. The two fixed readers, Qwen7 and Mistral7, were evaluated at 256, 512, 1024 and 2048 tokens. The resulting 1,288 reader–question evaluations include 328 development and 960 held-out evaluations; the 5,152 repeated budget configurations are not independent samples.

![Development-only effect rescaling](figures/report/calibration_flow.png)

**Figure 3.** Development-only scale fitting and held-out evaluation in the completed study. Model parameters remain unchanged.

| Reader | Dataset | Shards | Development | Held-out test | Status |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | MuSiQue | 8/8 | 84 | 240 | Complete |
| Qwen2.5-7B | 2Wiki | 8/8 | 80 | 240 | Complete |
| Mistral7B-v0.3 | MuSiQue | 8/8 | 84 | 240 | Complete |
| Mistral7B-v0.3 | 2Wiki | 8/8 | 80 | 240 | Complete |

**Table 2.** Final completion. Both smokes, all 32 full GPU shards, the intermediate MuSiQue review and final review succeeded. Planned prelimit checkpoint requeues resumed completed questions; no unresolved process failures were found. Frozen source, runtime and cohort checks passed.

| Dataset | Selector | Unscaled frozen | Unscaled recomputed | Reduction | Rescaled frozen | Rescaled recomputed | Reduction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MuSiQue | BM25 | 0.31367 | 0.42934 | 26.94% | 0.22287 | 0.22404 | 0.52% |
| MuSiQue | RECOMP | 0.26076 | 0.32320 | 19.32% | 0.21936 | 0.22380 | 1.98% |
| 2Wiki | BM25 | 0.42276 | 0.51610 | 18.09% | 0.38082 | 0.42045 | 9.43% |
| 2Wiki | RECOMP | 0.40243 | 0.47215 | 14.77% | 0.37943 | 0.42603 | 10.94% |

**Table 3.** Same-cohort unscaled and rescaled error at the primary 512-token budget, averaged across the two fixed readers. Rescaling sharply reduces the apparent MuSiQue advantage. The remaining relative reductions are 0.52% BM25 and 1.98% RECOMP on MuSiQue, versus 9.43% BM25 and 10.94% RECOMP on 2Wiki. The 0.52% point reduction is not statistically conclusive.

| Dataset | Selector | Frozen − recomputed MAE [95% CI] | Frozen − zero MAE [95% CI] | Cell-level result |
| --- | --- | --- | --- | --- |
| MuSiQue | BM25 | -0.00117 [-0.00519, 0.00317] | -0.00132 [-0.00543, 0.00310] | Inconclusive |
| MuSiQue | RECOMP | -0.00444 [-0.00659, -0.00236] | -0.00483 [-0.00707, -0.00260] | Supported |
| 2Wiki | BM25 | -0.03963 [-0.06523, -0.01332] | -0.05216 [-0.08958, -0.01403] | Supported |
| 2Wiki | RECOMP | -0.04661 [-0.06804, -0.02630] | -0.05356 [-0.07770, -0.02970] | Supported |

**Table 4.** Prespecified two-reader primary contrasts. Values are paired mean differences with two-sided 95% stratified question-bootstrap intervals. Negative values favor frozen deletion. Intervals condition on fitted scales and the fixed readers. MuSiQue BM25 includes zero against both comparators. The other three cells favor frozen deletion against recomputation and zero prediction.

The H1 criterion required all four rescaled frozen-minus-recomputed upper interval bounds below zero. H2 separately required all four frozen-minus-zero upper bounds below zero. **Both global criteria were unmet.** Favorable individual cells are conditional findings, not a replacement acceptance rule.

![Unscaled and rescaled contrasts on the same fresh cohorts](figures/report/rescaling_results.png)

**Figure 4.** Primary contrasts before and after development-only rescaling, using identical fresh test questions. Rescaled intervals are narrower than unscaled intervals, but MuSiQue BM25 still crosses zero. Horizontal scales differ between panels and are explicitly labelled.

| Reader | Dataset | BM25 rescaled reduction | RECOMP rescaled reduction |
| --- | --- | --- | --- |
| Qwen2.5-7B | MuSiQue | -0.29% | 2.02% |
| Qwen2.5-7B | 2Wiki | 11.82% | 9.36% |
| Mistral7B-v0.3 | MuSiQue | 2.11% | 1.92% |
| Mistral7B-v0.3 | 2Wiki | 6.52% | 12.97% |

**Table 5.** Per-reader descriptive rescaled reductions at 512 tokens. A two-reader average result does not establish that every individual-reader interval excludes zero.

### 5.4 Budgets and absolute fidelity

| Dataset | Budget | BM25 frozen − recomputed [95% CI] | RECOMP frozen − recomputed [95% CI] | BM25 frozen − zero [95% CI] | RECOMP frozen − zero [95% CI] |
| --- | --- | --- | --- | --- | --- |
| MuSiQue | 256 | 0.00658 [-0.00375, 0.01667] | 0.01136 [0.00083, 0.02296] | 0.00657 [-0.00382, 0.01670] | 0.01280 [0.00187, 0.02464] |
| MuSiQue | 512 | -0.00117 [-0.00519, 0.00317] | -0.00444 [-0.00659, -0.00236] | -0.00132 [-0.00543, 0.00310] | -0.00483 [-0.00707, -0.00260] |
| MuSiQue | 1024 | -0.00262 [-0.00488, -0.00017] | 0.00109 [-0.01050, 0.01336] | -0.00315 [-0.00566, -0.00046] | 0.00154 [-0.01331, 0.01722] |
| MuSiQue | 2048 | -0.01138 [-0.02270, 0.00092] | -0.02324 [-0.03740, -0.01068] | -0.01207 [-0.02699, 0.00542] | -0.00100 [-0.02548, 0.02583] |
| 2Wiki | 256 | 0.00903 [-0.01675, 0.03733] | -0.01344 [-0.02263, -0.00454] | 0.01361 [-0.01432, 0.04412] | -0.01586 [-0.02573, -0.00632] |
| 2Wiki | 512 | -0.03963 [-0.06523, -0.01332] | -0.04661 [-0.06804, -0.02630] | -0.05216 [-0.08958, -0.01403] | -0.05356 [-0.07770, -0.02970] |
| 2Wiki | 1024 | -0.03676 [-0.06911, -0.01127] | -0.02634 [-0.04565, -0.01031] | -0.16201 [-0.20638, -0.11678] | -0.16121 [-0.20187, -0.12130] |
| 2Wiki | 2048 | -0.00321 [-0.00888, 0.00146] | -0.00491 [-0.01229, 0.00138] | -0.19776 [-0.24237, -0.15450] | -0.19444 [-0.23954, -0.14967] |

**Table 6.** All four budgets, with paired two-reader differences and 95% intervals. Only 512 tokens is primary; the remaining budget analyses are secondary, exploratory and unadjusted for multiple comparisons. This table also reports the separate zero-effect baseline rather than equating relative improvement with absolute usefulness.

![Rescaled protocol differences across budgets](figures/report/budget_results.png)

**Figure 5.** Rescaled frozen-minus-recomputed error across budgets. Smaller absolute error at a larger budget does not imply a larger advantage over recomputation. At 256 tokens MuSiQue RECOMP favors recomputation; at 2048 tokens both 2Wiki protocol intervals include zero, although frozen effects outperform zero prediction in absolute error.

### 5.5 Refilling, reranking and matched-length controls

On the shared 400-question Hotpot follow-up, fixed-ranking refill increased unscaled BM25 MAE by 0.1253 for Qwen and 0.0429 for Llama. Additional ranking refitting increased it by 0.0596 and 0.0411. Each increase had a paired interval excluding zero. The direct refill-minus-refit contrasts included zero, leaving their relative dominance unresolved. These are secondary analyses on reused questions, not prospective evidence for a pure replacement mechanism. Fixed-ranking refill can add evidence, displace surviving chunks and change attended length and positions.

| Reader | Dataset | Selector | Questions | With replacement tokens | Actual − donor error [95% CI] |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | MuSiQue | BM25 | 240 | 237 | 0.00629 [-0.13000, 0.14456] |
| Qwen2.5-7B | MuSiQue | RECOMP | 240 | 237 | -0.01963 [-0.22739, 0.18808] |
| Qwen2.5-7B | 2Wiki | BM25 | 240 | 230 | -0.00932 [-0.17911, 0.16420] |
| Qwen2.5-7B | 2Wiki | RECOMP | 240 | 230 | 0.13081 [-0.00698, 0.28380] |
| Mistral7B-v0.3 | MuSiQue | BM25 | 240 | 238 | 0.05911 [-0.06194, 0.20355] |
| Mistral7B-v0.3 | MuSiQue | RECOMP | 240 | 240 | 0.01252 [-0.07181, 0.09888] |
| Mistral7B-v0.3 | 2Wiki | BM25 | 240 | 234 | 0.12593 [-0.00884, 0.27532] |
| Mistral7B-v0.3 | 2Wiki | RECOMP | 240 | 234 | 0.07733 [-0.05132, 0.21553] |

**Table 7.** Final fresh-study matched-length controls at 512 tokens. Actual-minus-donor absolute raw-effect error uses unscaled effects and one predetermined source deletion per test question and selector. All eight intervals include zero. Branch length and compact positions are matched while newly admitted content changes. Donors are cross-question text and are not guaranteed neutral or irrelevant. The evidence does not isolate a pure length effect or demonstrate that replacement content explains the fidelity gap.

## 6. Findings and Limitations

The broad unscaled result replicates across four fixed readers, three benchmarks and two selectors. However, the fair comparison after development-only effect rescaling is materially narrower. MuSiQue recomputation coefficients are close to zero at the primary budget, indicating that much of the unscaled comparison concerns effect magnitude mismatch. This observation does not prove a complete causal explanation of the original gain. Residual rescaled benefits remain on 2Wiki and for MuSiQue RECOMP.

Absolute quality remains a separate requirement. In the original generalization matrix, frozen pooled NMAE exceeds zero prediction in six of twelve BM25 cells and four of twelve RECOMP cells. In the fresh rescaled study, three primary two-reader cells improve over zero in question-average MAE, but MuSiQue BM25 is inconclusive. Pooled source weighting and equal-question weighting are different estimands. Lower error does not consistently imply better top-source ranking, and positive scaling cannot change rankings.

The intervention contract defines the target. Full-context singleton deletion is not a unique allocation of causal responsibility: redundant evidence, model prior knowledge and incorrect raw answers can yield unintuitive effects. Recomputed deletion may be appropriate when the question concerns removing a source from an end-to-end system that should reselect evidence. Frozen deletion concerns retained factual memory. These interventions should not be described as interchangeable.

Factual compressed answers are identical between deletion policies because their original memory is shared. No downstream answer-quality gain is established by changing the audit protocol. Fresh-study generated-answer F1 and source-pair error are not reported by the frozen final aggregate and are not inferred from likelihood measurements. No optimized official ContextCite/AttriBoT efficiency comparison or independent human audit was completed. Development labels for rescaling require raw intervention measurements.

The reader population is fixed. Intervals resample test questions, not model architectures, and condition on the fitted scales rather than resampling development fitting. The RECOMP checkpoint was trained on Natural Questions; source or training overlap is not fully excluded. Earlier positional diagnostics failed numerical-equivalence checks, and final donor controls are inconclusive. Neither study establishes a pure positional, context-length or replacement-content mechanism.

## 7. Examples

Three Qwen7 cases illustrate relative improvement, individual failure and weak absolute accuracy. Cases were selected by declared median-contrast rules rather than maximum gains. They are illustrations, not estimates of population frequencies. The published records include trace hashes, fixed targets and complete singleton vectors.

**Example A.** The Hotpot question asks, “What was the capital of India when the Taj Mahal was commissioned?” The full-context answer, Agra, matches the dataset answer. Frozen deletion has error 0.124, compared with 0.214 for recomputed selection.

**Example B.** For “Are After Midnight Project and Aaroh both rock bands?”, the full-context model answers UNKNOWN while the dataset answer is yes. Recomputed selection is closer to the reference: 0.393 versus 0.435. An average improvement does not imply a gain on every question.

**Example C.** A MuSiQue question asks which mountain is visible from Portland in the state containing Raven Creek. The model answers Mount Hood; the dataset answer is Tualatin Mountains. Frozen deletion reduces error from 1.848 to 0.342, but zero prediction has still lower error, 0.227. A large relative reduction can coexist with a weak absolute estimate and a mismatch with the dataset answer.

| Example | Frozen MAE | Recomputed MAE | Zero MAE |
| --- | --- | --- | --- |
| A | 0.124 | 0.214 | 0.257 |
| B | 0.435 | 0.393 | 0.347 |
| C | 0.342 | 1.848 | 0.227 |

**Table 6.** Question-average singleton errors in the examples. Lower is closer to the full-context reference. Zero prediction assigns no influence to every source.


## 8. Conclusion and End Note

The project establishes that the source-removal protocol materially changes attribution fidelity under context compression. The broad unscaled improvement replicates across the tested readers and selectors, but development-only effect rescaling substantially narrows it. The final evidence supports a conditional protocol advantage rather than a universally faithful attribution method, a pairing-specific training breakthrough, or a demonstrated answer-quality or efficiency improvement.

A defensible project-level claim is that context-compression audits must specify whether source deletion freezes or recomputes evidence selection, and must report both effect rescaling and an absolute zero-effect baseline. The final study supports a small MuSiQue RECOMP advantage and stronger 2Wiki advantages at the primary budget, while rejecting neither equality nor meaningful alternatives for MuSiQue BM25. The prespecified universal criteria were not met. Pairing-specific training and mechanism claims remain unestablished.

The project is complete as an empirical evaluation with reproducible positive and negative findings. This report does not claim a guaranteed publication outcome or a generally superior attribution algorithm.

## References

1. B. Cohen-Wang, H. Shah, K. Georgiev and A. Madry. *ContextCite: Attributing Model Generation to Context*. 2024. [arXiv:2409.00729](https://arxiv.org/abs/2409.00729).

2. F. Liu, N. Kandpal and C. Raffel. *AttriBoT: A Bag of Tricks for Efficiently Approximating Leave-One-Out Context Attribution*. 2024/2025. [arXiv:2411.15102](https://arxiv.org/abs/2411.15102).

3. F. Xu, W. Shi and E. Choi. *RECOMP: Improving Retrieval-Augmented LMs with Compression and Selective Augmentation*. 2023. [arXiv:2310.04408](https://arxiv.org/abs/2310.04408).

4. A. Basu and P. Chakraborty. *ICE: Intervention-Consistent Explanation Evaluation with Statistical Grounding for LLMs*. 2026. [arXiv:2603.18579](https://arxiv.org/abs/2603.18579).

5. D. Mody. *The Attribution-Compression Frontier in Retrieval-Augmented Generation*. 2026. [arXiv:2609.14245](https://arxiv.org/abs/2609.14245).

6. X. Zhang et al. *Self-Evolving Agents via Likelihood-Guided Tool-Space Optimization*, Appendix E.3. 2026. [arXiv:2609.34151](https://arxiv.org/abs/2609.34151).


## Supplementary material

[Eight-page paper PDF](output/pdf/context_attribution_neurips2025.pdf) · [LaTeX source and previews](paper/neurips2025/README.md) · [Complete numerical appendix](research/PRESENTATION_TABLES.md) · [Final aggregate JSON](research/v5/STABILITY_FINAL_RESULTS.json) · [Four-reader aggregate](research/v4/GENERALIZATION_RESULTS.json) · [Traceable examples](research/REPORT_EXAMPLES.json) · [Frozen protocol](research/v5/STABILITY_PROTOCOL.md) · [Editable LaTeX figures](figures/report/latex/report_figures.tex)

## Complete Numerical Tables

The following appendix reproduces the main, historical and final fresh-study tables. Historical controls retain their original cohort, target and numerical qualifications. Displayed precision is rounded; machine-readable aggregates retain full precision.


The following tables preserve the four-reader generalization study and earlier historical controls. Main source: b11f39e; repaired CPU review 8951475. Displayed values are rounded; the [aggregate JSON](research/v4/GENERALIZATION_RESULTS.json) retains full precision.

### 1. Primary four-reader paired contrasts

| Dataset | Selector | Frozen-minus-recomputed MAE | 95% question-bootstrap CI |
| --- | --- | --- | --- |
| Hotpot (400) | BM25 | -0.16414 | [-0.23075, -0.11161] |
| Hotpot (400) | RECOMP | -0.07671 | [-0.10738, -0.04989] |
| MuSiQue (240) | BM25 | -0.10310 | [-0.14500, -0.06938] |
| MuSiQue (240) | RECOMP | -0.04182 | [-0.05650, -0.02823] |
| 2Wiki (200) | BM25 | -0.11329 | [-0.17395, -0.06059] |
| 2Wiki (200) | RECOMP | -0.05068 | [-0.09544, -0.01369] |

All six intervals favor frozen deletion. They average fixed readers within each shared question, then resample questions. This is a statement about these readers/datasets, not a population of architectures. Individual reader contrasts below are exploratory/unadjusted.

### Singleton source deletion: Question-average MAE

| Reader | Dataset | BM25 frozen | BM25 fixed refill | BM25 recomputed | RECOMP frozen | RECOMP repacked |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | Hotpot (400) | 0.5645 | 0.6898 | 0.7494 | 0.5800 | 0.6539 |
| Qwen2.5-7B | MuSiQue (240) | 0.3850 | 0.4655 | 0.5223 | 0.4089 | 0.4502 |
| Qwen2.5-7B | 2Wiki (200) | 0.4495 | 0.4622 | 0.5193 | 0.5135 | 0.5618 |
| Llama3.1-8B | Hotpot (400) | 0.3113 | 0.3541 | 0.3952 | 0.3310 | 0.3594 |
| Llama3.1-8B | MuSiQue (240) | 0.2124 | 0.2320 | 0.2559 | 0.2147 | 0.2349 |
| Llama3.1-8B | 2Wiki (200) | 0.2414 | 0.2575 | 0.2715 | 0.2734 | 0.3000 |
| Mistral7B-v0.3 | Hotpot (400) | 0.3482 | 0.4175 | 0.4605 | 0.3894 | 0.4706 |
| Mistral7B-v0.3 | MuSiQue (240) | 0.1959 | 0.2543 | 0.2954 | 0.1964 | 0.2454 |
| Mistral7B-v0.3 | 2Wiki (200) | 0.3745 | 0.4521 | 0.4753 | 0.3255 | 0.3832 |
| Qwen2.5-14B | Hotpot (400) | 0.6581 | 0.7739 | 0.9335 | 0.7068 | 0.8302 |
| Qwen2.5-14B | MuSiQue (240) | 0.3332 | 0.4011 | 0.4654 | 0.2964 | 0.3532 |
| Qwen2.5-14B | 2Wiki (200) | 0.6575 | 0.8580 | 0.9099 | 0.6045 | 0.6746 |

### Singleton source deletion: Pooled normalized MAE

| Reader | Dataset | BM25 frozen | BM25 fixed refill | BM25 recomputed | RECOMP frozen | RECOMP repacked |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | Hotpot (400) | 0.9067 | 1.1088 | 1.2046 | 0.9318 | 1.0508 |
| Qwen2.5-7B | MuSiQue (240) | 1.4254 | 1.7226 | 1.9325 | 1.5092 | 1.6627 |
| Qwen2.5-7B | 2Wiki (200) | 0.8727 | 0.8973 | 1.0081 | 0.9969 | 1.0906 |
| Llama3.1-8B | Hotpot (400) | 0.8508 | 0.9679 | 1.0804 | 0.9037 | 0.9814 |
| Llama3.1-8B | MuSiQue (240) | 1.2439 | 1.3597 | 1.4994 | 1.2565 | 1.3745 |
| Llama3.1-8B | 2Wiki (200) | 0.7958 | 0.8488 | 0.8950 | 0.9010 | 0.9887 |
| Mistral7B-v0.3 | Hotpot (400) | 1.0125 | 1.2139 | 1.3390 | 1.1322 | 1.3681 |
| Mistral7B-v0.3 | MuSiQue (240) | 1.1517 | 1.4951 | 1.7346 | 1.1560 | 1.4397 |
| Mistral7B-v0.3 | 2Wiki (200) | 1.0687 | 1.2902 | 1.3566 | 0.9289 | 1.0938 |
| Qwen2.5-14B | Hotpot (400) | 0.7339 | 0.8629 | 1.0408 | 0.7872 | 0.9241 |
| Qwen2.5-14B | MuSiQue (240) | 1.1093 | 1.3354 | 1.5493 | 0.9868 | 1.1766 |
| Qwen2.5-14B | 2Wiki (200) | 0.7235 | 0.9441 | 1.0012 | 0.6652 | 0.7423 |

The all-zero predictor has pooled NMAE 1 on these nonzero-reference aggregates. Pooled weighting differs from the primary per-question MAE when source counts vary.

### Singleton source deletion: Top-effect recovery (%)

| Reader | Dataset | BM25 frozen | BM25 fixed refill | BM25 recomputed | RECOMP frozen | RECOMP repacked |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | Hotpot (400) | 69.25 | 65.25 | 65.50 | 66.50 | 65.50 |
| Qwen2.5-7B | MuSiQue (240) | 35.00 | 35.42 | 37.08 | 32.92 | 34.58 |
| Qwen2.5-7B | 2Wiki (200) | 59.50 | 57.00 | 56.50 | 56.50 | 55.50 |
| Llama3.1-8B | Hotpot (400) | 69.50 | 71.00 | 69.75 | 65.50 | 63.75 |
| Llama3.1-8B | MuSiQue (240) | 34.58 | 32.50 | 31.67 | 31.25 | 29.17 |
| Llama3.1-8B | 2Wiki (200) | 60.00 | 56.00 | 55.50 | 57.00 | 58.00 |
| Mistral7B-v0.3 | Hotpot (400) | 63.29 | 63.04 | 62.78 | 55.95 | 54.43 |
| Mistral7B-v0.3 | MuSiQue (240) | 50.42 | 43.75 | 43.33 | 40.00 | 41.67 |
| Mistral7B-v0.3 | 2Wiki (200) | 62.50 | 58.50 | 56.00 | 64.50 | 57.00 |
| Qwen2.5-14B | Hotpot (400) | 65.66 | 65.16 | 65.16 | 62.16 | 59.90 |
| Qwen2.5-14B | MuSiQue (240) | 32.63 | 31.78 | 30.51 | 38.14 | 34.32 |
| Qwen2.5-14B | 2Wiki (200) | 52.50 | 51.00 | 54.00 | 55.00 | 54.50 |

Rank diagnostics use the source report’s eligibility rule; denominators can differ from the full cohort. Rank recovery is not answer accuracy.

### Two predetermined source-pair deletions per question: Question-average MAE

| Reader | Dataset | BM25 frozen | BM25 fixed refill | BM25 recomputed | RECOMP frozen | RECOMP repacked |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | Hotpot (400) | 0.8135 | 0.9731 | 0.9766 | 0.8757 | 0.9735 |
| Qwen2.5-7B | MuSiQue (240) | 0.6179 | 0.7592 | 0.7911 | 0.8077 | 0.9000 |
| Qwen2.5-7B | 2Wiki (200) | 0.6667 | 0.6651 | 0.7380 | 0.8111 | 0.8922 |
| Llama3.1-8B | Hotpot (400) | 0.4913 | 0.5155 | 0.5286 | 0.5317 | 0.5768 |
| Llama3.1-8B | MuSiQue (240) | 0.3566 | 0.4114 | 0.4053 | 0.3820 | 0.4080 |
| Llama3.1-8B | 2Wiki (200) | 0.3930 | 0.4324 | 0.4503 | 0.4470 | 0.4896 |
| Mistral7B-v0.3 | Hotpot (400) | 0.6137 | 0.6402 | 0.6803 | 0.6952 | 0.7994 |
| Mistral7B-v0.3 | MuSiQue (240) | 0.3014 | 0.3913 | 0.4307 | 0.4031 | 0.4867 |
| Mistral7B-v0.3 | 2Wiki (200) | 0.5855 | 0.7061 | 0.7132 | 0.5330 | 0.5557 |
| Qwen2.5-14B | Hotpot (400) | 1.0268 | 1.1622 | 1.1579 | 1.1594 | 1.1979 |
| Qwen2.5-14B | MuSiQue (240) | 0.5451 | 0.6599 | 0.7563 | 0.5078 | 0.5918 |
| Qwen2.5-14B | 2Wiki (200) | 1.0581 | 1.2075 | 1.2621 | 1.0735 | 1.1687 |

### Two predetermined source-pair deletions per question: Pooled normalized MAE

| Reader | Dataset | BM25 frozen | BM25 fixed refill | BM25 recomputed | RECOMP frozen | RECOMP repacked |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | Hotpot (400) | 0.6882 | 0.8232 | 0.8262 | 0.7408 | 0.8235 |
| Qwen2.5-7B | MuSiQue (240) | 1.1251 | 1.3824 | 1.4407 | 1.4708 | 1.6388 |
| Qwen2.5-7B | 2Wiki (200) | 0.8043 | 0.8023 | 0.8903 | 0.9785 | 1.0763 |
| Llama3.1-8B | Hotpot (400) | 0.7867 | 0.8256 | 0.8466 | 0.8515 | 0.9237 |
| Llama3.1-8B | MuSiQue (240) | 1.3609 | 1.5702 | 1.5467 | 1.4579 | 1.5571 |
| Llama3.1-8B | 2Wiki (200) | 0.6102 | 0.6714 | 0.6991 | 0.6940 | 0.7601 |
| Mistral7B-v0.3 | Hotpot (400) | 0.9267 | 0.9667 | 1.0274 | 1.0499 | 1.2073 |
| Mistral7B-v0.3 | MuSiQue (240) | 0.9027 | 1.1719 | 1.2899 | 1.2073 | 1.4576 |
| Mistral7B-v0.3 | 2Wiki (200) | 0.8524 | 1.0279 | 1.0382 | 0.7759 | 0.8090 |
| Qwen2.5-14B | Hotpot (400) | 0.6051 | 0.6849 | 0.6824 | 0.6833 | 0.7059 |
| Qwen2.5-14B | MuSiQue (240) | 0.9816 | 1.1883 | 1.3621 | 0.9146 | 1.0658 |
| Qwen2.5-14B | 2Wiki (200) | 0.5844 | 0.6669 | 0.6970 | 0.5929 | 0.6455 |

The all-zero predictor has pooled NMAE 1 on these nonzero-reference aggregates. Pooled weighting differs from the primary per-question MAE when source counts vary.

### Two predetermined source-pair deletions per question: Top-effect recovery (%)

| Reader | Dataset | BM25 frozen | BM25 fixed refill | BM25 recomputed | RECOMP frozen | RECOMP repacked |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | Hotpot (400) | 69.69 | 64.25 | 64.77 | 63.21 | 63.47 |
| Qwen2.5-7B | MuSiQue (240) | 54.39 | 56.07 | 58.58 | 53.97 | 51.46 |
| Qwen2.5-7B | 2Wiki (200) | 68.18 | 65.66 | 65.66 | 70.71 | 69.19 |
| Llama3.1-8B | Hotpot (400) | 65.75 | 64.25 | 61.00 | 67.25 | 67.75 |
| Llama3.1-8B | MuSiQue (240) | 53.33 | 56.25 | 53.75 | 52.92 | 52.50 |
| Llama3.1-8B | 2Wiki (200) | 68.00 | 69.00 | 68.00 | 68.00 | 66.50 |
| Mistral7B-v0.3 | Hotpot (400) | 71.43 | 71.17 | 66.75 | 65.97 | 64.42 |
| Mistral7B-v0.3 | MuSiQue (240) | 56.67 | 57.50 | 55.00 | 58.75 | 59.17 |
| Mistral7B-v0.3 | 2Wiki (200) | 69.35 | 65.83 | 63.82 | 66.33 | 63.32 |
| Qwen2.5-14B | Hotpot (400) | 70.45 | 69.60 | 68.75 | 66.19 | 67.33 |
| Qwen2.5-14B | MuSiQue (240) | 59.26 | 61.11 | 65.74 | 58.33 | 59.72 |
| Qwen2.5-14B | 2Wiki (200) | 65.79 | 65.79 | 65.79 | 63.68 | 65.79 |

Rank diagnostics use the source report’s eligibility rule; denominators can differ from the full cohort. Rank recovery is not answer accuracy.

### Factual answer F1 (%)

| Reader | Dataset | Raw | BM25 | RECOMP |
| --- | --- | --- | --- | --- |
| Qwen2.5-7B | Hotpot (400) | 54.66 | 44.57 | 47.04 |
| Qwen2.5-7B | MuSiQue (240) | 20.94 | 16.64 | 21.50 |
| Qwen2.5-7B | 2Wiki (200) | 32.90 | 32.90 | 31.37 |
| Llama3.1-8B | Hotpot (400) | 60.16 | 52.96 | 53.21 |
| Llama3.1-8B | MuSiQue (240) | 17.76 | 14.98 | 16.64 |
| Llama3.1-8B | 2Wiki (200) | 34.75 | 27.98 | 28.31 |
| Mistral7B-v0.3 | Hotpot (400) | 54.99 | 49.78 | 48.43 |
| Mistral7B-v0.3 | MuSiQue (240) | 18.69 | 14.76 | 17.16 |
| Mistral7B-v0.3 | 2Wiki (200) | 35.53 | 26.30 | 31.59 |
| Qwen2.5-14B | Hotpot (400) | 57.11 | 48.20 | 45.92 |
| Qwen2.5-14B | MuSiQue (240) | 19.52 | 10.45 | 13.27 |
| Qwen2.5-14B | 2Wiki (200) | 41.91 | 33.99 | 34.09 |

Frozen and recomputed policies share the same factual compressed memory and factual answer by construction. These factual QA values are not separate before-deletion gains for frozen versus recomputed policies.

### Mean factual memory positions

| Reader | Dataset | Raw memory | BM25 memory | RECOMP memory |
| --- | --- | --- | --- | --- |
| Qwen2.5-7B | Hotpot (400) | 1460.4 | 506.2 | 506.5 |
| Qwen2.5-7B | MuSiQue (240) | 2583.1 | 507.3 | 507.1 |
| Qwen2.5-7B | 2Wiki (200) | 1057.5 | 500.4 | 501.5 |
| Llama3.1-8B | Hotpot (400) | 1395.9 | 506.2 | 506.0 |
| Llama3.1-8B | MuSiQue (240) | 2455.1 | 508.1 | 507.1 |
| Llama3.1-8B | 2Wiki (200) | 999.1 | 500.1 | 500.6 |
| Mistral7B-v0.3 | Hotpot (400) | 1621.5 | 504.9 | 504.6 |
| Mistral7B-v0.3 | MuSiQue (240) | 2876.3 | 506.3 | 506.8 |
| Mistral7B-v0.3 | 2Wiki (200) | 1163.5 | 501.3 | 502.4 |
| Qwen2.5-14B | Hotpot (400) | 1460.4 | 506.2 | 506.5 |
| Qwen2.5-14B | MuSiQue (240) | 2583.1 | 507.3 | 507.1 |
| Qwen2.5-14B | 2Wiki (200) | 1057.5 | 500.4 | 501.5 |

Compressed memory is capped at 512 answerer-token positions. These values exclude the surrounding question/chat prompt and answer continuation.

### Deletion-answer agreement with raw (%)

| Reader | Dataset | BM25 frozen | BM25 fixed refill | BM25 recomputed | RECOMP frozen | RECOMP repacked |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | Hotpot (400) | 76.25 | 77.50 | 77.00 | 73.00 | 74.50 |
| Qwen2.5-7B | MuSiQue (240) | 67.08 | 69.17 | 68.75 | 67.92 | 66.67 |
| Qwen2.5-7B | 2Wiki (200) | 81.00 | 82.50 | 83.50 | 75.50 | 77.50 |
| Llama3.1-8B | Hotpot (400) | 77.00 | 78.25 | 77.75 | 77.25 | 78.50 |
| Llama3.1-8B | MuSiQue (240) | 79.58 | 78.75 | 79.17 | 78.75 | 78.75 |
| Llama3.1-8B | 2Wiki (200) | 78.00 | 81.00 | 80.50 | 81.00 | 79.50 |
| Mistral7B-v0.3 | Hotpot (400) | 30.25 | 32.00 | 32.50 | 29.00 | 31.00 |
| Mistral7B-v0.3 | MuSiQue (240) | 10.00 | 11.25 | 10.42 | 11.25 | 15.42 |
| Mistral7B-v0.3 | 2Wiki (200) | 28.50 | 31.50 | 29.50 | 23.00 | 26.00 |
| Qwen2.5-14B | Hotpot (400) | 79.50 | 80.75 | 82.25 | 80.25 | 80.50 |
| Qwen2.5-14B | MuSiQue (240) | 85.00 | 86.25 | 86.25 | 82.50 | 83.33 |
| Qwen2.5-14B | 2Wiki (200) | 86.00 | 87.00 | 87.50 | 85.50 | 86.50 |

Diagnostic deletion chooses the source with greatest absolute raw singleton effect. This severity-selected diagnostic is not prevalence over arbitrary omissions.

### Answer F1 after that severity-selected deletion (%)

| Reader | Dataset | Raw | BM25 frozen | BM25 fixed refill | BM25 recomputed | RECOMP frozen | RECOMP repacked |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | Hotpot (400) | 15.84 | 13.99 | 13.81 | 14.29 | 15.70 | 15.93 |
| Qwen2.5-7B | MuSiQue (240) | 12.13 | 7.25 | 6.42 | 6.75 | 9.01 | 9.25 |
| Qwen2.5-7B | 2Wiki (200) | 12.91 | 8.08 | 7.87 | 7.77 | 8.34 | 10.40 |
| Llama3.1-8B | Hotpot (400) | 17.37 | 16.91 | 15.39 | 16.95 | 17.95 | 17.66 |
| Llama3.1-8B | MuSiQue (240) | 6.50 | 5.94 | 6.07 | 5.66 | 7.13 | 6.85 |
| Llama3.1-8B | 2Wiki (200) | 6.27 | 3.76 | 4.38 | 4.20 | 3.57 | 5.50 |
| Mistral7B-v0.3 | Hotpot (400) | 27.85 | 21.83 | 23.24 | 23.18 | 25.98 | 24.85 |
| Mistral7B-v0.3 | MuSiQue (240) | 9.61 | 6.63 | 7.06 | 6.04 | 7.81 | 7.93 |
| Mistral7B-v0.3 | 2Wiki (200) | 19.59 | 13.16 | 14.31 | 14.72 | 15.22 | 14.58 |
| Qwen2.5-14B | Hotpot (400) | 14.81 | 11.98 | 12.27 | 13.25 | 11.06 | 13.22 |
| Qwen2.5-14B | MuSiQue (240) | 6.29 | 3.12 | 2.50 | 2.52 | 4.12 | 3.73 |
| Qwen2.5-14B | 2Wiki (200) | 10.43 | 7.13 | 6.08 | 5.58 | 5.34 | 5.26 |

### All individual-reader paired contrasts

| Reader | Dataset | First minus second | Mean MAE difference | 95% question-bootstrap CI |
| --- | --- | --- | --- | --- |
| Qwen2.5-7B | Hotpot (400) | bm25_frozen-minus-bm25_refitted | -0.18488 | [-0.24937, -0.12668] |
| Qwen2.5-7B | Hotpot (400) | recomp_frozen-minus-recomp_repacked | -0.07391 | [-0.12090, -0.02964] |
| Qwen2.5-7B | Hotpot (400) | bm25_fixed_rank-minus-bm25_frozen | 0.12533 | [0.07729, 0.17884] |
| Qwen2.5-7B | Hotpot (400) | bm25_refitted-minus-bm25_fixed_rank | 0.05955 | [0.01998, 0.10832] |
| Qwen2.5-7B | MuSiQue (240) | bm25_frozen-minus-bm25_refitted | -0.13731 | [-0.21121, -0.07954] |
| Qwen2.5-7B | MuSiQue (240) | recomp_frozen-minus-recomp_repacked | -0.04130 | [-0.06646, -0.01787] |
| Qwen2.5-7B | MuSiQue (240) | bm25_fixed_rank-minus-bm25_frozen | 0.08051 | [0.04636, 0.11877] |
| Qwen2.5-7B | MuSiQue (240) | bm25_refitted-minus-bm25_fixed_rank | 0.05680 | [0.01643, 0.10952] |
| Qwen2.5-7B | 2Wiki (200) | bm25_frozen-minus-bm25_refitted | -0.06978 | [-0.13607, -0.01807] |
| Qwen2.5-7B | 2Wiki (200) | recomp_frozen-minus-recomp_repacked | -0.04826 | [-0.11237, 0.00628] |
| Qwen2.5-7B | 2Wiki (200) | bm25_fixed_rank-minus-bm25_frozen | 0.01266 | [-0.01699, 0.04340] |
| Qwen2.5-7B | 2Wiki (200) | bm25_refitted-minus-bm25_fixed_rank | 0.05712 | [0.02012, 0.10870] |
| Llama3.1-8B | Hotpot (400) | bm25_frozen-minus-bm25_refitted | -0.08398 | [-0.12994, -0.04823] |
| Llama3.1-8B | Hotpot (400) | recomp_frozen-minus-recomp_repacked | -0.02840 | [-0.05605, -0.00468] |
| Llama3.1-8B | Hotpot (400) | bm25_fixed_rank-minus-bm25_frozen | 0.04288 | [0.02004, 0.06885] |
| Llama3.1-8B | Hotpot (400) | bm25_refitted-minus-bm25_fixed_rank | 0.04111 | [0.01498, 0.07940] |
| Llama3.1-8B | MuSiQue (240) | bm25_frozen-minus-bm25_refitted | -0.04348 | [-0.06998, -0.02077] |
| Llama3.1-8B | MuSiQue (240) | recomp_frozen-minus-recomp_repacked | -0.02012 | [-0.03394, -0.00770] |
| Llama3.1-8B | MuSiQue (240) | bm25_fixed_rank-minus-bm25_frozen | 0.01965 | [0.00099, 0.04226] |
| Llama3.1-8B | MuSiQue (240) | bm25_refitted-minus-bm25_fixed_rank | 0.02383 | [0.01312, 0.03674] |
| Llama3.1-8B | 2Wiki (200) | bm25_frozen-minus-bm25_refitted | -0.03009 | [-0.05912, -0.00401] |
| Llama3.1-8B | 2Wiki (200) | recomp_frozen-minus-recomp_repacked | -0.02660 | [-0.06263, 0.00504] |
| Llama3.1-8B | 2Wiki (200) | bm25_fixed_rank-minus-bm25_frozen | 0.01606 | [-0.00922, 0.04526] |
| Llama3.1-8B | 2Wiki (200) | bm25_refitted-minus-bm25_fixed_rank | 0.01403 | [0.00310, 0.02830] |
| Mistral7B-v0.3 | Hotpot (400) | bm25_frozen-minus-bm25_refitted | -0.11232 | [-0.17098, -0.06272] |
| Mistral7B-v0.3 | Hotpot (400) | recomp_frozen-minus-recomp_repacked | -0.08115 | [-0.12108, -0.04644] |
| Mistral7B-v0.3 | Hotpot (400) | bm25_fixed_rank-minus-bm25_frozen | 0.06932 | [0.02804, 0.11925] |
| Mistral7B-v0.3 | Hotpot (400) | bm25_refitted-minus-bm25_fixed_rank | 0.04300 | [0.01484, 0.07515] |
| Mistral7B-v0.3 | MuSiQue (240) | bm25_frozen-minus-bm25_refitted | -0.09946 | [-0.13840, -0.06471] |
| Mistral7B-v0.3 | MuSiQue (240) | recomp_frozen-minus-recomp_repacked | -0.04900 | [-0.07971, -0.02176] |
| Mistral7B-v0.3 | MuSiQue (240) | bm25_fixed_rank-minus-bm25_frozen | 0.05842 | [0.03006, 0.09457] |
| Mistral7B-v0.3 | MuSiQue (240) | bm25_refitted-minus-bm25_fixed_rank | 0.04104 | [0.01490, 0.06840] |
| Mistral7B-v0.3 | 2Wiki (200) | bm25_frozen-minus-bm25_refitted | -0.10089 | [-0.16204, -0.04683] |
| Mistral7B-v0.3 | 2Wiki (200) | recomp_frozen-minus-recomp_repacked | -0.05776 | [-0.11418, -0.00728] |
| Mistral7B-v0.3 | 2Wiki (200) | bm25_fixed_rank-minus-bm25_frozen | 0.07761 | [0.02641, 0.13634] |
| Mistral7B-v0.3 | 2Wiki (200) | bm25_refitted-minus-bm25_fixed_rank | 0.02328 | [0.00174, 0.04779] |
| Qwen2.5-14B | Hotpot (400) | bm25_frozen-minus-bm25_refitted | -0.27537 | [-0.44492, -0.15099] |
| Qwen2.5-14B | Hotpot (400) | recomp_frozen-minus-recomp_repacked | -0.12337 | [-0.19336, -0.06557] |
| Qwen2.5-14B | Hotpot (400) | bm25_fixed_rank-minus-bm25_frozen | 0.11581 | [0.05889, 0.18099] |
| Qwen2.5-14B | Hotpot (400) | bm25_refitted-minus-bm25_fixed_rank | 0.15956 | [0.06497, 0.31048] |
| Qwen2.5-14B | MuSiQue (240) | bm25_frozen-minus-bm25_refitted | -0.13217 | [-0.21890, -0.06197] |
| Qwen2.5-14B | MuSiQue (240) | recomp_frozen-minus-recomp_repacked | -0.05687 | [-0.09053, -0.02426] |
| Qwen2.5-14B | MuSiQue (240) | bm25_fixed_rank-minus-bm25_frozen | 0.06791 | [0.02569, 0.11375] |
| Qwen2.5-14B | MuSiQue (240) | bm25_refitted-minus-bm25_fixed_rank | 0.06426 | [0.01490, 0.12650] |
| Qwen2.5-14B | 2Wiki (200) | bm25_frozen-minus-bm25_refitted | -0.25239 | [-0.43529, -0.10354] |
| Qwen2.5-14B | 2Wiki (200) | recomp_frozen-minus-recomp_repacked | -0.07011 | [-0.21616, 0.02381] |
| Qwen2.5-14B | 2Wiki (200) | bm25_fixed_rank-minus-bm25_frozen | 0.20048 | [0.06334, 0.37842] |
| Qwen2.5-14B | 2Wiki (200) | bm25_refitted-minus-bm25_fixed_rank | 0.05191 | [0.00556, 0.10206] |

### Historical: Replay prototype: mixed synthetic/facts-page data

Source and qualifications: [RESULTS.md](RESULTS.md). These cohorts/targets differ from the main matrix; do not pool them as independent confirmation.

| Scope / replay budget | Recursive local ranking | Source-ID tracing | Random subset expectation |
|---|---:|---:|---:|
| Held-out test, B=1 (80 questions) | 40.0% | 33.8% | 17.7% |
| Held-out test, B=2 | 68.8% | 62.5% | 35.0% |
| Held-out test, B=3 | 78.8% | 73.8% | 51.9% |
| All questions, B=1 (120 questions) | 51.7% | 47.5% | 17.4% |
| All questions, B=2 | 74.2% | 73.3% | 34.4% |
| All questions, B=3 | 83.3% | 81.7% | 51.3% |

| Method / budget | Maximum-effect discovery | Mean time relative to six-source replay |
|---|---:|---:|
| Recursive, B=1 | 7/12 | 0.703x |
| Source-ID, B=1 | 7/12 | 0.220x |
| Recursive, B=2 | 9/12 | 0.883x |
| Source-ID, B=2 | 10/12 | 0.378x |
| Recursive, B=3 | 11/12 | 1.030x |
| Source-ID, B=3 | 11/12 | 0.543x |

### Historical: Earliest source-local pilot: unstable small development samples, sum-log-p effects

Source and qualifications: [PILOT_REVIEW.md](research/v3/PILOT_REVIEW.md). These cohorts/targets differ from the main matrix; do not pool them as independent confirmation.

| Answerer/profile | System | Budget | QA F1 | Effect MAE (sum log p) | Audit time / raw |
|---|---|---:|---:|---:|---:|
| profile0 | raw | full | 55.0 | 0 | 1 |
| profile0 | global | 512 | 62.5 | 7.214 | 21.95 |
| profile0 | source | 512 | 37.5 | 3.363 | 7.06 |
| profile0 | group4 | 512 | 50.0 | 4.230 | 13.42 |
| profile0 | lead | 512 | 62.5 | 2.018 | 0.46 |
| profile0 | lexical | 512 | 72.5 | 2.214 | 0.47 |
| profile1 | raw | full | 87.5 | 0 | 1 |
| profile1 | global | 512 | 62.5 | 5.093 | 21.42 |
| profile1 | source | 512 | 61.1 | 1.286 | 6.93 |
| profile1 | group4 | 512 | 37.5 | 2.810 | 12.91 |
| profile1 | lead | 512 | 62.5 | 1.245 | 0.50 |
| profile1 | lexical | 512 | 88.6 | 0.573 | 0.53 |
| profile2 | raw | full | 68.3 | 0 | 1 |
| profile2 | global | 512 | 50.0 | 4.892 | 19.17 |
| profile2 | source | 512 | 40.7 | 3.010 | 5.92 |
| profile2 | group4 | 512 | 42.4 | 5.724 | 12.87 |
| profile2 | lead | 512 | 50.0 | 2.408 | 0.52 |
| profile2 | lexical | 512 | 79.6 | 2.027 | 0.45 |

### Historical: Anchored training: adaptive development, not final confirmation

Source and qualifications: [ANCHORED_RESULTS.md](research/v4/ANCHORED_RESULTS.md). These cohorts/targets differ from the main matrix; do not pool them as independent confirmation.

| System | Mean QA F1 (%) | Singleton effect MAE | Normalized error |
|---|---:|---:|---:|
| Literal lexical baseline | 37.54 | 0.8475 | 1.377 |
| Anchored, factual-only | 42.61 | 0.8688 | 1.411 |
| Anchored, unpaired coefficient 0.1 | 43.10 | 0.8767 | 1.424 |
| Anchored, paired coefficient 0.1 (primary) | 43.18 | 0.8281 | 1.345 |
| Anchored, unpaired coefficient 1 | 42.40 | 0.8176 | 1.328 |
| Anchored, paired coefficient 1 | 41.94 | 0.8165 | 1.326 |

### Historical: Earlier FP32 frontier: Hotpot 96 / MuSiQue 32 per reader

Source and qualifications: [FP32_COMPLETE_RESULTS.md](research/v4/FP32_COMPLETE_RESULTS.md). These cohorts/targets differ from the main matrix; do not pool them as independent confirmation.

| Study | 128-to-1024 error reduction | MAE difference [95% interval] | Frozen-512 error reduction | MAE difference [95% interval] |
|---|---:|---|---:|---|
| hotpot_qwen7 | 61.3% | -0.7698 [-1.0847, -0.4816] | 16.1% | -0.1072 [-0.2198, 0.0049] |
| hotpot_llama8 | 55.6% | -0.3878 [-0.7015, -0.1136] | 22.0% | -0.0969 [-0.1608, -0.0457] |
| musique_qwen7 | -8.2% | 0.0368 [-0.2238, 0.3783] | 48.1% | -0.3198 [-0.7349, -0.0632] |
| musique_llama8 | 9.9% | -0.0312 [-0.2319, 0.1438] | 52.7% | -0.2314 [-0.5657, -0.0065] |

| Study | Raw QA F1 | Recomputed-512 QA F1 | NMAE 128 / 256 / 512 / 1024 | Frozen-512 NMAE |
|---|---:|---:|---|---:|
| hotpot_qwen7 | 58.93% | 57.87% | 2.106 / 1.762 / 1.115 / 0.814 | 0.935 |
| hotpot_llama8 | 71.00% | 64.57% | 1.718 / 1.355 / 1.084 / 0.763 | 0.845 |
| musique_qwen7 | 19.66% | 18.75% | 1.566 / 1.638 / 2.308 / 1.694 | 1.198 |
| musique_llama8 | 13.97% | 7.72% | 1.909 / 1.694 / 2.658 / 1.720 | 1.257 |

### Historical: Position/replacement ablation: numerical gate failed

Source and qualifications: [REPLACEMENT_LAYOUT_RESULTS.md](research/v4/REPLACEMENT_LAYOUT_RESULTS.md). These cohorts/targets differ from the main matrix; do not pool them as independent confirmation.

| Study | Position expansion with evidence fixed | Make replacement tokens visible | Actual replacement minus equal-length donor |
|---|---:|---:|---:|
| Hotpot / Qwen | +0.0025 [−0.0322, +0.0501] | +0.0991 [−0.0597, +0.3565] | +0.0774 [−0.0736, +0.3154] |
| Hotpot / Llama | +0.0074 [−0.0392, +0.0733] | +0.0451 [+0.0015, +0.0970] | −0.0191 [−0.0707, +0.0347] |
| MuSiQue / Qwen | −0.0034 [−0.0272, +0.0258] | +0.1652 [+0.0085, +0.4401] | +0.0893 [−0.0582, +0.3411] |
| MuSiQue / Llama | −0.0074 [−0.0311, +0.0094] | +0.2881 [−0.0267, +0.7377] | +0.2782 [−0.0551, +0.7411] |

Three of 1,440 deletions exceeded the preset equivalence tolerance. Equal-length donor intervals included zero throughout. These are diagnostic measurements, not a validated causal-mechanism result.

### Historical: Shared 400-question Hotpot secondary follow-up

Source and qualifications: [HELDOUT_FOLLOWUP_RESULTS.md](research/v4/HELDOUT_FOLLOWUP_RESULTS.md). These cohorts/targets differ from the main matrix; do not pool them as independent confirmation.

| Contrast | Qwen | Llama |
|---|---:|---:|
| BM25 refilling at fixed ranking | +0.1253 [+0.0771, +0.1790] | +0.0429 [+0.0197, +0.0696] |
| Additional BM25 ranking refit | +0.0596 [+0.0210, +0.1090] | +0.0411 [+0.0152, +0.0788] |
| Refilling minus ranking refit | +0.0658 [−0.0096, +0.1346] | +0.0018 [−0.0416, +0.0397] |
| RECOMP repacked minus frozen | +0.0739 [+0.0288, +0.1218] | +0.0284 [+0.0049, +0.0544] |
| BM25 gain minus RECOMP gain | +0.1110 [+0.0416, +0.1844] | +0.0556 [+0.0105, +0.1075] |

### Final fresh-cohort study

All 32 full shards, both smokes and final review 8976116 completed. Source b74241d805ce. There are 644 unique questions: 164 development and 480 held-out test. Two readers give 1,288 reader–question evaluations, including 960 held-out reader–question evaluations. Four repeated budgets give 5,152 configurations; these are not independent questions.

| Reader | Dataset | Shards | Development | Held-out test | Status |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | MuSiQue | 8/8 | 84 | 240 | Complete |
| Qwen2.5-7B | 2Wiki | 8/8 | 80 | 240 | Complete |
| Mistral7B-v0.3 | MuSiQue | 8/8 | 84 | 240 | Complete |
| Mistral7B-v0.3 | 2Wiki | 8/8 | 80 | 240 | Complete |

#### Primary 512-token error and rescaling comparison

| Dataset | Selector | Unscaled frozen | Unscaled recomputed | Reduction | Rescaled frozen | Rescaled recomputed | Reduction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MuSiQue | BM25 | 0.31367 | 0.42934 | 26.94% | 0.22287 | 0.22404 | 0.52% |
| MuSiQue | RECOMP | 0.26076 | 0.32320 | 19.32% | 0.21936 | 0.22380 | 1.98% |
| 2Wiki | BM25 | 0.42276 | 0.51610 | 18.09% | 0.38082 | 0.42045 | 9.43% |
| 2Wiki | RECOMP | 0.40243 | 0.47215 | 14.77% | 0.37943 | 0.42603 | 10.94% |

Percent reductions are ratios of averaged MAEs, not means of reader percentages. Each policy has its own development-fitted nonnegative scale. The unscaled and rescaled columns here use the same fresh cohort; this comparison is distinct from comparing different studies.

#### Primary paired two-reader contrasts

| Dataset | Selector | Frozen − recomputed MAE [95% CI] | Frozen − zero MAE [95% CI] | Cell-level result |
| --- | --- | --- | --- | --- |
| MuSiQue | BM25 | -0.00117 [-0.00519, 0.00317] | -0.00132 [-0.00543, 0.00310] | Inconclusive |
| MuSiQue | RECOMP | -0.00444 [-0.00659, -0.00236] | -0.00483 [-0.00707, -0.00260] | Supported |
| 2Wiki | BM25 | -0.03963 [-0.06523, -0.01332] | -0.05216 [-0.08958, -0.01403] | Supported |
| 2Wiki | RECOMP | -0.04661 [-0.06804, -0.02630] | -0.05356 [-0.07770, -0.02970] | Supported |

Negative differences favor frozen deletion. Intervals average the two fixed readers within each shared test question before stratified bootstrap resampling (5,000 draws, seed 20261124). They condition on development-fitted scales and these fixed readers. They do not estimate uncertainty from new development samples or a population of architectures.

H1 (all four rescaled frozen-versus-recomputed cells favorable): **criterion unmet**. H2 (all four rescaled frozen-versus-zero cells favorable): **criterion unmet**. MuSiQue BM25 is inconclusive in both contrasts. The three favorable individual cells do not rescue either global conjunction. Individual-cell and secondary intervals are unadjusted for multiple comparisons.

#### Per-reader primary-budget reductions

| Reader | Dataset | BM25 rescaled reduction | RECOMP rescaled reduction |
| --- | --- | --- | --- |
| Qwen2.5-7B | MuSiQue | -0.29% | 2.02% |
| Qwen2.5-7B | 2Wiki | 11.82% | 9.36% |
| Mistral7B-v0.3 | MuSiQue | 2.11% | 1.92% |
| Mistral7B-v0.3 | 2Wiki | 6.52% | 12.97% |

These percentages are descriptive; pooled two-reader significance is not evidence that every individual-reader interval excludes zero.

#### All budgets: paired two-reader contrasts

| Dataset | Budget | BM25 frozen − recomputed [95% CI] | RECOMP frozen − recomputed [95% CI] | BM25 frozen − zero [95% CI] | RECOMP frozen − zero [95% CI] |
| --- | --- | --- | --- | --- | --- |
| MuSiQue | 256 | 0.00658 [-0.00375, 0.01667] | 0.01136 [0.00083, 0.02296] | 0.00657 [-0.00382, 0.01670] | 0.01280 [0.00187, 0.02464] |
| MuSiQue | 512 | -0.00117 [-0.00519, 0.00317] | -0.00444 [-0.00659, -0.00236] | -0.00132 [-0.00543, 0.00310] | -0.00483 [-0.00707, -0.00260] |
| MuSiQue | 1024 | -0.00262 [-0.00488, -0.00017] | 0.00109 [-0.01050, 0.01336] | -0.00315 [-0.00566, -0.00046] | 0.00154 [-0.01331, 0.01722] |
| MuSiQue | 2048 | -0.01138 [-0.02270, 0.00092] | -0.02324 [-0.03740, -0.01068] | -0.01207 [-0.02699, 0.00542] | -0.00100 [-0.02548, 0.02583] |
| 2Wiki | 256 | 0.00903 [-0.01675, 0.03733] | -0.01344 [-0.02263, -0.00454] | 0.01361 [-0.01432, 0.04412] | -0.01586 [-0.02573, -0.00632] |
| 2Wiki | 512 | -0.03963 [-0.06523, -0.01332] | -0.04661 [-0.06804, -0.02630] | -0.05216 [-0.08958, -0.01403] | -0.05356 [-0.07770, -0.02970] |
| 2Wiki | 1024 | -0.03676 [-0.06911, -0.01127] | -0.02634 [-0.04565, -0.01031] | -0.16201 [-0.20638, -0.11678] | -0.16121 [-0.20187, -0.12130] |
| 2Wiki | 2048 | -0.00321 [-0.00888, 0.00146] | -0.00491 [-0.01229, 0.00138] | -0.19776 [-0.24237, -0.15450] | -0.19444 [-0.23954, -0.14967] |

The 512-token comparisons are primary. Budgets 256, 1024 and 2048 are secondary, exploratory and unadjusted. Negative values favor frozen deletion. MuSiQue RECOMP favors recomputation at 256 tokens; both selectors are inconclusive against recomputation on 2Wiki at 2048 tokens. Larger budgets do not imply a monotonic protocol advantage.

#### Development-fitted nonnegative coefficients

| Reader | Dataset | Budget | BM25 frozen | BM25 fixed refill | BM25 recomputed | RECOMP frozen | RECOMP repacked |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | MuSiQue | 256 | 0.48138 | 0.05631 | 0.00343 | 0.56358 | 0.00447 |
| Qwen2.5-7B | MuSiQue | 512 | 0.15394 | 0.01191 | 0.00281 | 0.11325 | 0.01204 |
| Qwen2.5-7B | MuSiQue | 1024 | 0.03605 | 0.01123 | 0.00948 | 0.63813 | 0.15181 |
| Qwen2.5-7B | MuSiQue | 2048 | 0.47572 | 0.18610 | 0.20966 | 0.87041 | 0.86909 |
| Qwen2.5-7B | 2Wiki | 256 | 0.71457 | 0.31486 | 0.07118 | 0.19466 | 0.01493 |
| Qwen2.5-7B | 2Wiki | 512 | 0.77664 | 0.52088 | 0.35873 | 0.39516 | 0.10050 |
| Qwen2.5-7B | 2Wiki | 1024 | 0.96104 | 0.96488 | 0.97196 | 0.87003 | 0.73789 |
| Qwen2.5-7B | 2Wiki | 2048 | 0.96488 | 0.96488 | 0.96488 | 0.96488 | 0.96488 |
| Mistral7B-v0.3 | MuSiQue | 256 | 0.20658 | 0.01515 | 0.00370 | 0.18163 | 0.13763 |
| Mistral7B-v0.3 | MuSiQue | 512 | 0.18415 | 0.05679 | 0.00840 | 0.07049 | 0.00107 |
| Mistral7B-v0.3 | MuSiQue | 1024 | 0.14941 | 0.01622 | 0.01579 | 0.25693 | 0.00543 |
| Mistral7B-v0.3 | MuSiQue | 2048 | 0.49305 | 0.59217 | 0.46004 | 0.72087 | 0.68911 |
| Mistral7B-v0.3 | 2Wiki | 256 | 0.44179 | 0.17159 | 0.06948 | 0.30673 | 0.05554 |
| Mistral7B-v0.3 | 2Wiki | 512 | 0.58364 | 0.33288 | 0.20748 | 0.71316 | 0.67560 |
| Mistral7B-v0.3 | 2Wiki | 1024 | 0.94330 | 0.90633 | 0.90633 | 0.94699 | 0.90633 |
| Mistral7B-v0.3 | 2Wiki | 2048 | 0.97193 | 0.97027 | 0.97027 | 0.97316 | 0.97193 |

#### Unscaled question-average singleton MAE

| Reader | Dataset | Budget | BM25 frozen | BM25 fixed refill | BM25 recomputed | RECOMP frozen | RECOMP repacked |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | MuSiQue | 256 | 0.39696 | 0.46576 | 0.57525 | 0.38047 | 0.43100 |
| Qwen2.5-7B | MuSiQue | 512 | 0.42102 | 0.48879 | 0.55313 | 0.35117 | 0.44565 |
| Qwen2.5-7B | MuSiQue | 1024 | 0.39281 | 0.50751 | 0.52920 | 0.35550 | 0.40245 |
| Qwen2.5-7B | MuSiQue | 2048 | 0.33469 | 0.36801 | 0.37204 | 0.32458 | 0.35421 |
| Qwen2.5-7B | 2Wiki | 256 | 0.56675 | 0.62981 | 0.77845 | 0.52807 | 0.60212 |
| Qwen2.5-7B | 2Wiki | 512 | 0.43658 | 0.50221 | 0.51981 | 0.45041 | 0.52572 |
| Qwen2.5-7B | 2Wiki | 1024 | 0.30285 | 0.32280 | 0.33075 | 0.31101 | 0.33015 |
| Qwen2.5-7B | 2Wiki | 2048 | 0.28544 | 0.28906 | 0.28911 | 0.28847 | 0.29594 |
| Mistral7B-v0.3 | MuSiQue | 256 | 0.20679 | 0.24614 | 0.31347 | 0.19479 | 0.22267 |
| Mistral7B-v0.3 | MuSiQue | 512 | 0.20632 | 0.24976 | 0.30555 | 0.17036 | 0.20076 |
| Mistral7B-v0.3 | MuSiQue | 1024 | 0.20260 | 0.24117 | 0.25685 | 0.17509 | 0.20634 |
| Mistral7B-v0.3 | MuSiQue | 2048 | 0.16567 | 0.20192 | 0.20439 | 0.16351 | 0.19245 |
| Mistral7B-v0.3 | 2Wiki | 256 | 0.48397 | 0.52207 | 0.60798 | 0.40495 | 0.43394 |
| Mistral7B-v0.3 | 2Wiki | 512 | 0.40893 | 0.47480 | 0.51239 | 0.35445 | 0.41858 |
| Mistral7B-v0.3 | 2Wiki | 1024 | 0.25073 | 0.29521 | 0.30215 | 0.24067 | 0.27146 |
| Mistral7B-v0.3 | 2Wiki | 2048 | 0.19072 | 0.19454 | 0.19351 | 0.19373 | 0.19666 |

#### Rescaled question-average singleton MAE

| Reader | Dataset | Budget | BM25 frozen | BM25 fixed refill | BM25 recomputed | RECOMP frozen | RECOMP repacked |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | MuSiQue | 256 | 0.30897 | 0.29792 | 0.29632 | 0.32306 | 0.29597 |
| Qwen2.5-7B | MuSiQue | 512 | 0.29698 | 0.29577 | 0.29611 | 0.28962 | 0.29558 |
| Qwen2.5-7B | MuSiQue | 1024 | 0.29324 | 0.29551 | 0.29568 | 0.30688 | 0.29750 |
| Qwen2.5-7B | MuSiQue | 2048 | 0.28607 | 0.28885 | 0.28965 | 0.30279 | 0.32744 |
| Qwen2.5-7B | 2Wiki | 256 | 0.50360 | 0.50059 | 0.49675 | 0.47091 | 0.48960 |
| Qwen2.5-7B | 2Wiki | 512 | 0.40701 | 0.45553 | 0.46154 | 0.43390 | 0.47868 |
| Qwen2.5-7B | 2Wiki | 1024 | 0.29805 | 0.31887 | 0.32701 | 0.30780 | 0.33647 |
| Qwen2.5-7B | 2Wiki | 2048 | 0.28230 | 0.28585 | 0.28590 | 0.28527 | 0.29256 |
| Mistral7B-v0.3 | MuSiQue | 256 | 0.15254 | 0.15208 | 0.15203 | 0.15092 | 0.15529 |
| Mistral7B-v0.3 | MuSiQue | 512 | 0.14876 | 0.15191 | 0.15197 | 0.14910 | 0.15202 |
| Mistral7B-v0.3 | MuSiQue | 1024 | 0.14884 | 0.15150 | 0.15164 | 0.14459 | 0.15179 |
| Mistral7B-v0.3 | MuSiQue | 2048 | 0.13816 | 0.16299 | 0.15735 | 0.14359 | 0.16540 |
| Mistral7B-v0.3 | 2Wiki | 256 | 0.38960 | 0.38085 | 0.37839 | 0.36335 | 0.37154 |
| Mistral7B-v0.3 | 2Wiki | 512 | 0.35463 | 0.37758 | 0.37936 | 0.32496 | 0.37338 |
| Mistral7B-v0.3 | 2Wiki | 1024 | 0.24390 | 0.28231 | 0.28846 | 0.23575 | 0.25976 |
| Mistral7B-v0.3 | 2Wiki | 2048 | 0.18815 | 0.19196 | 0.19097 | 0.19182 | 0.19435 |

#### Rescaled pooled normalized MAE

| Reader | Dataset | Budget | BM25 frozen | BM25 fixed refill | BM25 recomputed | RECOMP frozen | RECOMP repacked |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | MuSiQue | 256 | 1.04276 | 1.00544 | 1.00007 | 1.09031 | 0.99887 |
| Qwen2.5-7B | MuSiQue | 512 | 1.00228 | 0.99819 | 0.99934 | 0.97745 | 0.99755 |
| Qwen2.5-7B | MuSiQue | 1024 | 0.98966 | 0.99731 | 0.99790 | 1.03568 | 1.00402 |
| Qwen2.5-7B | MuSiQue | 2048 | 0.96547 | 0.97485 | 0.97755 | 1.02188 | 1.10509 |
| Qwen2.5-7B | 2Wiki | 256 | 1.02533 | 1.01920 | 1.01139 | 0.95876 | 0.99682 |
| Qwen2.5-7B | 2Wiki | 512 | 0.82866 | 0.92746 | 0.93970 | 0.88341 | 0.97460 |
| Qwen2.5-7B | 2Wiki | 1024 | 0.60682 | 0.64923 | 0.66579 | 0.62668 | 0.68506 |
| Qwen2.5-7B | 2Wiki | 2048 | 0.57476 | 0.58200 | 0.58210 | 0.58082 | 0.59565 |
| Mistral7B-v0.3 | MuSiQue | 256 | 1.00306 | 1.00005 | 0.99972 | 0.99241 | 1.02116 |
| Mistral7B-v0.3 | MuSiQue | 512 | 0.97819 | 0.99891 | 0.99932 | 0.98047 | 0.99963 |
| Mistral7B-v0.3 | MuSiQue | 1024 | 0.97873 | 0.99621 | 0.99715 | 0.95080 | 0.99814 |
| Mistral7B-v0.3 | MuSiQue | 2048 | 0.90853 | 1.07175 | 1.03470 | 0.94419 | 1.08764 |
| Mistral7B-v0.3 | 2Wiki | 256 | 1.03945 | 1.01612 | 1.00954 | 0.96942 | 0.99129 |
| Mistral7B-v0.3 | 2Wiki | 512 | 0.94617 | 1.00740 | 1.01215 | 0.86700 | 0.99620 |
| Mistral7B-v0.3 | 2Wiki | 1024 | 0.65072 | 0.75322 | 0.76961 | 0.62900 | 0.69305 |
| Mistral7B-v0.3 | 2Wiki | 2048 | 0.50200 | 0.51217 | 0.50951 | 0.51178 | 0.51853 |

Zero prediction has pooled NMAE 1. Pooled weighting and primary question-average MAE differ when source counts vary.

#### Rescaled top-source tie credit (%)

| Reader | Dataset | Budget | BM25 frozen | BM25 fixed refill | BM25 recomputed | RECOMP frozen | RECOMP repacked |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | MuSiQue | 256 | 22.92 | 20.83 | 21.75 | 25.83 | 23.33 |
| Qwen2.5-7B | MuSiQue | 512 | 30.42 | 27.92 | 28.96 | 32.50 | 30.83 |
| Qwen2.5-7B | MuSiQue | 1024 | 40.00 | 35.42 | 33.33 | 41.67 | 41.25 |
| Qwen2.5-7B | MuSiQue | 2048 | 49.58 | 50.00 | 49.58 | 48.33 | 50.42 |
| Qwen2.5-7B | 2Wiki | 256 | 44.17 | 41.25 | 39.38 | 45.00 | 41.25 |
| Qwen2.5-7B | 2Wiki | 512 | 56.67 | 55.00 | 54.58 | 53.75 | 50.00 |
| Qwen2.5-7B | 2Wiki | 1024 | 65.83 | 64.17 | 63.33 | 66.25 | 65.83 |
| Qwen2.5-7B | 2Wiki | 2048 | 66.25 | 64.17 | 64.58 | 65.83 | 65.42 |
| Mistral7B-v0.3 | MuSiQue | 256 | 36.67 | 32.50 | 31.98 | 40.00 | 36.67 |
| Mistral7B-v0.3 | MuSiQue | 512 | 45.83 | 40.83 | 40.62 | 46.67 | 42.08 |
| Mistral7B-v0.3 | MuSiQue | 1024 | 51.25 | 50.83 | 52.08 | 55.83 | 56.25 |
| Mistral7B-v0.3 | MuSiQue | 2048 | 67.50 | 66.25 | 65.42 | 68.33 | 67.92 |
| Mistral7B-v0.3 | 2Wiki | 256 | 37.08 | 38.75 | 37.29 | 46.25 | 43.33 |
| Mistral7B-v0.3 | 2Wiki | 512 | 56.67 | 52.50 | 53.33 | 57.08 | 58.33 |
| Mistral7B-v0.3 | 2Wiki | 1024 | 75.42 | 75.00 | 74.58 | 77.08 | 75.83 |
| Mistral7B-v0.3 | 2Wiki | 2048 | 81.67 | 80.83 | 80.83 | 81.25 | 81.25 |

Fractional credit handles ties. Raw top-effect magnitude must exceed 1e-6; the next table gives denominators. A positive scalar does not change source ordering.

#### Rank diagnostic denominators

| Reader | Dataset | Budget | BM25 frozen | BM25 fixed refill | BM25 recomputed | RECOMP frozen | RECOMP repacked |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | MuSiQue | 256 | 240 | 240 | 240 | 240 | 240 |
| Qwen2.5-7B | MuSiQue | 512 | 240 | 240 | 240 | 240 | 240 |
| Qwen2.5-7B | MuSiQue | 1024 | 240 | 240 | 240 | 240 | 240 |
| Qwen2.5-7B | MuSiQue | 2048 | 240 | 240 | 240 | 240 | 240 |
| Qwen2.5-7B | 2Wiki | 256 | 240 | 240 | 240 | 240 | 240 |
| Qwen2.5-7B | 2Wiki | 512 | 240 | 240 | 240 | 240 | 240 |
| Qwen2.5-7B | 2Wiki | 1024 | 240 | 240 | 240 | 240 | 240 |
| Qwen2.5-7B | 2Wiki | 2048 | 240 | 240 | 240 | 240 | 240 |
| Mistral7B-v0.3 | MuSiQue | 256 | 240 | 240 | 240 | 240 | 240 |
| Mistral7B-v0.3 | MuSiQue | 512 | 240 | 240 | 240 | 240 | 240 |
| Mistral7B-v0.3 | MuSiQue | 1024 | 240 | 240 | 240 | 240 | 240 |
| Mistral7B-v0.3 | MuSiQue | 2048 | 240 | 240 | 240 | 240 | 240 |
| Mistral7B-v0.3 | 2Wiki | 256 | 240 | 240 | 240 | 240 | 240 |
| Mistral7B-v0.3 | 2Wiki | 512 | 240 | 240 | 240 | 240 | 240 |
| Mistral7B-v0.3 | 2Wiki | 1024 | 240 | 240 | 240 | 240 | 240 |
| Mistral7B-v0.3 | 2Wiki | 2048 | 240 | 240 | 240 | 240 | 240 |

#### Zero-effect baseline: question-average MAE

| Reader | Dataset | Zero MAE |
| --- | --- | --- |
| Qwen2.5-7B | MuSiQue | 0.29630 |
| Qwen2.5-7B | 2Wiki | 0.49116 |
| Mistral7B-v0.3 | MuSiQue | 0.15207 |
| Mistral7B-v0.3 | 2Wiki | 0.37481 |

The zero MAE is independent of compression budget because the raw reference is unchanged.

#### Omitted evidence and source coverage

| Reader | Dataset | Budget | Selector | Sources omitted (%) | Mean absolute raw effect on omitted sources |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | MuSiQue | 256 | BM25 | 75.19 | 0.21316 |
| Qwen2.5-7B | MuSiQue | 256 | RECOMP | 80.52 | 0.20170 |
| Qwen2.5-7B | MuSiQue | 512 | BM25 | 56.73 | 0.19578 |
| Qwen2.5-7B | MuSiQue | 512 | RECOMP | 68.81 | 0.16816 |
| Qwen2.5-7B | MuSiQue | 1024 | BM25 | 29.85 | 0.18680 |
| Qwen2.5-7B | MuSiQue | 1024 | RECOMP | 47.75 | 0.14645 |
| Qwen2.5-7B | MuSiQue | 2048 | BM25 | 5.21 | 0.24223 |
| Qwen2.5-7B | MuSiQue | 2048 | RECOMP | 18.56 | 0.13831 |
| Qwen2.5-7B | 2Wiki | 256 | BM25 | 56.88 | 0.21908 |
| Qwen2.5-7B | 2Wiki | 256 | RECOMP | 64.12 | 0.20666 |
| Qwen2.5-7B | 2Wiki | 512 | BM25 | 24.75 | 0.18072 |
| Qwen2.5-7B | 2Wiki | 512 | RECOMP | 40.21 | 0.14866 |
| Qwen2.5-7B | 2Wiki | 1024 | BM25 | 3.79 | 0.15586 |
| Qwen2.5-7B | 2Wiki | 1024 | RECOMP | 12.00 | 0.10872 |
| Qwen2.5-7B | 2Wiki | 2048 | BM25 | 0.04 | 0.00057 |
| Qwen2.5-7B | 2Wiki | 2048 | RECOMP | 0.92 | 0.08802 |
| Mistral7B-v0.3 | MuSiQue | 256 | BM25 | 78.31 | 0.10087 |
| Mistral7B-v0.3 | MuSiQue | 256 | RECOMP | 83.02 | 0.09562 |
| Mistral7B-v0.3 | MuSiQue | 512 | BM25 | 61.85 | 0.09342 |
| Mistral7B-v0.3 | MuSiQue | 512 | RECOMP | 71.52 | 0.08406 |
| Mistral7B-v0.3 | MuSiQue | 1024 | BM25 | 35.79 | 0.09802 |
| Mistral7B-v0.3 | MuSiQue | 1024 | RECOMP | 53.31 | 0.07119 |
| Mistral7B-v0.3 | MuSiQue | 2048 | BM25 | 9.00 | 0.11832 |
| Mistral7B-v0.3 | MuSiQue | 2048 | RECOMP | 25.67 | 0.04934 |
| Mistral7B-v0.3 | 2Wiki | 256 | BM25 | 61.83 | 0.23351 |
| Mistral7B-v0.3 | 2Wiki | 256 | RECOMP | 67.62 | 0.19520 |
| Mistral7B-v0.3 | 2Wiki | 512 | BM25 | 31.58 | 0.26644 |
| Mistral7B-v0.3 | 2Wiki | 512 | RECOMP | 46.50 | 0.17598 |
| Mistral7B-v0.3 | 2Wiki | 1024 | BM25 | 5.75 | 0.17212 |
| Mistral7B-v0.3 | 2Wiki | 1024 | RECOMP | 16.62 | 0.13662 |
| Mistral7B-v0.3 | 2Wiki | 2048 | BM25 | 0.04 | 0.20346 |
| Mistral7B-v0.3 | 2Wiki | 2048 | RECOMP | 1.58 | 0.07870 |

Coverage is shared by policies with the same selector because factual memory is identical. Frozen effects on omitted sources are exactly zero; omitted sources can still have nonzero raw effects. These are descriptive coverage statistics, not causal explained fractions.

#### Matched-length donor controls at 512 tokens

| Reader | Dataset | Selector | Questions | With replacement tokens | Actual − donor error [95% CI] |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | MuSiQue | BM25 | 240 | 237 | 0.00629 [-0.13000, 0.14456] |
| Qwen2.5-7B | MuSiQue | RECOMP | 240 | 237 | -0.01963 [-0.22739, 0.18808] |
| Qwen2.5-7B | 2Wiki | BM25 | 240 | 230 | -0.00932 [-0.17911, 0.16420] |
| Qwen2.5-7B | 2Wiki | RECOMP | 240 | 230 | 0.13081 [-0.00698, 0.28380] |
| Mistral7B-v0.3 | MuSiQue | BM25 | 240 | 238 | 0.05911 [-0.06194, 0.20355] |
| Mistral7B-v0.3 | MuSiQue | RECOMP | 240 | 240 | 0.01252 [-0.07181, 0.09888] |
| Mistral7B-v0.3 | 2Wiki | BM25 | 240 | 234 | 0.12593 [-0.00884, 0.27532] |
| Mistral7B-v0.3 | 2Wiki | RECOMP | 240 | 234 | 0.07733 [-0.05132, 0.21553] |

All eight intervals include zero. Each question contributes one hash-selected eligible deletion per selector. Actual and donor branches share length and compact positions; only newly admitted token content changes. The BM25 actual branch uses fixed-ranking repacking. These controls use unscaled effects, are secondary/unadjusted, and include all test questions, including those admitting no new tokens. Donors are cross-question text, not neutral or guaranteed irrelevant padding. These results do not isolate a pure length effect or establish a replacement-content explanation.

#### Prespecified scope and unavailable measurements

The final fresh-study aggregate reports singleton error, rescaling, top-source credit, omitted-source coverage and donor controls. It does not report fresh-study generated-answer F1 or joint-deletion accuracy; those are not inferred from likelihood errors. Earlier-study QA and source-pair tables above retain their original scope. The study is complete; no result cells are intentionally pending.

### Provenance

Main aggregate SHA256: `2f5ea9a3d131aa5600beb45aea27ca4f8166ed605ead158fac91d14e574f408a`.

Final fresh-study aggregate SHA256: `3b40f665afcdae73756c1c3a35531d16d656aa2919d3eb8dde001f277dc7a0e6`.

[Full final aggregate](research/v5/STABILITY_FINAL_RESULTS.json) · [Frozen protocol](research/v5/STABILITY_PROTOCOL.md) · [Runtime pins](research/v5/STABILITY_RUNTIME.json). Display rounding does not alter interval-based decisions.
