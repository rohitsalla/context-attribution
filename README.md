# Source Influence After Context Compression

Project report · Final results · 28 November 2026

## Abstract

The project establishes that the source-removal protocol materially changes attribution fidelity under context compression. The broad unscaled improvement replicates across the tested readers and selectors, but development-only effect rescaling substantially narrows it. The final evidence supports a conditional protocol advantage rather than a universally faithful attribution method, a pairing-specific training breakthrough, or a demonstrated answer-quality or efficiency improvement.

The completed four-reader study spans HotpotQA, MuSiQue and 2WikiMultihopQA. At 512 tokens, frozen deletion reduces unscaled attribution error by 20.8–26.8% for BM25 and 10.6–13.3% for extractive RECOMP in the four-reader averages. A separate fresh-cohort study evaluates Qwen2.5-7B and Mistral-7B with development-fitted effect rescaling. At its primary 512-token budget, three of four dataset–selector contrasts favor frozen deletion against recomputation and zero prediction. MuSiQue BM25 is inconclusive, so both prespecified all-settings criteria are unmet.

## Measurement and policies

For a fixed answer generated from the full context, source influence is the change in mean answer-token log probability after source deletion. Attribution MAE compares compressed-context effects with this declared full-context reference; lower is better. Frozen deletion removes only the selected chunks of the deleted source. Fixed-ranking refill repacks surviving candidates under their original ordering. Recomputed BM25 refits ranking and packing; extractive RECOMP repacks independently scored sentences. All compressed deletion policies share their original memory and answer target.

![Source-removal protocols](figures/report/method_flow.png)

## Completed experiments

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

## Four-reader generalization: unscaled effects

Readers are Qwen2.5-7B, Llama-3.1-8B, Mistral-7B-v0.3 and Qwen2.5-14B. Hotpot contributes 400 questions, MuSiQue 240 and 2Wiki 200. Hotpot is a reused replication cohort; these questions are not counted as new confirmation for each follow-up.

| Dataset | Selector | Frozen MAE | Recomputed MAE | Reduction | Paired 95% CI |
| --- | --- | --- | --- | --- | --- |
| Hotpot (400) | BM25 | 0.4705 | 0.6346 | 25.9% | [-0.2308, -0.1116] |
| Hotpot (400) | RECOMP | 0.5018 | 0.5785 | 13.3% | [-0.1074, -0.0499] |
| MuSiQue (240) | BM25 | 0.2816 | 0.3847 | 26.8% | [-0.1450, -0.0694] |
| MuSiQue (240) | RECOMP | 0.2791 | 0.3209 | 13.0% | [-0.0565, -0.0282] |
| 2Wiki (200) | BM25 | 0.4307 | 0.5440 | 20.8% | [-0.1739, -0.0606] |
| 2Wiki (200) | RECOMP | 0.4292 | 0.4799 | 10.6% | [-0.0954, -0.0137] |

Intervals concern paired frozen-minus-recomputed question-average MAE. Negative values favor frozen deletion. Percent reductions use ratios of averaged MAEs. All six reader-average intervals favor frozen deletion. However, frozen pooled normalized error remains worse than zero prediction in 6/12 BM25 and 4/12 RECOMP reader–dataset cells; ranking and deletion-answer diagnostics improve inconsistently.

## Final fresh-cohort study: effect rescaling

Both readers and all 32 full shards completed. The 644 fresh questions comprise 164 development and 480 held-out test questions. The study contains 1,288 reader–question evaluations and 5,152 repeated reader–question–budget configurations. Language-model weights remain fixed. A nonnegative effect scale is fitted separately for each reader, dataset, budget and policy using development questions only. This is effect rescaling, not probability calibration.

| Dataset | Selector | Unscaled frozen | Unscaled recomputed | Reduction | Rescaled frozen | Rescaled recomputed | Reduction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MuSiQue | BM25 | 0.31367 | 0.42934 | 26.94% | 0.22287 | 0.22404 | 0.52% |
| MuSiQue | RECOMP | 0.26076 | 0.32320 | 19.32% | 0.21936 | 0.22380 | 1.98% |
| 2Wiki | BM25 | 0.42276 | 0.51610 | 18.09% | 0.38082 | 0.42045 | 9.43% |
| 2Wiki | RECOMP | 0.40243 | 0.47215 | 14.77% | 0.37943 | 0.42603 | 10.94% |

The above before/after rescaling comparison uses the same fresh questions. It does not compare different cohorts.

| Dataset | Selector | Frozen − recomputed MAE [95% CI] | Frozen − zero MAE [95% CI] | Cell-level result |
| --- | --- | --- | --- | --- |
| MuSiQue | BM25 | -0.00117 [-0.00519, 0.00317] | -0.00132 [-0.00543, 0.00310] | Inconclusive |
| MuSiQue | RECOMP | -0.00444 [-0.00659, -0.00236] | -0.00483 [-0.00707, -0.00260] | Supported |
| 2Wiki | BM25 | -0.03963 [-0.06523, -0.01332] | -0.05216 [-0.08958, -0.01403] | Supported |
| 2Wiki | RECOMP | -0.04661 [-0.06804, -0.02630] | -0.05356 [-0.07770, -0.02970] | Supported |

The intervals average the two fixed readers within question before stratified bootstrap resampling. They condition on the fitted development scales. The primary rule required all four cells to pass: **H1, rescaling-robust gain, was unmet; H2, absolute usefulness against zero, was unmet.** Individual favorable cells are not a substitute for those predefined conjunctions.

![Unscaled and rescaled fresh-cohort contrasts](figures/report/rescaling_results.png)

| Reader | Dataset | BM25 rescaled reduction | RECOMP rescaled reduction |
| --- | --- | --- | --- |
| Qwen2.5-7B | MuSiQue | -0.29% | 2.02% |
| Qwen2.5-7B | 2Wiki | 11.82% | 9.36% |
| Mistral7B-v0.3 | MuSiQue | 2.11% | 1.92% |
| Mistral7B-v0.3 | 2Wiki | 6.52% | 12.97% |

Individual-reader percentages are descriptive; two-reader-average significance does not establish significance for every reader separately. Full policy-by-budget MAEs, coefficients, normalized error, rankings, coverage and donor controls appear in the numerical appendix.

## Project-level conclusion

The project establishes that the source-removal protocol materially changes attribution fidelity under context compression. The broad unscaled improvement replicates across the tested readers and selectors, but development-only effect rescaling substantially narrows it. The final evidence supports a conditional protocol advantage rather than a universally faithful attribution method, a pairing-specific training breakthrough, or a demonstrated answer-quality or efficiency improvement.

The strongest residual evidence is 2Wiki at 512 tokens: rescaled MAE falls by 9.43% for BM25 and 10.94% for RECOMP in the two-reader averages. MuSiQue RECOMP retains a smaller 1.98% reduction; MuSiQue BM25 is inconclusive. Larger budgets do not yield a monotonic relative advantage, and all eight matched-length donor intervals include zero. A pure replacement-content or context-length mechanism remains unresolved. Factual answer quality is shared between deletion policies by construction, not improved by changing the audit protocol.

## Materials

[Eight-page paper PDF](output/pdf/context_attribution_neurips2025.pdf) · [LaTeX source and previews](paper/neurips2025/README.md) · [Academic report](FINAL_REPORT_DESIGN.md) · [Complete numerical tables and historical controls](research/PRESENTATION_TABLES.md) · [Final fresh-study JSON](research/v5/STABILITY_FINAL_RESULTS.json) · [Four-reader JSON](research/v4/GENERALIZATION_RESULTS.json) · [Frozen fresh-study protocol](research/v5/STABILITY_PROTOCOL.md) · [LaTeX figure sources](figures/report/latex/report_figures.tex)

## Reproducibility

The frozen studies record checkpoint revisions, data hashes, source hashes, FP32 runtime settings, source ownership and restart receipts. Repeated factual scores and sampled raw-deletion endpoints passed the numerical gates in the completed final study. The primary metric weights each question equally; pooled normalized error is a separate diagnostic. Raw deletion is an explicitly chosen reference, not ground-truth causal credit or citation correctness. Question-disjointness does not establish absence of source-document, pretraining or selector-training overlap.

```sh
git clone https://github.com/rohitsalla/context-attribution.git
cd context-attribution
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python build_presentation_readme.py
python make_report_figures.py
```

The document builder reads the published aggregate JSON files; it does not rerun models or alter frozen analyses. The figure builder compiles TikZ/PGFPlots and exports PNG/SVG only. It requires Tectonic and PyMuPDF; any compilation intermediate is temporary. The separate paper builder generates the eight-page PDF. Model inference additionally requires the model dependencies, cached pinned weights and the runtime specified in [STABILITY_RUNTIME.json](research/v5/STABILITY_RUNTIME.json). Model weights are not redistributed.

The original replay and training experiments remain archived with their original scopes: [prototype](RESULTS.md), [anchored results](research/v4/ANCHORED_RESULTS.md), [FP32 controls](research/v4/FP32_COMPLETE_RESULTS.md), [selection follow-up](research/v4/HELDOUT_FOLLOWUP_RESULTS.md). The fixture backend tests infrastructure and is not research evidence. Official optimized ContextCite and AttriBoT comparisons, independent human audit, and deployment-cost validation were not completed; no efficiency or uniquely correct attribution claim is made.
