# Final rescaling and budget study

Verified 28 November 2026 at 18:23 Eastern. All 32 full GPU shards, both smoke tests, and the final CPU analysis completed. The study evaluates two fixed readers on 644 unique questions (1,288 reader-question evaluations), including separate development and held-out test splits. Four budgets share questions and are not independent samples.

## Primary conclusions

- The prespecified all-settings rescaling-robust gain criterion was unmet.
- The prespecified all-settings absolute usefulness versus zero criterion was unmet.
- At the primary 512-token budget, the two-reader mean favors frozen deletion for RECOMP on both datasets and BM25 on 2Wiki, with paired 95% intervals excluding zero. MuSiQue BM25 is inconclusive for both contrasts.
- These results support a conditional selector- and dataset-dependent advantage. They do not establish universal superiority or significance for every individual reader.

Effect rescaling fits a separate nonnegative coefficient to development raw-effect labels for each reader, benchmark, budget, and policy. It is not probability calibration. Test questions are not used to fit coefficients. Bootstrap intervals condition on fitted scales and these fixed readers, with 5,000 stratified question resamples.

## Primary budget: per-reader descriptive results

| Reader | Dataset | BM25 rescaled error reduction | RECOMP rescaled error reduction |
| --- | --- | ---: | ---: |
| qwen7 | musique | -0.29% | 2.02% |
| qwen7 | 2wiki | 11.82% | 9.36% |
| mistral7 | musique | 2.11% | 1.92% |
| mistral7 | 2wiki | 6.52% | 12.97% |

Positive percentages indicate lower error with frozen deletion. Individual-reader percentages are descriptive here; the following intervals assess the prespecified two-reader average. BM25 recomputes ranking and packing, whereas RECOMP repacks a fixed ranking.

## Primary budget: paired two-reader contrasts

| Dataset | Selector | Frozen − recomputed MAE (95% CI) | Frozen − zero MAE (95% CI) |
| --- | --- | --- | --- |
| musique | BM25 | -0.00117 [-0.00519, 0.00317] | -0.00132 [-0.00543, 0.00310] |
| musique | RECOMP | -0.00444 [-0.00659, -0.00236] | -0.00483 [-0.00707, -0.00260] |
| 2wiki | BM25 | -0.03963 [-0.06523, -0.01332] | -0.05216 [-0.08958, -0.01403] |
| 2wiki | RECOMP | -0.04661 [-0.06804, -0.02630] | -0.05356 [-0.07770, -0.02970] |

Negative differences favor frozen deletion. The MuSiQue BM25 intervals include zero; the other three cells favor frozen deletion against both comparators. The primary rule required all four cells to pass.

## Secondary budget results

| Dataset | Budget | BM25 frozen − recomputed MAE (95% CI) | RECOMP frozen − recomputed MAE (95% CI) |
| --- | ---: | --- | --- |
| musique | 256 | 0.00658 [-0.00375, 0.01667] | 0.01136 [0.00083, 0.02296] |
| musique | 512 | -0.00117 [-0.00519, 0.00317] | -0.00444 [-0.00659, -0.00236] |
| musique | 1024 | -0.00262 [-0.00488, -0.00017] | 0.00109 [-0.01050, 0.01336] |
| musique | 2048 | -0.01138 [-0.02270, 0.00092] | -0.02324 [-0.03740, -0.01068] |
| 2wiki | 256 | 0.00903 [-0.01675, 0.03733] | -0.01344 [-0.02263, -0.00454] |
| 2wiki | 512 | -0.03963 [-0.06523, -0.01332] | -0.04661 [-0.06804, -0.02630] |
| 2wiki | 1024 | -0.03676 [-0.06911, -0.01127] | -0.02634 [-0.04565, -0.01031] |
| 2wiki | 2048 | -0.00321 [-0.00888, 0.00146] | -0.00491 [-0.01229, 0.00138] |

Budgets other than 512 are secondary and exploratory; intervals are unadjusted for multiplicity.

## Paper interpretation

The defensible contribution is an audit of attribution fidelity under compression and selection changes. Earlier unscaled gains should be interpreted alongside development-fitted effect rescaling and the zero-effect baseline. Residual gains survive in three of four primary dataset-selector comparisons across the two fixed readers, while the broad all-settings hypothesis fails. This limitation belongs in the abstract and conclusions rather than being omitted.

The present results alone do not isolate a pure context-length effect, establish that replacement content is irrelevant, or prove a downstream answer-quality benefit. Matched-length donors change content and are not neutral padding. The raw JSON includes coverage, top-source tie credit, replacement-control summaries, fitted coefficients, and all budget metrics for further analysis.

## Artifacts

- [Full frozen analysis output](STABILITY_FINAL_RESULTS.json)
- [Prespecified protocol](STABILITY_PROTOCOL.md)
- [Earlier Qwen-only interim report](QWEN_STABILITY_INTERIM.md)

ARC source root: `context-attribution-stability-b74241d805ce`. Final GPU job: `8976115` (completed, exit 0). Final analysis: `8976116` (completed, exit 0). No unresolved process failures were found. Planned prelimit requeues on Mistral MuSiQue recovered successfully.
