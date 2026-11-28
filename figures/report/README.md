# Figures for the final research report

All five figures are drawn in TikZ or PGFPlots. Published outputs are PNG previews, SVG vectors and editable LaTeX/data sources. No PDF report or figure pack is produced by the current builder.

| Figure | Content | Preview | Source |
| --- | --- | --- | --- |
| Source-removal protocols | Raw reference, frozen removal and recomputed selection with a common answer target | [PNG](method_flow.png) · [SVG](method_flow.svg) | [TikZ](latex/method_flow.tikz.tex) |
| Development-only rescaling | Separate fitting and held-out evaluation in the completed study | [PNG](calibration_flow.png) · [SVG](calibration_flow.svg) | [TikZ](latex/calibration_flow.tikz.tex) |
| Four-reader generalization | Six unscaled primary contrasts at 512 tokens | [PNG](completed_results.png) · [SVG](completed_results.svg) | [PGFPlots](latex/completed_results.tikz.tex) |
| Same-cohort rescaling comparison | Four primary two-reader contrasts before and after effect rescaling | [PNG](rescaling_results.png) · [SVG](rescaling_results.svg) | [PGFPlots](latex/rescaling_results.tikz.tex) |
| Budget dependence | Rescaled two-reader protocol differences at all four budgets | [PNG](budget_results.png) · [SVG](budget_results.svg) | [PGFPlots](latex/budget_results.tikz.tex) |

Negative plotted differences favor frozen deletion. Zero lines represent equal protocol errors, not the zero-effect prediction baseline. The fresh-study intervals condition on development-fitted scales and the fixed readers; non-512 comparisons are exploratory and unadjusted. Error reduction is not an answer-accuracy improvement.

## Rebuild

From the repository root:

```sh
python make_report_figures.py
```

Tectonic and PyMuPDF are required. Compilation intermediates are confined to an automatically removed temporary directory; exported files are PNG/SVG only. The final-study plot data are regenerated from the frozen JSON. `--regenerate` additionally regenerates the original method, flow and generalization sources from the Python definitions.

[LaTeX master](latex/report_figures.tex) · [Shared styles](latex/preamble.tex) · [Four-reader aggregate](../../research/v4/GENERALIZATION_RESULTS.json) · [Final fresh-study aggregate](../../research/v5/STABILITY_FINAL_RESULTS.json)
