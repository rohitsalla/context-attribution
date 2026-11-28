# TikZ and PGFPlots sources

The master `report_figures.tex` contains five figures: source-removal protocols, development-only effect rescaling, four-reader generalization, the same-cohort unscaled/rescaled comparison, and budget dependence. All experimental cohorts are complete.

Each `.tikz.tex` file contains editable labels and layout. The `.dat` files contain the plotted estimates and asymmetric interval distances at full available floating-point precision. `preamble.tex` defines common colors, fonts and geometry.

From the repository root, `python make_report_figures.py` compiles the sources and exports PNG/SVG only, using temporary compilation products that are removed automatically. Tectonic and PyMuPDF are required. `--regenerate` recreates the original three sources from the Python definitions as well as updating final-study charts.

The four-reader chart uses `research/v4/GENERALIZATION_RESULTS.json`; final fresh-cohort charts use `research/v5/STABILITY_FINAL_RESULTS.json`. The final rescaled all-settings criteria were unmet. Figures preserve inconclusive intervals and secondary budget reversals.
