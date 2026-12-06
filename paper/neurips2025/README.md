# Eight-page NeurIPS-format project paper

**Source Deletion After Context Compression: Evidence Reselection and Effect Rescaling**

This is a course project report using the unchanged official NeurIPS 2025 style. It is not represented as a NeurIPS submission or publication. The compiled paper has **eight pages total, including references and the group-member contribution statement**.

Authors, in the requested order:

1. Rohit Salla
2. Haissam Adam
3. Vikram Muruganandam
4. Manoj Saravanan

All four members are credited with equal overall contribution. The paper states their shared roles in formulation/literature review, approach and implementation, experiments, analysis, and writing.

## Contents

The paper includes motivation, related work, the proposed audit approach and equations, experimental design, final results, discussion, limitations, future work, and member roles. Seven tables and two native LaTeX figures summarize the completed studies. The text gives the error reductions, fitted coefficients, confidence intervals, and failed criteria explicitly. Both final rescaled criteria requiring improvement in all four primary cells are unmet.

- [Download the revised PDF](../../output/pdf/context_attribution_neurips2025.pdf)
- [Main LaTeX source](main.tex)
- [Author and contribution definitions](members.tex)
- [Bibliography](references.bib)
- [Resolved bibliography](main.bbl)
- [Page-count and layout verification](verification.json)
- [Official style provenance](style_provenance.json)
- [Source bundle](../context_attribution_neurips2025_source.zip)

## Page previews

[1](preview/page-1.png) · [2](preview/page-2.png) · [3](preview/page-3.png) · [4](preview/page-4.png) · [5](preview/page-5.png) · [6](preview/page-6.png) · [7](preview/page-7.png) · [8](preview/page-8.png)

## Overleaf

Upload the source ZIP as a new Overleaf project, set `main.tex` as the main document, and compile with XeLaTeX (the engine family used by Tectonic). The tables, data files, style, bibliography and figure sources are included. No repository checkout or GPU is required to compile the paper. Recheck the eight-page count after any edits or compiler changes.

## Local PDF build and verification

Install Tectonic and the Python package PyMuPDF, then run:

```sh
python build.py --pdf-output context_attribution_neurips2025.pdf
```

The builder regenerates six numerical tables and plot data from the bundled frozen aggregate JSON, verifies the official style hash, compiles in a temporary directory, requires exactly eight pages with resolved references and no overfull boxes, and exports eight PNG previews. It saves the PDF, resolved bibliography, verification receipt, and eight PNG previews. The source ZIP excludes the PDF; download the PDF separately using the link above.

The style comes from the [official archive](https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip). Its fonts and text geometry are not reduced to reach the page limit. Underfull-box warnings from the template's flush-bottom float layout may occur; all eight rendered pages were visually reviewed.

Full policy-by-budget results, earlier controls, and original trace provenance remain in the [project report](../../FINAL_REPORT_DESIGN.md) and [complete numerical tables](../../research/PRESENTATION_TABLES.md). This concise paper does not relabel development experiments or reused cohorts as independent confirmation.
