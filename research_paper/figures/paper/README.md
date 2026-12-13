# Figures chosen for the paper

These seven figures are the paper's complete set. Every other figure in `research_paper/` is supplementary and stays out of the paper; its numbers go into tables or text.

| File | Paper use | Source |
|---|---|---|
| `fig1_architecture.pdf` | System architecture: planes, stages, stores, data flow, and the machine each stage ran on (deployment) | `research_paper/paper_figures/fig_arch_build.tex` |
| `fig2_runtime_flowchart.pdf` | Flowchart of the critical runtime path: one image, then each lead region, through `ecgqg run` | `research_paper/paper_figures/fig_runtime_flowchart.tex` |
| `fig3_ranking_rq1_rq3.pdf` | RQ1 and RQ3: Spearman and AUROC of the inspector, single members, ablations and both baselines, with 90 % record-bootstrap intervals | `research_paper/analysis/make_figures.py` (`fig_rq1_ranking`) |
| `fig4_far_validity_rq2.pdf` | RQ2: realised false-accept rate against the target at all nine operating points | `make_figures.py` (`fig_rq2_far_validity`) |
| `fig5_subgroups_rq5.pdf` | RQ5 stress test (degradation): false-accept rate and yield by acquisition type and artifact | `make_figures.py` (`fig_rq5_breakdown`) |
| `fig6_device_transfer_rq5.pdf` | RQ5 device transfer: Mac (MPS) against RTX 5090 (CUDA) thresholds and scores | `make_figures.py` (`fig_rq5_device_transfer`) |
| `fig7_runtime_examples.pdf` | Qualitative evidence: three held-out pages through `ecgqg run` (input, output overlay, per-lead decision against ground truth) | `research_paper/analysis/make_runtime_examples.py`; data in `research_paper/runtime_examples/` |

Figures 1 and 2 are TikZ (compile each `.tex` with pdflatex from `research_paper/paper_figures/`); figures 3 to 7 are matplotlib, regenerated from stored results by `analysis/make_figures.py` (3 to 6) and `analysis/make_runtime_examples.py` (7).
