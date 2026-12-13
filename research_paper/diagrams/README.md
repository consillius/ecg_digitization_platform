# Architecture diagrams

Structurizr DSL workspace following `docs/structurizer-style.md`. The model is in `model/`, the views and the verbatim styles block in `workspace.dsl`, and every rendered view in `model/rendered/<group>/` as SVG and vector PDF (the PDFs are what LaTeX includes). Render again with `./render.sh` (Docker, or set `STRUCTURIZR_CLI` and `PLANTUML_JAR`).

| View | What it shows | Paper use |
|---|---|---|
| `context` | The platform, its user, the digitizer and the dataset | Introduction or Methodology opener |
| `containers` | All five planes and every artifact store, with data flow | System architecture schematic |
| `containers-runtime` | Only what one `ecgqg run` touches | Optional, smaller alternative |
| `components-core`, `-build`, `-learn`, `-runtime`, `-eval` | Components of each plane | Appendix or supplementary |
| `components-guarantee` | Components across learning and runtime that produce and enforce the false-accept guarantee | Methodology, algorithmic models |
| `seq-run-image` | One image through `ecgqg run`, happy path, numbered steps | Flowchart of the critical runtime path |
| `seq-run-failure` | Failure paths of `ecgqg run` | Flowchart of the failure path, robustness |
| `seq-build-calibrate` | Build time: dataset to calibrated bundle | Methodology, experimental pipeline |
| `sm-page` | Page states; every input ends in exactly one package | Runtime decision flow |
| `sm-lead` | Lead states: accepted, flagged, repaired, with guards | Gate and repair decision flow |
| `deployment-build` | Where each plane ran: RTX 5090 and Mac, git and the rsync handover | Deployment method |
| `deployment-runtime` | The same runtime on two device classes with their own bundles | Deployment method, RQ5 |

As section 5 of the style notes, the PlantUML export renders every edge dashed and edge labels smaller than 22 pt; Structurizr Lite shows the full style.
