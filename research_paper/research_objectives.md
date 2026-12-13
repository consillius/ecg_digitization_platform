# Research Objective and Research Questions

Pinned on 2026-12-12, before writing begins. The objective and questions are derived from the finished platform and its stored evidence, so each one is answered by artifacts that already exist (or that E2 is producing) and needs no new experiment.

## Title (chosen 2026-12-12)

From Paper to Trusted Signal: A Deployable Pipeline for Error-Certified ECG Digitization

"Error-certified" refers to the statistical certification of accepted leads (a finite-sample bound on the false-accept rate), not to every output signal; the paper must say this in the abstract and introduction.

## Author and submission (decided 2026-12-13)

Single author: Salahiddin Ruziev, Department of Computer Science, School of Engineering, Central Asian University, Tashkent, Uzbekistan (affiliation confirmed); email 230535@centralasian.uz. No supervisor in the author list (not mandatory). Length about 10 pages. The target is a credible journal. AI-use statement: left out of the manuscript at the author's decision (2026-12-13); the target journal's policy is to be checked again at submission.

## Contributions (accepted 2026-12-12)

First, a learned per-lead error inspector. It predicts how wrong each digitized lead is without needing ground truth, by comparing the page image with the digitizer's own trace and grid redrawn onto it. It clearly outperforms uncertainty features taken from the digitizer and a render-and-compare check, and the ablations show where its skill comes from (RQ1, RQ3).

Second, a calibrated accept rule built on Learn-then-Test. It turns the inspector's scores into a finite-sample guarantee on the false-accept rate of accepted leads, with a per-lead error bound, validated on held-out records across nine operating points (RQ2).

Third, bounded limb-lead recovery using the Einthoven–Goldberger relations, with an honest evaluation showing where rebuilt leads do and don't earn the same guarantee (RQ4).

Fourth, a deployable, device-aware pipeline. It ties each calibration to the hardware it was measured on, recalibrates on a second device class with nearly identical thresholds, and isolates and recovers from faults (RQ5).

## Main research objective

**Formal statement.** To determine whether a learned, statistically calibrated quality gate can make the output of an unmodified paper-ECG digitizer trustworthy at the level of individual leads, by certifying which leads may be used under a finite-sample guarantee on the false-accept rate, and whether that guarantee survives deployment as an end-to-end pipeline across hardware. Formally, the gate must satisfy

$$\Pr\big(\mathrm{FAR}_\tau \le \alpha\big) \ge 1-\delta,$$

where $\mathrm{FAR}_\tau$ is the share of accepted leads whose error exceeds $\tau$. The headline operating point is $\tau = 0.1$ mV, $\alpha = 0.10$, $\delta = 0.10$.

**Interpretation.** Digitizers make mistakes and don't say where. We don't build a better digitizer. We take an existing one unchanged and put a checker after it that labels every lead "use it" or "don't trust it", and backs the "use it" label with a mathematical promise: among accepted leads, no more than 10 % are off by more than 0.1 mV. The paper asks whether this checker works, and whether the promise stays true when the whole system runs as a real product on different computers.

**Link to the project goal.** The project goal was to build a platform that turns a folder of paper ECG images into checked digital ECGs, marking each lead accepted or flagged with a promise attached. The research objective is the same idea turned into a testable claim: the project built it, and the paper proves with measured evidence that it works and where its limits are.

## RQ1: Error prediction

**Formal statement.** To what extent can a deep model, given the page image and the digitizer's own interpretation redrawn onto it, predict per-lead digitization error better than uncertainty features taken from the digitizer's internals and a render-and-compare check?

**Metric, experiment, baseline.** Spearman $\rho$ between predicted and true error, and AUROC for error above $\tau \in \{0.05, 0.1, 0.2\}$ mV, on test records unseen in training, reported as mean ± SD over $n = 5$ seeds. Baselines: B1 (LightGBM on digitizer internals) and B2 (render-and-compare).

**Interpretation.** Before anything else, the model has to tell good leads from bad ones. It looks at the photo with the digitizer's reading drawn on top and estimates how wrong each lead is. This question checks whether those estimates line up with the true errors, and whether the model does clearly better than two cheaper alternatives: guessing from the digitizer's own internal signals, and checking whether the drawn trace sits on the printed ink. If it can't beat those, the model isn't needed.

**Evidence.** `docs/gpu-stage-reports.md` (Stages 5–7), `data/eval/results/`.

## RQ2: Certified acceptance

**Formal statement.** Does Learn-then-Test calibration produce an accept rule whose realized false-accept rate on held-out records stays at or below $\alpha$, and what share of leads does it accept compared with the baselines calibrated identically?

**Metric, experiment, baseline.** Test FAR with a confidence interval computed over records, yield, and coverage of the per-lead error bound, at the headline point and across all nine $(\tau, \alpha)$ operating points (the sensitivity sweep). Baselines: B1 and B2 passed through the identical calibration.

**Interpretation.** A good ranking still doesn't say where to draw the line. Calibration picks the line on a separate set of pages so the promise is guaranteed. This question checks, on pages the system never saw, whether the share of bad leads among accepted ones really stays under 10 %, and how many leads are still accepted, since a checker that keeps its promise by rejecting nearly everything is useless. The baselines go through the same procedure, so the comparison is fair. Repeating the check at stricter and looser settings shows what a tighter promise costs in acceptance.

**Evidence.** `results.md` (Plane C, C3 and C4), `logs/evaluate/`, `data/eval/results/`.

## RQ3: What the inspector relies on (diagnostic experiment)

**Formal statement.** How much of the inspector's performance comes from the redrawn digitizer trace, from the redrawn grid, and from ensembling?

**Metric, experiment, baseline.** The full model against an image-only model, a no-grid model, and a single member against the five-member ensemble, using RQ1's ranking metrics and RQ2's yield at the headline guarantee.

**Interpretation.** This question opens up the model. It gets the photo, the digitizer's trace drawn over it, and the grid drawn over it. Removing pieces one at a time shows which ones it actually needs, and so where its skill comes from: comparing the digitizer's reading against the page, not recognising pretty photos. It also shows whether training five models instead of one is worth the cost.

**Evidence.** `docs/gpu-stage-reports.md` (Stages 6–7), `data/eval/results/`.

## RQ4: Lead recovery

**Formal statement.** Can flagged limb leads be rebuilt from accepted leads using the Einthoven–Goldberger relations, and does a rebuilt lead keep the same error guarantee as a directly accepted one?

$$\mathrm{III} = \mathrm{II} - \mathrm{I}, \quad \mathrm{aVR} = -\tfrac{\mathrm{I}+\mathrm{II}}{2}, \quad \mathrm{aVL} = \mathrm{I} - \tfrac{\mathrm{II}}{2}, \quad \mathrm{aVF} = \mathrm{II} - \tfrac{\mathrm{I}}{2}$$

**Metric, experiment, baseline.** Share of applied rebuilds within $\tau$, coverage of the propagated bound, and change in error from the original reading. Reference points: leaving the lead flagged, and the FAR of directly accepted leads.

**Interpretation.** Some leads are tied together by fixed relations; lead III, for example, always equals lead II minus lead I. So when the checker rejects one of these leads but accepts the ones it depends on, the system can calculate the rejected lead instead of discarding it. This question asks whether rebuilt leads are good enough to trust as much as a directly accepted lead. Evidence so far (calibration split) says rebuilding usually improves the lead but is not reliable enough to carry the same promise, which is an honest finding in its own right.

**Evidence.** `results.md` (Plane D, D5 repair), ADR-043 in `adr.md`. Needs test-split numbers from E2.

## RQ5: Deployment and robustness

**Formal statement.** Does the guarantee transfer when the pipeline runs end to end on a different device class, and how does the system degrade, fail and recover under hard inputs and faults?

**Metric, experiment, baseline.** Threshold drift and decision agreement between the CUDA (RTX 5090) and Apple-silicon (MPS) calibrations, and end-to-end throughput. Error and yield by acquisition type (scans against phone photos and rotated pages), categories of rejected input (`NO_LAYOUT`, `LOW_RESOLUTION`, `UNREADABLE`), and whether an interrupted run resumes to the same result. Reference: the CUDA calibration, and clean scans as the reference input condition.

**Interpretation.** The promise was calibrated on one computer, so it only means something if the product behaves the same on another. This question checks whether running and recalibrating on the Mac instead of the RTX 5090 changes where the line falls or which leads get accepted. It also tests the system under strain: accuracy should degrade gradually on harder inputs such as phone photos or upside-down pages; inputs it can't handle should be rejected with a clear reason instead of crashing it; and it should recover cleanly from a killed run, the GPU running out of memory, or a corrupt image.

**Evidence.** `results.md` (Plane D, Mac calibration), `docs/gpu-stage-reports.md` (Stages 1–4), `data/eval/results/` breakdowns.

## Boundaries the paper must state

Every page comes from one dataset and one generator (ECG-Image-Database, AHUS subset excluded), so claims read "on ECG-Image-Database" and external validation is named as the main limitation. The guarantee is marginal: it holds on average over leads, not for any single page or patient, and assumes deployment pages are exchangeable with calibration pages. RQ4's numbers must come from the test split. The end-to-end check on raw pages covers only 3 records.

## Decisions and open items

**Scope change for RQ5 (decided 2026-12-12).** The paper includes the Mac calibration (`v1-mps`) and the Mac end-to-end results as evidence for RQ5. This replaces the earlier GPU-results-only scope.

**Repair rule (ADR-043), decided 2026-12-13: option (a).** The product keeps the contract rule and reports repaired leads as their own category, "rebuilt, not verified", never counted as accepted. The paper presents repair as implemented and evaluated (RQ4): on the test split 35 rebuilds were applied, 71 % within τ (90 % CI 55–84 %) against 92 % for accepted leads, bound held for 57 %. Discussion explains why (the summed bound needs every source bound to hold at once, and errors on one page are correlated). Future Work: calibrate the repair cut-off on the calibration split the way the gate is calibrated (option c).

**Waiting on E2.** Final metrics, including repair on the test split and the acquisition-type breakdowns.
