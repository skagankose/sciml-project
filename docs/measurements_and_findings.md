# Measurements and findings of the final report

Snapshot of `reports/final_acl.tex` as of 2026-12-06: every measurement in the study, its noteworthy finding, and
where that finding appears (abstract finding number, row of Table 5 `tab:choice`, or only the text). Ranges are over
the two data fractions (10% / 100%), four-hour models unless stated. AViT is the corrected model.

Abstract findings, for reference:

1. The released checkpoints reproduce the paper's test VRMSE (pipeline validated); The Well's code has two errors
   (2-D AViT attends along one axis, reported and corrected; released TFNO trained without its Fourier layers, fixed
   upstream).
2. AViT is the most accurate and most stable at both budgets and fractions, and closest in heat transport (5-7%);
   CNextU-Net is most robust to noise; TFNO is fastest for single forecasts; AViT became best after the bug fix.
3. More data helps little (-3 to -5%); four hours instead of one helps more (up to -35%).
4. An average error alone may not reflect every use of a forecaster: across the measures the families show different
   strengths, summarised as a guide (Table 5).

## Main measurements (Section 3)

| Measurement | Noteworthy finding | Abstract | Table 5 |
|---|---|---|---|
| Pipeline check: released checkpoints through our pipeline (Sec. 3.1, Table 2, Fig. 2) | Reproduces the paper's test VRMSE (0.6688 vs 0.6699; 0.6634 vs 0.6566); released TFNO matches only with its buggy forward pass and behaves like persistence; onset windows give 96% of the paper's all-window number | (1) | - |
| One-step VRMSE: all / onset / developed / paper protocol (Table 3) | AViT best in every column (developed 0.0447 / 0.0425; CNextU-Net 0.0505 / 0.0489; TFNO 0.1105 / 0.1074); onset errors 4-7x developed; persistence wins onset (0.116) but is 2-5x worse in developed flow (0.229) | (2) | row 1 |
| More data vs more training (Fig. 4) | 10x data: -2.8 to -4.9% (developed); 1 h -> 4 h: -28 to -35% (AViT, CNextU-Net), -8 to -15% (TFNO); more data does not close the gap to the released CNextU-Net | (3) | - |
| 30-step rollouts from frames 20 / 80 / 140 (Table 4, Fig. 5) | AViT most stable (0.34-0.36 / 0.26-0.28 at step 30; 92-96% of rollouts below VRMSE 1); ours more stable than the released CNextU-Net (77%), though it is better one step ahead | (2) | row 1 |
| Flow snapshots (Fig. 6) | AViT follows the plumes; CNextU-Net slightly displaced; TFNO blurs and grows a false warm bottom layer | - | - |

## Additional measures (Appendix E, plus Appendices F, G and B.2)

| Measurement | Noteworthy finding | Abstract | Table 5 |
|---|---|---|---|
| (c) Error per field (E.2) | AViT best on every field; buoyancy hardest; onset error comes from velocity; on buoyancy the models beat persistence even in onset | listed only | row 3 |
| (d) Error by Rayleigh number (E.3) | Error x5-13 from Ra 1e6 to 1e10; AViT's lead over CNextU-Net shrinks from 1.6x to 5-7%; released CNextU-Net best from 1e8 on | listed only | row 4 |
| (f) Kinetic-energy spectrum (E.5) | All models put too much energy at the finest scales (k_x > 100, MSE training); AViT closest at large scales; TFNO too smooth from k_x ~ 25 | listed only | row 5 |
| (g) Heat transport, Nusselt number (E.6) | AViT closest (5-7%), TFNO 20-21%; CNextU-Net scatters (49%): second in VRMSE, last in heat transport; released CNextU-Net carries 2x the true heat | (2) | row 8 |
| (h) Robustness to input noise (E.7) | CNextU-Net most robust (x1.47 at sigma 0.2); AViT stays as accurate or better in absolute terms | (2) | row 9 |
| (i) Cost to use (E.8) | TFNO fastest single forecast (133-135 ms per 30 steps); AViT cheapest batched (~0.9 ms per sample) and least training memory (9 GB); CNextU-Net slowest (248 ms), 61 GB | (2), TFNO only | rows 6-7 |
| Numerical solver (App. F) | Ra 1e6: coarse 128x32 grid 29-99x more accurate than AViT; Ra 1e8: AViT pays off after ~1,500 forecasts; Ra 1e10: no grid matches AViT (limited by our solver time step) | listed only | Further findings |
| What limits each model (App. G) | CNextU-Net and AViT limited by training time; TFNO by capacity (Fourier cutoff keeps \|k_x\| <= 12.6) | (3), indirectly | Further findings |
| AViT as released vs corrected (App. B.2) | The fix turns the least stable model into the most stable; its large data gain (-16.5% vs -4.9%) and noise fragility (x4.27 vs x1.74) came from the bug | (1), (2) | row 1 |

## Measured, but no significant finding

In the report, but they do not change which model to choose, so they appear only in the text or their appendix:

- (b) Failure horizon (E.1): repeats the rollout ranking; extra detail only that a tenth of the released CNextU-Net's
  rollouts exceed VRMSE 5.
- (e) Error aligned at each trajectory's onset (E.4): every model beats persistence from ~17-24 frames before t_on,
  and the error rises again 9-16 frames after it. Same for all three models, so it does not separate them; only
  under "Further findings".
- Seed spread: the two seeds differ by at most 0.008 at four hours (0.002 developed). Supports the results; no
  choice follows from it.
- Paper-protocol VRMSE: same ranking of our models, so nothing new for the comparison; a methodology point only
  (Appendix D, Table 15: the all-window mean can reverse comparisons with the released model and persistence).
- Spectra and noise robustness do not change between 10% and 100% data.
- Noise over rollouts: input noise fades within 10 steps; the rollout's own error dominates.
- Rollouts from frame 20 (onset): every model loses to persistence (1.32-1.89 vs 0.68 at step 30); the sentence is
  commented out, the numbers stay in Table 4.
- TFNO at 100% after one hour is unstable (23% of rollouts below VRMSE 1): reported, cause not found.
- GPU time held per run (E.8): reflects the cluster's storage, not the models; removed from Table 5 (owner,
  2026-12-06).
- Released TFNO rollouts (App. B.1): behaves like persistence, worse than it by step 30; confirms the bug, no role in
  the comparison.

## Run, but not in the report

- Uncertainty quantification (deep ensembles with a variance output, conformal intervals, seed-pair spread): removed
  from the report (owner, 2026-12-01); future work only. Results in `docs/report_notes.md` sections 13-14.
- Pattern correlation: same ranking as VRMSE; removed (owner, 2026-12-01); future work only.
- Ra = 1e10 snapshots: removed (owner, 2026-12-03).
- Fitted scaling law (effective data D', floor E_m) and the 20-minute points: removed from Appendix G (owner,
  2026-12-06); code and outputs kept (`rbbench.scaling`, `outputs/findings/scaling/`).

## Possible abstract addition

Findings (2)-(3) cover Table 5 rows 1, 6, 8 and 9 and the data/training result. Field, Rayleigh-number and
spectrum results appear only in the abstract's list of angles. The strongest candidate for one more concrete
example in finding (4): the turbulence result (error x5-13 from Ra 1e6 to 1e10; AViT's lead shrinks to 5-7%), or
CNextU-Net's contrast (second in VRMSE, last in heat transport).

## Placement decided 2026-12-11 (owner)

Supersedes the abstract list above. Findings were sorted into three groups:

* **A, significant: abstract and main text.** A1 released TFNO trained without its Fourier layers yet reproduces its
  published score; A2 The Well's 2-D AViT attends along one axis, least stable -> most stable when corrected; A4
  training time over data (1 h -> 4 h up to -35%, 10x data -3 to -5%); A5 corrected AViT most accurate and stable at
  both budgets and fractions, and on 10% beats the others on 100%; A6 onset dominates all-window means and reverses
  rankings; A7 solver: at Ra 1e6 a coarse grid is as accurate as the best network for ~3x its cost, at 1e8 only the
  full grid matches AViT, at 3,000x its cost. A3 (pipeline reproduces the published scores) is expected, so it moved
  to Appendix B with its table.
* **B, supporting: main text, not abstract.** B2 what limits each model (Sec. 3.2 text; its figure in Appendix G);
  B3 CNextU-Net most robust to noise (Sec. 3.3; also an abstract use case with TFNO's fastest single forecast); B4
  AViT's lead narrows from Ra 1e6 to 1e10 (Sec. 3.2). B1 (released CNextU-Net better one step, less stable over
  rollouts) moved to Appendix B.
* **C, appendix only.** Heat transport, error per field, spectrum, cost (Table 5 keeps only the TFNO forecast-time row
  that backs the abstract's use case), seed agreement (Appendix C).
