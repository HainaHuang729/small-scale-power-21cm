# Reproducing the 21-cm analysis

Use Python 3.12 and run the commands from the repository root. The standard jobs run on CPU without cluster credentials, a simulator checkout, original training files or private chains.

## Standard jobs

```sh
python -m pip install -r paper/requirements.txt
python -m pytest -q paper/tests
python paper/scripts/forecast.py --benchmark bt10
python paper/scripts/rebuild.py --inputs paper/inputs --out /tmp/prd
python paper/scripts/qa_audit_merged.py --out /tmp/prd
```

The tests verify the published figures and the checked-in manuscript. Rebuild checks the [input and source hashes](artifacts.json), draws into a temporary directory, checks the layout and PDF text, then publishes the validated files under `--out`. The audit reopens these products independently. `PRD_INPUTS` and `PRD_OUTPUT` provide defaults for the two directory options. Fixed source reports in `paper/qa` come from the checkout.

### Manuscript figures

| Figure | Plotted quantities | Numerical source |
|---|---|---|
| 1 | UV luminosity functions, neutral fractions, optical depths and synthetic power at redshift 10 | `obs_34.json`, `pilot.npz`, `ref_bundle_v3.npz`, `park_plots.npz` |
| 2 | Four profile contours on the 16 × 12 grid | [Unified scan](qa/unified_profile_scan.json) |
| 3 | Marginal densities, contours and predictive bands for BT10 1 | `park_plots.npz`, the observations and mock inputs from Fig. 1 |
| 4 | Break and slope contours, reconstructed power medians and central 68% bands | `park_plots.npz` and injected parameters in `pilot.npz` |
| 5 | Noiseless intervals and 32 noise trials for each history and prior | [Noise summary](qa/noise_summary.json) |
| 6 | Two-phase means and fixed versus joint PL controls | `thermal_pairs.npz`, `joint_pairs.npz`, `bt3_init_pairs.npz`, `bt3_joint_pairs.npz`, `ref_bundle_v3.npz` and `v4_inference.npz` |

The [figure manifest](figures/figure_manifest.json) records filenames, captions, labels, PDF hashes and audit hashes for both TeX macros and explicit floats. The [report](qa/QA_REPORT.md) covers the six figures in source order. The separate pilot power projection and historical noise comparison are still built. The older numbered PDFs are historical products.

The renderer uses fixed canvases of 168, 80, 168, 168, 144 and 140 mm. It checks visible labels and legends for overlap and clipping, and grid panels for shared edges. PyMuPDF measures actual text including math scripts against the 7 pt floor. For the final paper, rebuild in place, compile with pdfLaTeX and compare the embedded figure streams with the individual PDFs. This also measures text after TeX scaling.

```sh
python paper/scripts/rebuild.py
(cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error manuscript_prd.tex)
python paper/scripts/qa_audit_merged.py --manuscript paper/manuscript_prd.pdf
```

For separate 300 dpi previews and layout details, use `PRD_OUTPUT=/tmp/preview python paper/scripts/draw_park_unified_figures.py --mode plot`. The archival reduction is optional. With access to the nine chains listed in [park_sources.json](inputs/park_sources.json), regenerate it outside the checkout.

```sh
PRD_OUTPUT=/tmp/park python paper/scripts/draw_park_unified_figures.py --mode all --chains "$PARK_CHAINS"
```

This verifies the raw SHA-256 hashes before computing `inputs/park_plots.npz`, `qa/park_10d_summary.json` and the figures under `/tmp/park`. Use `--mode compute` to omit rendering. The compact archive contains numerical curves, predictive values, smoothed density grids, contour levels and power percentiles. Figure 3 uses 320 predictive draws per stage with seed 20261221 and pointwise 68% and 95% joint bands. Figure 4 preserves the original power projection stride of `max(1, n_draws // 4000)`. See the [chain summaries](qa/park_10d_summary.json) for sample counts and the two priors. Use the frozen arrays for routine builds. Recomputing neural predictions or rendering on another platform can produce small floating-point or PDF byte differences.

### Forecast and historical diagnostics

The historical reductions from snapshot `8a34e9d` are identified by `20261212-v4-plinv`. The [independent follow-up](P0_PROTOCOL.md) has separate inputs and diagnostics. The forecast command prints the ten reference coordinates, the LF, optical-depth and dark-pixel terms, the power quadratic and log normalization and their sum. At the supplied BT10 truth the CPU total is about −817.7465. Other choices are `pl`, `bt3` and `observed`. Use `--theta` followed by ten numbers in [Table I](manuscript_prd.pdf) order. The observed option uses the PL coordinates by default and omits synthetic power.

```sh
python paper/scripts/forecast.py --inputs paper/inputs --benchmark observed
python paper/scripts/replay.py
python paper/scripts/p0_controls.py
python paper/scripts/p0_checkpoints.py
python paper/scripts/p0_table.py
python paper/scripts/native_audit.py
python paper/scripts/chunk_consistency.py
python paper/scripts/thermal_audit.py
python paper/scripts/thermal_table.py
python paper/scripts/cold_calibration.py
python paper/scripts/halo_audit.py
python paper/scripts/halo_table.py
python paper/scripts/halo_volume_audit.py
python paper/scripts/halo_volume_table.py
python paper/scripts/halo_box25_audit.py
python paper/scripts/halo_box25_table.py
python paper/scripts/noise_release.py
python paper/scripts/noise_table.py
```

## Power-law limit

The default evaluator uses a local projection to enforce pivot invariance at `m_s = n_s = 0.968`. Use `--legacy-v4` (or `Likelihood(pl_width=0)`) for the original likelihood. Replay, the two archived SMC pilots and matched-history reproduction explicitly use that setting. The trained tensors, historical chains and data selection are unchanged.

For each power member, the neutral-fraction history and the tabulated log luminosity function, subtract the difference between the field at the requested pivot and at 10, both evaluated at the PL slope with identical galaxy coordinates. Multiply this subtraction by `(1-u)^2(1+2u)`, where `u = min(1, |m_s−n_s|/0.0875)`. Apply physical bounds after projection. The width is one LF slope cell. The original PL mocks use pivot 10. This construction removes the intercept at PL, retains the first-order slope response and has zero taper derivative at both ends. At the exact limit evaluate only the canonical row. The width and anchor are modelling choices. The projection alone gives no calibration of the nearby emulator bias.

Run `python paper/scripts/p0_controls.py` to repeat [the audit](qa/p0_controls.json). To rebuild the compact input, append `--freeze /path/to/chains /path/to/horizon_specs`. The CPU check uses four pivots and 128 distinct points selected from 1,386 unique PL-chain draws within 0.002 of the PL line, with seed 20261212. The legacy median and maximum log-likelihood spans are 0.748 and 4.750. Both vanish after projection. Only two archived phase pairs are inside this correction window. The two horizon templates are independent native phase averages with their own optical-depth centres. The legacy replay checks 144 saved scores per template. [Targeted checks and decision rules](P0_PROTOCOL.md) apply separately to the new runs.

## Which likelihood was sampled?

| Use | LF | Optical depth | Power |
|---|---|---|---|
| Legacy conditional 10D chains | 27 HST points | Synthetic, centered on the two-phase truth, width 0.007 | Synthetic two-phase template, normalized diagonal Gaussian |
| Grid diagnostics | 34 HST/JWST points | Tiers 2 and 3 use 0.05500653 ± 0.007 | Tier 3 uses a synthetic PL reference and fixed PL variance |
| Matched pilot | 34 HST/JWST points | Observed 0.0544 with lower and upper widths 0.0081 and 0.007 | None in D0, noiseless emulator prediction in D1 |

The dark-pixel contribution is `−0.5 [max(xHI(5.9)−0.06,0)/0.05]²` in all reionization designs. The two LF tables use overlapping observations. Never combine their scores. The 10D turnover coordinate spans 8–10 in log solar masses. The separate history emulator and atlas sweeps extend to 11.

The v4 sampler uses `V = sigma_obs² + (0.20 pred)² + oof_bin_floor²` and sums `−0.5 [(pred−mock)²/V + log(2πV)]` over all 272 bins. The prediction changes with the sample. Only the noise vector and emulator floor are frozen. The ensemble scatter is absent. The sampler adds `ln(t_STAR)` in log-time coordinates and removes it from the stored physical likelihood. The default break prior is uniform in `log10(kp)`. Reweight by `kp` for a uniform break prior. Reference files retaining `v3` in their names were also used by the v4 runner.

The [replay](qa/likelihood_replay.json) checks 144 ordered checkpoints per main chain and the 300 archived grid solutions at their rounded parameters. The maximum absolute CPU log-likelihood differences for PL, BT10 and BT3 are 0.0160, 0.0034 and 0.0024. No determinant correction to the v4 chain weights is warranted. Older runs changed the emulator as well and cannot isolate the effect of normalization.

The native comparison uses 12 independent parameter choices per branch and two phases per choice. [Phase provenance](inputs/replay_sources.json) includes the source hashes. The historical shared-variance and quadratic-only columns used an additional ensemble scatter term. For the normalized replay, swap the mean first, then evaluate the fractional term on the native mean and remove the emulator floor, then add the determinant change. LF cancels. Optical depth and the dark-pixel term use phase-averaged predictions. A common offset cancels in posterior odds. The joint median absolute deviations around each branch median are 0.736, 0.564 and 0.428. The diagnostic weight ESS values are about 6.7, 7.3 and 7.8 out of 12. The points came from older selections and neither BT set contains a nonblue point. Applying these weights to the full v4 chains would be unjustified.

## Diagnostics and power projections

- [Template distances](qa/template_separation.json) use the PL-side fractional error and archived noise. The one bin at `z=10` and `k=0.24384/Mpc`, the entire 24-bin slice and all 272 bins have distinct distances. The original plotting bundle and the production bundle are both retained. Instrumental regeneration of the noise array remains unverified.
- [Grid fits](qa/profile_diagnostic.json) retain the nuisance solutions, bounds, PL and coarse-grid references, missing/failed status and boundary hits. The first two tiers used differential evolution with 48 candidates and 160 generations. The final v4 tier used 64 candidates and 160 generations for polishing, with neighboring starts and coordinate refinement. The separately saved variable-variance score was evaluated at the fixed-covariance solution. No per-cell success certificates exist. The level −2 is a descriptive guide in natural log units. It has no likelihood-ratio coverage calibration.
- [Chain diagnostics](qa/ordered_chain_diagnostics.json) use two ensembles of interacting walkers. A 20,000-step warmup was used except for the four bootstrapped blue horizon runs. The archives store 4,000 steps and discard the first 400 saved steps. The stride is 40 for PL, BT10, BT3 and RT, 80 for BT(20,3.0) and 60 for the other three runs. We check split rank and folded R-hat on ensemble means, require a maximum of 1.01 and both production length/IAT minima above 50. Bulk and tail ESS use autocorrelation of walker means. Percentile and probability Monte Carlo errors use 24 consecutive time batches per ensemble. Weight ESS measures concentration alone. [Legacy chains](qa/legacy_diagnostics.json) have their own audit for the corner plot. The older free-spectrum 8D summary lacks a recovered ordered chain.
- [Current summaries](qa/prd_horizon_8pt_10d_summary.json) compare `ms > 0.968` with `ms <= 0.968`. Divide the posterior odds by the prior odds `3.032/0.468`. No point-null comparison is made. A one-sided sample has a null factor and unresolved uncertainty. The precision target is 0.2 for the Monte Carlo error of the natural log interval factor. Historical raw reports with `bf_bt_vs_pl` and numerical probability clamps are retained as provenance only.
- [Power figure](figures/fig_power_spectrum_constraints_common.pdf) · [PNG](figures/fig_power_spectrum_constraints_common.png) · [pointwise arrays](qa/power_bands.npz) · [injections and posterior summaries](qa/conditioned_pilot.json). Row 1 contains historical conditional mocks. Row 2 shows the observed LF, LF plus optical depth, and D0. Rows 3 and 4 add power for two histories per shape. Filled bands show central 68% and 95% intervals from the first run. Dashed curves in the ratio panels show repeat medians and dotted curves show uniform-break medians. The gray 68% comparison is the prior in row 2 and D0 below. Orange shading starts at the 512-cell IC Nyquist frequency. This geometric marker does not establish calibration below it.

The arrays use prefixes `p0` and `p1` for log-uniform and uniform break priors, `r0` and `r1` for pilot repeats, and `historic` for the eight conditional chains. Suffixes `P_Mpc3` and `log10_ratio` store percentiles 2.5, 16, 50, 84 and 97.5 in rows and the 61 shared matter wavenumbers in columns. `delta_width95_dex` gives D1 minus D0. These are correlated model projections with no simultaneous coverage guarantee. Mode 6 uses the production top-hat quadrature bounds and transfer, with `I_PL/I_BT` evaluated for every draw and injected shape. The largest absolute amplitude correction among retained draws is 0.000142953 dex. We convert k by multiplying by 0.678 and power by dividing by its cube. The illustrative [Planck 2018 VI](https://arxiv.org/abs/1807.06209) curve uses rounded values h=0.674, Ωm=0.315, Ωb h²=0.0224, ns=0.965 and σ8=0.811 with the same transfer approximation. No external bandpowers or additional independent data enter these curves.

## Repeating the targeted controls

```sh
python paper/scripts/conditioned_pilot.py --seed 20261212 --out /tmp/pilot.npz
python paper/scripts/conditioned_pilot.py --seed 20261213 --repeat /tmp/pilot.npz --out /tmp/repeat.npz
python paper/scripts/power_projection.py
python paper/scripts/match_histories.py
```

The last two commands read the released inputs. To analyze regenerated trajectories, copy `paper/inputs` to a scratch directory, replace `pilot.npz` and `pilot_repeat.npz` there, and set `PRD_INPUTS` to that directory and `PRD_OUTPUT` to a scratch output root. Each adaptive sequential Monte Carlo run uses 512 particles, a target incremental ESS of 60%, systematic resampling and three random-walk moves per temperature. The first archive includes every candidate and its LF, optical depth, neutral fraction, likelihood terms and pass flag. A seeded draw selects two distinct histories per shape after the LF, optical-depth and neutral-fraction cuts. The second archive reuses the exact same synthetic spectra. Two repeats expose instability and cannot estimate coverage or reliable uncertainty on rare odds.

The [history-matching control](qa/history_matches.json) varies all eight PL nuisance parameters from eight starts for each BT injection. It uses the pilot data cuts, a maximum D0 log-likelihood loss of two and uniform weights at integer redshifts 6 through 15. Before inspecting power, 3, 1, 4 and 1 starts pass the 0.02 neutral-fraction RMS tolerance. Tightening it to 0.01 leaves 1, 0, 3 and 0. A constrained local search from the passing starts minimizes the common-variance power distance. Each solution records signed residuals, the distance and the change in normalized power log likelihood. The model lacks temperature and coupling histories. No solution is certified as a full history match.

## Native mocks and conditional noise

The [native follow-up](NATIVE_NOISE.md) uses the same six histories and observational likelihood as the pilot. Its [paired comparison](figures/fig_native_noise.pdf) shows 95% intervals and conditional rates at 30 h/Mpc. The [noise summary](qa/noise_summary.json) includes both test scales, both pivot priors, the diagonal and correlated trials, unresolved events and independent direct fits. The old pilot and all historical chains stay separate. Use the commands above for compact CPU replay.

The [history controls](HISTORY_CHECKS.md) test the two BT10 examples at fixed galaxy parameters and after a constrained PL refit. They also diagnose the cold BT3 light cone. Use `python paper/scripts/forecast.py --benchmark bt3 --consistent-chunks` for an experimental interpolation constraint on common wavenumbers. This option leaves the mock and the historical releases unchanged.

The [local BT3 check](COLD_CHECKS.md) uses 80 native simulations. Its optional predictor fixes all parameters except the X-ray luminosity and energy threshold. The [halo pilot](HALO_PILOT.md) compares 16 collisionless runs with shared phases at two particle resolutions and two input cutoffs. The [paired volume study](HALO_VOLUME.md) adds 28 runs and two hardware checks. It tests halo counts, collapsed mass and finite-scale halo clustering at matched particle mass as the box side doubles. The [25 h⁻¹ Mpc extension](HALO_BOX25.md) adds four large boxes and twelve controls at 8 h⁻¹ Mpc, including four group-finder comparisons. It tests the two higher mass cuts at 80 h/Mpc. The CPU commands above regenerate the reports and Tables XIII–XV without raw particle files.

**Research decision.** Evidence for an independent primordial spatial imprint remains inconclusive. A standalone claim would require broader history and source-model tests, joint convergence of halo abundance and bias with volume, particle sampling and initial bandwidth at 10⁸ solar masses, validated response windows, well-sampled native tail corrections and noise trials over a representative distribution of histories and simulator realizations. Neither the fixed-template distances nor the sensitivity to a high-k saturation cap can settle those questions. The [two independent restarts](qa/p0_horizons.json) resolve the original conditional mixing failures. The missed RT interval and the native BT10 miss remain.

## Rebuilding from original archives

The raw chains are access-controlled. The [chain inventory](inputs/chains.json) gives exact filenames, archive directories and SHA-256 digests. The PL archive is in the CHPC project directory under `prd_review_20261210/v4_plinv_chains`. The other seven files are in `phy-gpus:prd_review_20261210/v4_plinv_chains/`. Supply local copies in one directory using the archived filenames. [Plot source hashes](inputs/plot_sources.json) identify the four additional legacy chains and the original atlas files. The compact checkpoints, contours, atlas slices and inference weights needed for the standard jobs are already included.

```sh
python paper/scripts/compute_8pt_horizon_summary.py --chains "$CHAINS" --out /tmp/summary
python paper/scripts/compute_10d_dual_prior.py --chains "$CHAINS" --out /tmp/main.json
python paper/scripts/legacy_diagnostics.py --chains "$CHAINS"
python paper/scripts/freeze_plots.py --chains "$CHAINS" --atlas "$ATLAS_DATA" --out /tmp/plots
python paper/scripts/freeze_model.py --models "$MODELS" --out /tmp/v4_inference.npz
python paper/scripts/freeze_replays.py --chains "$CHAINS" --native "$NATIVE" --out /tmp/replays
```

The model conversion reads only the two hash-pinned training checkpoints. The native root contains `pl_v3_closedloop_manifest.npz`, `closedloop_tasks` and `chpc_supp_20261209` as listed in the phase inventory. Both aggregation commands validate every required chain before replacing their output. The three-model command writes one file. The eight-model command writes three files under its output directory. Summary regeneration is distinct from rendering the frozen reductions.
