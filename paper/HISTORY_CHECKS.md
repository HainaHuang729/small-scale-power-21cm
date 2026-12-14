# Native history controls and light-cone consistency

## Design

This follow-up was prompted by two failures in the [native noise study](NATIVE_NOISE.md). BT3 history 2 has an anomalous low-redshift power residual. The two BT10 histories have different recovery rates at the same matter spectrum. Neither case is a blind discovery sample. Keep the previous forecast, observations, mask, posterior summaries and failed trials intact.

* Reuse seeds 2026121241 and 2026121242 at all control points. Extend the coeval callback to record the volume means of gas kinetic temperature, spin temperature, brightness and electron fraction. Check that adding the callback leaves the archived truths reproducible. The first batch repeats BT3 history 2 in a 2 by 2 design with the original X-ray parameters, a tenfold luminosity increase, a cutoff raised to 1200 eV and both changes together. It also repeats both BT10 histories with and without a break at identical galaxy parameters.
* Hold the [earlier history cuts](scripts/match_histories.py) fixed. Use equal weights on integer redshifts 6 through 15. Compare phase means, retain individual phase comparisons and check earlier times separately. Require neutral-fraction RMS at most 0.02 and fractional RMS at most 0.05 for each of mean kinetic and spin temperatures relative to the matched BT truth. Require LF34 chi-square at most 51, absolute optical-depth pull at most two, neutral fraction at 5.9 at most 0.16, and D0 log likelihood loss at most two from the corresponding BT point. Report both accepted and failed candidates. Mean spin temperature is the available spin diagnostic. No separate match of Ly-alpha intensity or star formation rate is implied.
* Use the fixed PL control and multiple starts in all eight galaxy parameters. Fit the native neutral histories before searching for smaller common-variance spatial residuals within the allowed region. Keep history-first choices separate from any choices using power. Evaluate all selected points with the native solver. Compare fixed, refitted and controlled parameter exchanges with the same two phases. Direct power comparisons use the BT mean for the 20% term plus observational noise and the frozen out-of-fold floor. For the native density comparison retain the determinant, evaluate the fractional variance separately at each prediction, and omit the emulator floor.
* Test consistency of the two low-redshift predictions with nonnegative power at the original chunk centers. Compare a nearest feasible pair in observational-error units and a one-sided correction that increases only the smaller incompatible value. Do not invent missing partner bins. Check the original training labels and paired blind-suite labels separately. Require a reduction of median and 90th percentile low-row squared prediction error in fixed truth-variance units on the held-out families, without an increase in any stratum's median, before considering a replacement. Also report normalized likelihood shifts and the residual on the anomalous history. Changing the default likelihood or certifying physical calibration requires independent in-domain validation.

## Local refinement and independent check

Each spatial PL point defines a center for eight one-coordinate differences, with the same paired phases. Fit the response of absolute neutral fraction, log temperatures, optical depth, neutral fraction at 5.9 and power. Evaluate the luminosity function directly. Use four starts within each of two boxes (0.8 or 2 finite-difference steps in either direction, intersected with the original prior). Minimize the worst of the three RMS errors in units of their tolerances, then separately minimize spatial distance with a 10% margin on the three history cuts. Use a squared step penalty of 0.003 and allow 1.85 units of projected D0 loss. The center itself used power, so even the history objective at this step is conditional on that selection. Only native scores enter the final cuts.

For each original BT10 history, retain the lowest common distance among directly evaluated PL points that meet all four observational requirements and all three history tolerances. Exclude X-ray exchanges with a different truth. Freeze this selection before evaluating two further pairs of initial phases (2026121247–50). Re-evaluate both cosmologies on each pair with no new fit. Report each independent pair even when it fails. This is a replication of the two selected examples within the same numerical setup.
## Native BT10 results

The [search](qa/history_search.json) used 12 starts per history on the surrogate. The [local fit](qa/thermal_fit.json) used four starts per objective in each of two boxes. For each BT10 case, 15 PL points entered the native comparison. They comprised the fixed control, two surrogate choices, eight one-coordinate changes and four local fits. The X-ray exchange has a different truth and is treated separately. Nine points pass for history 1 and five for history 2. These counts describe a targeted search.

| BT10 history | Fixed distance | Neutral-only fit | Best joint distance | Neutral RMS | Gas RMS | Spin RMS | D0 loss | Native log likelihood difference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50.99 | 32.07 | 0.950 | 0.01354 | 3.75% | 3.62% | 1.852 | −0.668 |
| 2 | 7.83 | 29.47 | 0.472 | 0.00829 | 4.08% | 4.61% | 1.022 | −0.022 |

The last column compares the PL and BT10 21-cm likelihoods with the BT10 mean as the mock. In particular, the distance and log likelihood difference use different variances. Removing the surrogate floor from the common weights changes the joint distances to 1.05 and 0.55. Tightening the neutral and thermal tolerances to 0.01 and 3% leaves two candidates per history. The smallest distances among those points are 1.90 and 1.85. A finite set of candidates gives upper bounds on the minimum distance attainable in the model.

The neutral-only fits reach RMS errors of 0.0041 and 0.0027 but miss the thermal cuts. The first picks a very luminous, soft X-ray source. The fitted gas temperature differs from the BT10 history by more than two orders of magnitude in fractional RMS. When the X-ray luminosity and cutoff are exchanged between histories in both cosmologies, the fixed distances change from 50.99 to 21.46 and from 7.83 to 26.49. This isolates a strong dependence on heating at fixed stellar and escape parameters. For the second exchange, the fixed PL model loses 3.18 in D0 and fails the data requirement.

### Independent phase pairs

The [validation plan](inputs/validate_plan.json) fixed the nearest admissible PL model for each history before four additional seeds were used. Both the PL and BT10 simulations were repeated. Every pair passed the original cuts. Each row below is a comparison of two phase averages with no refitting.

| History | Seed suffixes | Neutral RMS | Gas RMS | Spin RMS | D0 loss | Distance | Native log likelihood difference |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 47–48 | 0.01338 | 3.77% | 3.63% | 1.853 | 0.913 | −0.663 |
| 1 | 49–50 | 0.01341 | 3.76% | 3.63% | 1.853 | 0.954 | −0.706 |
| 2 | 47–48 | 0.00741 | 4.09% | 4.62% | 1.024 | 0.484 | −0.100 |
| 2 | 49–50 | 0.00755 | 4.09% | 4.62% | 1.023 | 0.432 | +0.020 |

There are 96 simulations across all five blocks, including repetitions and finite differences. The three original injection pairs reproduced the stored neutral histories and 272-bin spectra exactly. The independent pairs test sensitivity to the initial phases at two fixed choices of galaxy parameters.

### What the joint matches leave unresolved

The [selected PL parameters](inputs/validate_plan.json) have log turnover masses of 8.000 and 9.006, compared with 9.107 and 9.600 for the BT10 inputs. The first fit reaches the lower prior limit. For redshifts 16–20 the fractional spin-temperature errors are 4.58% and 1.10%. Even inside the fitted range, a 5% RMS cut allows individual redshift deviations as large as 10.34%.

The coeval spectra at a matched stage can retain structure. At neutral fractions 0.25, 0.50 and 0.75, relative differences in the norm of the spectral residual are 2.9%, 2.9% and 52.7% for history 1, and 1.7%, 1.6% and 7.1% for history 2. The 52.7% case compares weak signals at different redshifts (PL 9.19 and BT10 9.03). The arithmetic means across 32 bins are 1.63 and 1.06 mK². These unweighted fractional changes do not measure separation in the observed light-cone bins.

These two examples demonstrate substantial compensation by galaxy parameters in the adopted model. They cannot determine how often this happens, certify the halo prescription below the grid resolution, or support an independent detection of a primordial feature. The BT10 interval miss remains a limitation of the original inference.

## What happened at the end of reionization

For BT3 history 2 both phases have zero coeval neutral fraction and brightness at 5.9 and 6. Neither row is a coeval measurement. The light-cone power is interpolated from chunks centered at 5.763 and 6.355. The earlier chunk contributes 23.10% and 40.00% of each masked prediction, respectively. Its mean neutral fraction is only 0.0065 in this example. It contains the remaining cold gas. The later chunk has zero power. Setting either interpolated row to zero based on coeval ionization would discard signal.

The [intervention results](qa/thermal_audit.json) use one half of the sum of squared native-minus-predicted residuals divided by the original prediction-dependent variance, including the surrogate floor. The low rows contribute 140.13 out of 150.44 in the original case. Of these 140.13 units, 84.46 come from just five bins without a partner in the other row. None of the interventions appreciably changes the auxiliary data fit.

| X-ray setting | Mean gas temperature at 6.355 (K) | Mean brightness (mK) | Low-row penalty | All 272 bins |
|---|---:|---:|---:|---:|
| Original | 8.21 | −0.153 | 140.13 | 150.44 |
| Ten times the luminosity | 34.56 | +0.027 | 0.13 | 5.30 |
| Cutoff raised to 1200 eV | 6.24 | −0.219 | 484.23 | 498.09 |
| Both changes | 8.79 | −0.136 | 132.42 | 146.23 |

This controlled difference associates the failure with weak heating near the end of reionization. Changing the physical input is a diagnostic. It cannot correct the original observation or certify the surrogate for cold gas.

### Interpolation check

At the 24 shared wavenumbers the two predictions must be interpolants of the same nonnegative chunk powers. Writing the weights of the earlier chunk as `a < b`, the two rays bounding the allowed pairs have slopes `(1-b)/(1-a)` and `b/a`, approximately 0.7803 and 1.7317. The inequalities apply even when a power is zero. The [label archive](inputs/chunk_controls.npz) contains these low rows for 512 training inputs and all 272 bins for 120 distinct blind inputs. Both label sets satisfy the bounds. Uncorrected predictions violate them on 1,898 of 2,880 blind pairs across 98 families. Some are very low power.

The [blind check](qa/chunk_consistency.json) fixes the fractional variance term at each label for comparing squared errors. Nearest projection in observational-error units reduces the median low-row penalty from 0.01008 to 0.00899 and its 90th percentile from 5.101 to 5.033. No stratum median increases. Raising the smaller incompatible value fails the median requirement. The worst error stays at 440.09. The largest absolute change in the fully normalized blind log likelihood is 1.021 for nearest projection. Only four blind points have log luminosity below 38.5.

The experimental `--consistent-chunks` flag in [forecast.py](scripts/forecast.py) applies the nearest projection to the ensemble mean after the PL correction. It leaves mock data, the unpaired bins, histories, the out-of-fold floor and the member scatter diagnostic unchanged. The all-bin original BT3 penalty falls only to 146.57. All published forecast chains keep their original likelihood. The [local BT3 calibration](COLD_CHECKS.md) uses independent simulations to test all 53 low-redshift bins, including the five asymmetric bins. It improves the prediction with only the X-ray parameters free and fails an escape-fraction stress test.

### Sensitivity of the posterior intervals

The [reweighting report](qa/chunk_sensitivity.json) replays the two cold ensembles for each of six native centroids. It uses the successful restart for BT3 history 2. The maximum discrepancy from the original saved log power likelihood was 0.000109. The change includes the quadratic and normalization at each prediction. We normalized weights in each ensemble, then averaged ensembles with equal mass. Reweighting from the log-uniform to the uniform break prior multiplies weights by the pivot.

Both priors passed the same weight and repeat checks used for the noise study. The minimum weight effective sample size was 2,166 per ensemble and the largest weight was 0.0137 after rounding up. At 20 and 30 h/Mpc the truth-in-interval decisions did not change, and neither did any decision on whether the blue fraction exceeded 0.95. BT10 history 2 still missed the input at both scales. For BT3 history 2 at 20 h/Mpc the lower limit in log power ratio moved from 0.271 to 0.175 under the log-uniform prior and from 0.066 to effectively zero under the uniform prior. A blue fraction close to unity can coexist with very little enhancement at a given scale. These conditional weight checks do not measure a Bayes factor against exact PL.

## Reproduction

The compact audit and table run on CPU with the [paper environment](REPRODUCE.md) from the repository root.

```sh
python paper/scripts/chunk_consistency.py
python paper/scripts/thermal_audit.py
python paper/scripts/thermal_table.py
python -m pytest -q paper/tests/test_chunk_consistency.py paper/tests/test_history_checks.py
```

The [sensitivity calculation](scripts/chunk_sensitivity.py) requires the six ordered native centroid files, using `restart` for BT3 history 2 and `centroids` for the rest. Run `python paper/scripts/chunk_sensitivity.py "$NATIVE_RUNS" paper/qa/chunk_sensitivity.json --device cuda`. It checks their SHA-256 digests against [the native fits](qa/native_fits.json). The compact inputs reproduce the blind check and native history comparisons independently of those large chains.

### Generating new native data

Use an isolated checkout and a fresh output directory on the [native backend](NATIVE_NOISE.md). The GPU worker writes a source receipt for each pair and refuses to reuse output directories. The thermal callback adds volume means to the saved coeval records. The [reduction](scripts/thermal_audit.py) checks the backend, phases, coordinates, box, grids, chunk centers and 361 coeval redshifts. Use Python with the paper dependencies for reduction and the separately pinned simulator runtime for the Slurm arrays. It also compares the three original injection spectra and ionization histories to the earlier native archives.

For each simulation block, submit one array index per pair in its plan. The following helper works with the default slots and does not select a partition or account. Supply the backend paths and Slurm settings appropriate to the production installation. For array limits below 16, split the basis plan at index 8, using the third positional argument of `native.sbatch` as the offset for the second half.

```sh
submit_history_block() {
    : "${RAW:?Set RAW to a fresh output directory}"
    block=$1
    plan="paper/inputs/${block}_plan.json"
    last=$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["cases"])-1)' "$plan")
    sbatch --wait --array="0-$last" paper/scripts/native.sbatch "$RAW/$block" 2 0 "$plan" &&
        python paper/scripts/thermal_audit.py --freeze "$RAW" --blocks "$block"
}
```

The search can be repeated separately on an allocated GPU or with `--device cpu`. The released candidate lists preserve the original numerical choices. Different library versions may change the optima.

```sh
set -e
python paper/scripts/thermal_plan.py thermal
submit_history_block thermal
python paper/scripts/history_search.py paper/qa/history_search.json --device cuda
python paper/scripts/thermal_plan.py cross
submit_history_block cross
python paper/scripts/thermal_fit.py basis
submit_history_block basis
python paper/scripts/thermal_fit.py fit
python paper/scripts/thermal_fit.py joint
submit_history_block joint
python paper/scripts/thermal_audit.py --select
submit_history_block validate
python paper/scripts/thermal_audit.py
python paper/scripts/thermal_table.py
```

In the [full native report](qa/thermal_audit.json), labels ending in 0 and 1 refer to the first and second BT10 histories. Each `by_z` row records PL minus BT in neutral fraction, fractional kinetic and spin temperature, brightness and electron fraction. `d2_by_z` uses the first 12 redshift nodes of the power grid. `native_residual` follows the original 272-bin order. The stage comparison interpolates each coeval spectrum at the first crossing in cosmic time of a given neutral fraction, averages the two phase spectra and divides the Euclidean norm of their difference by the BT norm. These unweighted coeval comparisons and the redshift-matched HERA distances have different units of comparison.
