# Local calibration for cold BT3 light cones

## Design and decision rule

This is a follow-up to [the low-redshift failure](HISTORY_CHECKS.md) of BT3 history 2. The previously examined four interventions and the six phases at the original injection are diagnostics. They do not enter training or the holdout decision.

* Fix the other eight coordinates at the original injection. Train on a 4 by 4 grid in log X-ray luminosity (38.00, 38.22, 38.52, 38.80) and cutoff energy (250, 500, 800, 1200 eV), with the same two new phases throughout. The [frozen plan](inputs/cold_plan.json) contains every parameter and seed.
* Fit the square root of each two-phase mean native chunk power by bilinear interpolation on this grid. Square first and apply the original redshift interpolation and mask second. Replace only the 53 bins of the 5.9 and 6 rows, including all five unpaired bins. Preserve the other 219 bins, auxiliary likelihood and variance formula.
* Hold out eight interior parameter points with independent phase pairs. Use the primary low-row loss of [the blind check](scripts/chunk_consistency.py), with the 20% term fixed at the native mock and the production floor. Require smaller median and 90th percentile than both the unmodified surrogate and its nearest projection, at least six of eight improvements over the unmodified surrogate, and smaller summed loss on the five unpaired bins. Record every point, including failures of the data cuts. Report the fully normalized prediction-dependent likelihood change separately.
* At each holdout, shift log escape fraction by 0.025 dex, alternating signs and keeping the same phases. Evaluate this deliberately out-of-domain extrapolation separately. These stress points cannot justify changing the original posterior or using the correction away from the fixed family. A successful calibration is an opt-in two-parameter diagnostic only.

## Independent validation

All eight original holdouts and all eight escape-fraction perturbations pass the LF, optical-depth and dark-pixel cuts. The table compares the same low-row losses with the fractional model variance evaluated at each simulation. Each unpaired entry sums the loss on the five asymmetric bins across all eight points.

| Sample and predictor | Median | 90th percentile | Maximum | Unpaired sum |
|---|---:|---:|---:|---:|
| Held out, original | 36.22 | 107.30 | 114.45 | 154.28 |
| Held out, projected | 33.98 | 102.41 | 110.49 | 154.28 |
| Held out, local | 5.01 | 24.80 | 33.02 | 31.60 |
| Escape fraction shifted, original | 32.91 | 94.51 | 104.79 | 135.13 |
| Escape fraction shifted, projected | 28.25 | 90.78 | 94.83 | 135.13 |
| Escape fraction shifted, local extrapolation | 18.13 | 144.42 | 264.45 | 214.82 |

The local fit meets the prespecified criteria on the fixed slice, with improvements at six of eight points. The exceptions at (38.36, 590 eV) and (38.56, 540 eV) have losses of 33.02 and 10.94 compared with 14.15 and 6.50 originally. The extrapolation improves only five of eight points. At (38.68, 1100 eV), increasing log escape fraction by 0.025 causes the extrapolation to yield a loss of 264.45 compared with 9.06 from the original predictor.

The original BT3 injection has a separate historical diagnostic with the 20% term evaluated at each prediction. Its full penalty changes from 150.44 to 11.91. The two low rows contribute 140.13 and 1.60 respectively, with 84.46 and 1.14 from unpaired bins. The rest of the prediction is unchanged. The [report](qa/cold_calibration.json) records all 272-bin penalties and normalized likelihood shifts, including the Gaussian determinant. The observational and surrogate uncertainties have not been recalibrated. The earlier 10D posteriors retain their original predictions.

## Phase diagnostic

After inspecting the independent holdouts we repeated the eight positions with the two training phases, leaving the interpolator unchanged. The local predictor improved on the original at all eight matched points, with a median loss of 0.57 and a 90th percentile of 0.86. These repeats share the training phases and do not count as independent successes.

To compare residuals on the same scale, split prediction minus independent power into prediction minus matched power and matched minus independent power. Keep the variance at the independent power for all three terms, including the cross term. At (38.36, 590 eV) the interpolation, phase and cross terms contribute 1.24, 47.00 and −15.22 to the loss of 33.02. At (38.56, 540 eV) they contribute 0.15, 13.68 and −2.89 to the loss of 10.94. Phase variation accounts for much of the discrepancy at these two points. Two phases per estimate are insufficient to calibrate a variance model.

## Reproduction

Use the [paper environment](REPRODUCE.md) from the repository root. The first command recomputes the full report from compact phase pairs. The second prints a ten-coordinate parameter vector and all 272 powers in the original mask order. Its arguments are log luminosity and the cutoff in eV. All other coordinates are fixed.

```sh
python paper/scripts/cold_calibration.py
python paper/scripts/cold_calibration.py --predict 38.15 500
python -m pytest -q paper/tests/test_cold_calibration.py
```

To repeat the native simulations use a fresh output directory on the [pinned backend](NATIVE_NOISE.md). Set `RAW` to the absolute output directory shared with the reduction host. Each index writes a pair of simulations and the worker refuses to overwrite an existing pair. The second plan is a diagnostic selected after seeing the independent results.

```sh
set -e
: "${RAW:?Choose an absolute data directory}"
python paper/scripts/cold_plan.py
for start in 0 8 16 24
do
    sbatch --wait --array=0-7 paper/scripts/native.sbatch "$RAW/cold" 2 "$start" paper/inputs/cold_plan.json
done
python paper/scripts/cold_plan.py --repeat
sbatch --wait --array=0-7 paper/scripts/native.sbatch "$RAW/cold_repeat" 2 0 paper/inputs/cold_repeat_plan.json
python paper/scripts/cold_calibration.py --freeze "$RAW"
```

The full [training and test archive](inputs/cold_pairs.npz) and [matched-phase archive](inputs/cold_repeat_pairs.npz) include the native coeval means, chunk powers, masked spectra and seeds. The source inventories record the pinned simulator, compiled code and checksums for every raw task. Only the 16 `train` rows enter the interpolator. The public predictor rejects changes to any fixed parameter or extrapolation beyond the training rectangle.
