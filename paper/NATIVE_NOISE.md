# Native checks and conditional noise experiment

## Design fixed before examining native residuals

The [selection](inputs/native_plan.json) fixes 16 cases with two phases each. Keep the six earlier matched injections, including failures of the native auxiliary screen. Compare the same PL point with pivot 1 and 10 using identical seeds. Repeat one archived CPU pair on the production GPU backend. Test the conditional BT3 full and restricted ensembles and two BT10 strata separately. Never count phases as independent parameter draws or use these few selected points to calibrate a posterior tail.

Use the mean of the two native power vectors for each matched truth. Freeze LF34, the real asymmetric optical depth likelihood and the dark-pixel constraint for D0 and every D1 fit. Report the native auxiliary screen at LF chi-square ≤ 51, optical depth within two side-specific standard deviations and neutral fraction ≤ 0.16. Keep the normalized projected likelihood, its 20% model term, OOF floor and the two original pivot priors. Retain the D0 chains. Refit all six D1 centroids with two independent replica ensembles. Earlier emulator chains may supply frozen proposals only. Apply the [production mixing and repeat rules](P0_PROTOCOL.md) unchanged.

For case i in manifest order use NumPy default_rng(SeedSequence([6122700, i])) to draw 32 independent standard normal vectors of length 272. The primary experiment adds these vectors scaled by the frozen observational standard deviations to the native means. Keep negative measurements. A paired sensitivity experiment correlates consecutive retained bins within each redshift row in disjoint pairs with correlation +0.3, preserving marginal variances. Use the original diagonal likelihood for both experiments. These are conditional noise trials with fixed phases and fixed auxiliary data. They do not sample astrophysical parameters, simulator discrepancy, foregrounds or a measured covariance.

Use the four coldest temperature levels per ensemble with separately estimated normalizing constants. For each prior require weight ESS ≥ 400 and maximum weight ≤ 0.02 in each ensemble, agreement to 0.03 in blue probability and 0.10 dex for the three quantiles at both scales. Check the zero-noise reweighting against the direct cold fit. Directly refit primary draw 0 of PL 2 and BT10 1 to test reweighting. Keep failed attempts. For a failed fit, count the trial as unresolved unless a direct fit passes. Require both ensembles to agree on the event before counting it. Report bounds over all 32 attempts, plus Wilson 95% sampling intervals spanning unresolved outcomes. Report 95% pointwise containment of the input log power ratio at 20 and 30 h/Mpc and the rate of blue posterior probability above 0.95. The latter is a diagnostic of this decision rule under each truth, with no interpretation as a point-null model test. These two scales exceed the initial-condition Nyquist frequency.

## What changes with native simulations

The [paired figure](figures/fig_native_noise.pdf) and [Table XI](manuscript_prd.pdf) compare the same six histories as Appendix C. The [numerical results](qa/noise_summary.json) include both priors, the baseline, the surrogate and native centroids, the interval widths, their changes from D0, and the trial outcomes. A native mock means a simulated input spectrum. Inference still uses the projected surrogate. HERA data are synthetic throughout.

| History | LF34 chi-square | Mean optical depth | Mean neutral fraction at 5.9 | Screen | Blue fraction on native centroid, log prior | Uniform prior |
|---|---:|---:|---:|---|---:|---:|
| Observed D0 | | | | | 0.902 | 0.863 |
| PL 1 | 27.18 | 0.05571 | 0 | Pass | 0.363 | 0.471 |
| PL 2 | 27.43 | 0.05086 | 0 | Pass | 0.688 | 0.727 |
| BT10 1 | 26.35 | 0.05882 | 0 | Pass | 0.9994 | 0.9983 |
| BT10 2 | 28.82 | 0.05355 | 0 | Pass | 0.675 | 0.736 |
| BT3 1 | 26.33 | 0.06582 | 0 | Pass | 0.9999 | 0.9995 |
| BT3 2 | 23.17 | 0.05449 | 0 | Pass | No nonblue draw | No nonblue draw |

The LF comes from the fixed, projected interpolation table. Optical depths use the same 32-point integration as the forecast. The neutral fraction at 5.9 is interpolated directly from the native coeval history. The [manifest](inputs/native_plan.json) contains the ten coordinates in Table I order and the exact source row for every injection. For the observational data and priors see the [reproduction guide](REPRODUCE.md). Blue fractions describe the retained chains. We withhold interval Bayes factors for BT10 1 and both BT3 histories because of tail precision. Where reported, the natural log interval Bayes factor is the log posterior odds minus log[(4−0.968)/(0.968−0.5)]. No point mass was assigned at PL.

At 30 h/Mpc, the BT10 input is 0.731 dex. For history 2, the native mock gives upper limits of 0.690 and 0.649, compared with 0.976 and 0.934 for the surrogate mock. The input at 20 h/Mpc is 0.461 dex and the native upper limits are 0.418 and 0.355. The other five native centroids contain their inputs at both scales under both priors. A strong conditional result for one history cannot be assigned to the spectrum as a whole.

For the primary noise test the two PL histories each produced zero trials above the blue threshold out of 32 under both priors. The Wilson upper endpoint is 10.7% per history. BT10 1 exceeded the threshold in 31/32 and 29/32 trials, respectively. BT10 2 did so in 0/32 for both. At 30 h/Mpc the intervals for BT10 2 include the truth in 10–11 trials under the log prior and 7–8 under the uniform prior. At 20 h/Mpc those ranges are 8–10 and 4–5. The paired covariance stress test gives 10–13 and 8–10 at 30 h/Mpc. This trial set probes conditional recovery at six selected histories. Instrument noise was varied, with the galaxy measurements, model discrepancy and simulated universe held fixed. The same draws are reused across priors, scales and the two noise assumptions. A Wilson envelope describes finite noise counts, conditional on the fitted chains. It does not propagate surrogate or finite-volume uncertainty.

The [trial accounting](qa/noise_summary.json) counts each history and noise index once. Of 192 independent primary realizations, 186 have a decision for every event under both priors. Four BT10 2 realizations have at least one disputed containment decision. Two BT3 2 realizations remain unresolved after direct refits. The paired covariance experiment has 20 realizations with at least one unresolved event. None of these trials was dropped from a denominator.

## Native likelihood checks

The [closure record](qa/native_closure.json) separates a change in mean at common variance, the change of variance in the quadratic, the determinant and reionization terms. The native convention retains observational noise and the fractional term evaluated on the native mean, dropping the emulator floor. We did not add the measured difference between two phases as a covariance. The matched comparisons use each injected native mean as data. The historical BT comparisons use the original conditional mocks and LF27. Absolute changes in log density include large offsets from the determinant.

* Changing the PL pivot alone gave exactly equal masked powers and histories at both phases. On the same seeds and parameters as archived CPU pair 9, the GPU backend changed the joint PL score by −0.2365. This is a check at a single point.
* The main BT3 projected full and nonblue runs contributed two distinct sampled points each. The joint changes were 18.03 and 14.77 in the full sample and 3.07 and 1.80 in the nonblue sample. Diagnostic weight ESS values were 1.08 and 1.52 out of two. The two legacy tail points gave 1.00. The BT10 high-score and near-PL checks each represent one parameter point. These strata are too small for a native importance correction to the full posterior or the rare-event odds.
* BT3 history 2 had the largest matched mean discrepancy. We added [four phases](inputs/phase_plan.json) after this discovery, only at this point. The original and extra means gave 150.44 and 145.35 for half the sum of squared residuals in units of fitted variance. About 93% came from the two interpolated rows at redshifts 5.9 and 6 in both comparisons. Both rows interpolate the same chunks at 5.7633 and 6.3551 with 24 common wavenumber bins. The coefficients of the higher-redshift chunk are 0.2310 and 0.4000. A shared simulation error can therefore affect both rows. The within-row covariance test does not address this dependence. No bins were removed or uncertainties adjusted. The extra phases did not enter any fit. The 36 simulated light cones comprise 16 planned pairs and two follow-up pairs, with repeated controls and shared seeds.

## Reproduction

Run from the repository root with the [paper dependencies](requirements.txt). Compact CPU verification uses the saved per-phase spectra, the frozen weight reductions and 16 draws from each stationary run.

```sh
python paper/scripts/native_audit.py
python paper/scripts/noise_release.py
python paper/scripts/noise_table.py
python paper/scripts/noise_plot.py
python -m pytest -q paper/tests/test_native_noise.py
```

The [trial archive](inputs/noise_trials.npz) stores per-case arrays. Suffixes log and linear index three groups (ensemble 1, ensemble 2, equal-mass mixture), 65 data vectors (zero noise, 32 diagonal, 32 paired) and nine statistics (blue fraction, three ordered quantiles at each of 20 then 30, weight ESS, largest weight). Quantiles are 0.025, 0.5 and 0.975. The errors arrays contain the 64 additive perturbations in the same order. Suffixes logZ and drift record relative log normalizations and maximum absolute power-score replay residuals. Suffixes log_mcse and linear_mcse record 24-block fluctuations of blue fraction at fixed estimated mixture constants. They omit the estimation error in the constants and cannot certify an unsampled tail. The initial prefix after the case name retains rejected BT3 estimates. In the [summary](qa/noise_summary.json), each outcomes row gives containment at 20, containment at 30 and blue fraction above 0.95, in that order. A null is unresolved. The [stationary records](qa/native_fits.json) include precise run lengths, chain hashes, proposal sources, replication checks and odds diagnostics.

The six production runs each used 4,800 warm-up steps, 60,000 post-warmup steps saved at stride ten and five walkers at each temperature in each ensemble. The first BT3 2 run failed with maximum R-hat 1.048 and a 0.302 dex quantile discrepancy. Its samples trained independent proposals for a new 72,000-step run. The restart reached 1.0011 and 0.093 dex. No failed draws were pooled. The two direct noise controls agreed with the mixture estimates within 0.022 in probability and 0.019 dex in quantiles. We additionally attempted 48,000-step direct fits for all nine primary noise indices failing numerical gates under either prior. The five such fits for BT3 2 failed mixing. We used each failed run as its own proposal training bank for a single independent 72,000-step restart at the same noisy data vector. Three restarts passed. Zero-based draws 4 and 11 still failed with maximum R-hat 1.01085 and 1.03764 and minimum ensemble length/IAT 49.5 and 27.2. They remain unresolved under both priors. Direct fits supersede the corresponding weighted estimates under both priors, with unresolved results if sampling or event agreement fails. The correlated sensitivity arm uses only the predeclared weight checks.

For a new inference run, execute `bash paper/scripts/run_native.sh /path/to/p0 /path/to/empty/output cuda`. It uses the compact pairs without a simulator and requires the original m1, m2 and ptlong proposal arrays from [the P0 driver](scripts/run_p0.sh). Each warm start is rescored. The released inference run used Python 3.11, NumPy 1.26.4 and PyTorch 2.5.1+cu121 with TF32 off on RTX 4090 nodes. Independent runs may follow other trajectories. The command `python paper/scripts/noise_release.py --freeze /path/to/output` packs a release using the exact P0 bank hashes in the checkout. Use a separate checkout for new frozen products. Full ordered arrays remain in the run directory.

The exact code digests for the runs on the cluster are listed here. The [repository manifest](artifacts.json) identifies the scripts and products shipped in this checkout.

| Cluster script | SHA-256 |
|---|---|
| native_worker.py | `ba3b22df0800150fb5e5ee9d06910236dfaaca91bf3a60ecb6d35902ae3cd4fa` |
| native_inference.py | `7aaabe08c7c0dbde5b9523a53fd9490a797623342c427811c11e7daa87ab2762` |
| stationary.py | `01f64a96614c4cfe15d6d7aa40b982a7e0bdd5b43dcbc3c32fd8f6517c10f006` |
| noise_reweight.py | `10888768921a12278803de429797c9f2121fb20b64eb81775e19f3fd5874b4c1` |

The original native simulation environment is external. [Source pins](inputs/native_sources.json) and [follow-up pins](inputs/phase_sources.json) record the production GPU build, flags via the submission driver, job IDs, compiled binaries and raw file hashes. The driver uses the original blind-suite worker and its Python 3.10 environment. The native worker now refuses to overwrite an existing receipt. The inference driver additionally reads the compact phase pairs. Both changes were made after the cluster runs. The runner checks the source pins and each task's 512-cell IC mesh, 128-cell ionization mesh, 250 cMpc box, 1.005 redshift factor, 361 coeval outputs and 12 light-cone chunks. To reproduce the selection, supply the ordered P0 tail archives and historical chains. On a compatible Slurm cluster with PS_GPU_ROOT and PS_BLIND_WORKER set, run these steps from the repository root. The final reduction runs after all three arrays complete.

```sh
python paper/scripts/native_plan.py /path/to/p0 /path/to/chains
sbatch paper/scripts/native.sbatch native 2 0
sbatch paper/scripts/native.sbatch native 2 8
sbatch --array=0-1 paper/scripts/native.sbatch phase 2 0 paper/inputs/phase_plan.json
python paper/scripts/native_audit.py --freeze native phase
```
