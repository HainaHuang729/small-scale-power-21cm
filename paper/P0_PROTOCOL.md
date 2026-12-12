# Targeted inference checks

Keep the normalized v4 release and the projected likelihood separate. The latter uses a fixed half-width of 0.0875 in slope, one cell in both LF grids, and the original PL reference pivot of 10. The compact correction is an interpolation choice. Neither its width nor its reference is calibrated on the injections.

## Rules fixed before the new runs

* Require zero PL dependence to numerical precision (absolute log likelihood span below 1e-7 on CPU) on both frozen PL injections and the 128 replay controls. Check both sides of the PL limit and exact recovery outside the window.
* Use the archived two noiseless injections per shape unchanged. Run new independent SMC populations from the prior with 1024 and 2048 particles, 24 and 40 rejuvenation proposals per level, then cross-check by a separate stationary Markov chain. Examine PL 2 and BT10 1 first. Retain the full temperature ladder, ancestor counts and branch probabilities. Compare both pivot priors. Treat the two SMC runs as stress tests, never pool their equal-weight samples with MCMC.
* Require independent production repeats to agree in blue probability within 0.03 and all three pointwise log-power quantiles (2.5%, 50%, 97.5%) within 0.10 dex at both 20 and 30 h/Mpc. Check the matched D0 by the same rules. Report misses even if the repeat checks pass. Reuse of a mock does not measure coverage.
* Restart RT(5,0.5) and BT(20,3.0) with the original LF27, truth-centred optical depth and two-phase power targets. Preserve the ordered draws. For all stationary runs check rank and folded split R-hat of ensemble means at most 1.01 and retained lengths greater than 50 times both ensemble and walker autocorrelation times. Require log interval-odds Monte Carlo error at most 0.2 under each pivot prior to quote odds. Do not translate an empty tail to odds by adding counts.
* For BT3 run dedicated rare-event sampling, repeat with independent populations and test sensitivity to the intermediate cut schedule. Require both log-probability Monte Carlo errors at most 0.2 and agreement between schedules within three combined standard errors. A direct overlap check at a less extreme cut is required. Distinguish simulation error, emulator bias and posterior Monte Carlo error. No native tail calibration or exact-PL model odds are implied.

## Outcomes

The [PL audit](qa/p0_controls.json) compares the original likelihood with the default projected model. Both PL mocks and all 128 controls have zero spread at fixed galaxy parameters. The implementation, physical bounds and model choices are described in the [reproduction guide](REPRODUCE.md#power-law-limit). Tables and figures for the frozen archive retain their original interpretation. Appendix C and Table X give the separate follow-up.

### Fixed observations and six noiseless injections

The [matched results](qa/p0_matched.json) preserve all pilot, SMC, short-chain and production comparisons. Two fresh SMC populations alone still differed by up to 0.266 dex in the three log-power quantiles. Each population initialized its own stationary ensemble. Gaussian random walks, differential proposals from frozen donor banks and Student mixture jumps are corrected by the Metropolis ratio. We swap adjacent inverse temperatures. D0 tempers the auxiliary likelihood. D1 holds the auxiliary data fixed and tempers only the normalized power likelihood. No temperature exchange connects the two independent populations. The 10D prior is flat in log pivot and linear in star formation time, so proposals in log time require the Jacobian.

D0 passed with 12,000 post-warmup steps. All six short D1 runs failed at least one mixing criterion. We restarted D1 with longer chains of 60,000 to 84,000 steps. The two cold ensembles met the agreement rule on both priors. The largest differences in blue probability and log-power quantiles were 0.0087 and 0.0917 dex. Under the log-uniform prior, D0 gave 0.903 and 0.901. PL 2 gave 0.741 and 0.746. At both test scales the original mocks fell inside the 95% intervals in each repeat, including the earlier disjoint BT10 1 estimates. These are six selected parameter settings and zero independent noise realizations. The [native follow-up](NATIVE_NOISE.md) replaces the surrogate mocks and repeats the test with independent observational noise. The two matched BT3 mocks and BT10 1 still do not pass the separate precision test for quoting interval odds.

[Paired reweighting](qa/p0_sensitivity.json) uses the same ordered draws for widths 0, 0.04375, 0.0875 and 0.175. The largest shift in blue probability was 0.0024. The smallest importance-weight ESS was 52% of the draw count, before autocorrelation. These diagnostics cannot find a missing mode or validate the interpolation against native simulations.

### Conditional RT and BT20

Both 72,000-step training runs narrowly missed the rank or folded R-hat threshold. [Separate trials with a frozen Student mixture](qa/p0_mixture_trials.json) alone also failed. We used the training runs only to fit proposals for two cold temperatures and retained ordinary moves and replica exchanges. The proposal for each ensemble was fit to its own group. Every state was rescored for the target likelihood. The final runs used 4,800 warmup and 36,000 post-warmup steps with five walkers at each of eight temperatures. See [all four outcomes](qa/p0_horizons.json).

| Conditional run | Archived maximum R-hat | v4 restart | Projected restart | Projected 95% interval at 30, log pivot prior | Input |
|---|---:|---:|---:|---:|---:|
| RT(5,0.5) | 1.0146 | 1.0081 | 1.0039 | [−0.343, 0.726] | −0.364 |
| BT(20,3.0) | 1.0169 | 1.0019 | 1.0023 | [−0.001, 1.324] | 0.358 |

Across the four restarts the smallest ensemble and walker length ratios exceed 397 and 1,873. Both priors pass the log-odds precision check. The RT miss persists under both priors. A successful sampling diagnostic does not imply calibrated recovery.

### Conditional BT3 tail

The historical BT3 archive has zero nonblue draws. [Exploratory splitting](qa/p0_tail_pilots.json) kept only five and three ancestors and produced log probabilities of −34.39 and −34.85 under the log-uniform pivot prior. A direct restricted calculation found broader support in both slope and pivot. The initial geometric ladder had only 14% acceptance at the coldest swap and failed the mixing check. We excluded those trials from the estimate.

We independently sampled three supports, the full slope range, slopes up to 2, and slopes up to 0.968. Each run starts from its own prior and includes the LF27, dark-pixel and truth-centred optical-depth terms at every temperature. For a restriction A, the posterior mass equals its auxiliary posterior mass times the ratio of the restricted and unrestricted expectations of the normalized power likelihood under the respective auxiliary posteriors. We estimated each log expectation by summing Bennett acceptance ratios between adjacent temperatures. For a uniform pivot prior multiply by the ratio of cold means of the pivot on the restricted and full supports. All three arms use two distinct temperature schedules. The tail uses 19 temperatures with extra points near unit inverse temperature. The adjacent cold swap rate rose above 88%.

We retained within-run covariance across temperatures and endpoints in the linearized estimating equations. For each schedule we used the larger standard error from 12 or 24 contiguous time blocks, averaging all walkers within each block. For the mean of the two log estimates, the reported error is the larger of the propagated error and half the difference between schedules. These are Monte Carlo uncertainties alone.

| Model | Natural log of nonblue mass, log pivot | Natural log of nonblue mass, uniform pivot |
|---|---:|---:|
| [Original v4](qa/p0_tail_v4.json) | −28.26 ± 0.07 | −28.90 ± 0.07 |
| [Projected](qa/p0_tail_projected.json) | −30.04 ± 0.13 | −29.28 ± 0.11 |

The less extreme cut passed the direct-count check for each schedule and prior. For example, the projected log-pivot estimates at slope 2 were 0.0716 and 0.0729, compared with direct fractions of 0.0639 and 0.0781. [Cross-evaluation on both model samples](qa/p0_paired_tail.json) estimates projected minus v4 log shifts of −1.93 and −0.52, compared with −1.78 and −0.37 from the separate paths. Both calculations reuse draws. The projection shifts the log-pivot tail by more than the Monte Carlo error. The [subsequent native checks](NATIVE_NOISE.md#native-likelihood-checks) sampled two projected and two legacy tail points. Their strongly concentrated weights rule out a precise native correction from this small sample.

## Reproduction

For CPU validation without raw chains, run the commands below from the repository root. The [fixed checkpoints](qa/p0_checkpoints.json) comprise 16 draws from each of 17 final runs. Their maximum absolute difference from the GPU physical log likelihood is below 0.0001. The table script reads the stored release summary.

```sh
python paper/scripts/p0_controls.py
python paper/scripts/p0_checkpoints.py
python paper/scripts/p0_table.py
python -m pytest -q paper/tests
```

For a fresh run use `bash paper/scripts/run_p0.sh /path/to/new-output cuda` on an allocated GPU node. The [driver](scripts/run_p0.sh) lists the exact seeds, step counts, temperatures via the invoked scripts and all production reductions. It runs sequentially. The recorded jobs ran independently per target with Python 3.11, NumPy 1.26.4 and PyTorch 2.5.1+cu121 on RTX 4090 GPUs with TF32 disabled. Use `cpu` for the portable, much slower path. The release includes numerical summaries, source and input hashes, and the compact replay slice. Full ordered arrays stay in the run directory. Fresh trajectories can differ across environments.

The excluded splitting pilots can be repeated with `split_tail.py` using `--start h1/bt3.npz --fraction .25 --seed 6121701` and `--start h2/bt3.npz --fraction .4 --seed 6121702`, supplying the run paths and distinct output stems with `--out`. For the excluded geometric pilot use `bt3_bridge.py --upper .968 --seed 6121810 --out brtail` without the dense option. The fixed-mixture trials used `frozen_mixture.py` with the ptlong bank, seeds 6121900 and 6122000, and widths 0.0875 and 0. All seed arguments are base seeds. The per-target offsets are defined in the scripts.
