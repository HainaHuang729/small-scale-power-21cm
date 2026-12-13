# Matched-resolution pilot for the BT10 halo population

## Scope and decision rules

The first PL counterpart in the [history experiment](HISTORY_CHECKS.md) reaches the prior boundary at a turnover mass of 10⁸ solar masses. Test whether the simulated halo abundance and collapsed mass at this scale are stable under a change of particle sampling. This is an independent collisionless experiment with the same cosmological parameters and spectrum prescription. It does not replace the source model in the 21-cm simulations.

* Use 4 h⁻¹ Mpc periodic boxes at 192³ and 256³ particles, two random seeds and both PL and BT10. Fix the PM mesh at 256³. Initialize at redshift 149 with second-order Lagrangian perturbation theory in ICU, using the paper's mode-6 spectra at fixed σ₈ = 0.815. Evolve with gravityCU. Save redshifts 10 and 8. Use the GPU friends-of-friends finder with linking length 0.2 times the mean particle separation and at least 32 particles. All mass cuts refer to total FoF masses in solar masses.
* Start from identical retained Gaussian Fourier coefficients in each box. A common spherical cutoff of 80 h/Mpc fits inside the coarser grid and prevents resolution-dependent additions of short modes. The initial plan also ran both cosmologies at 192³ for the first seed with the cutoff reduced to 40 h/Mpc. These are limits on the input modes. The full z = 0 spectra are normalized before either cutoff. No normalization to the variance of this small box is applied.
* Check 10⁸, 3 × 10⁸ and 10⁹ solar masses. Compare cumulative counts, mass fractions, and the BT10/PL enhancement in each statistic. Require at least 64 particles at threshold on both grids, at least 20 halos per model, phase and resolution, and relative changes of at most 10% from coarse to fine in both individual abundances, both mass fractions and both enhancement ratios for each seed. Keep sparse thresholds unresolved. This local tolerance is a diagnostic choice for this pilot.
* Split each box into 4³ cells. Tabulate the fraction of particles in qualifying groups in bins of cell density relative to the mean (below 0.75, 0.75 to below 1.25 and at least 1.25). Count particles by their positions. Use periodic halo centers and the slope of halo number overdensity on matter overdensity for a separate cell-scale clustering check. A 4 h⁻¹ Mpc box cannot measure asymptotic large-scale halo bias. These secondary statistics do not enter the abundance decision.
* The trial at 64³ is a software check only. No particle outputs or thresholds from that trial enter the pilot.

## Follow-up on the mode cutoff

The initial 40 versus 80 h/Mpc check at 192³ and seed 2026121341 changed the BT10/PL abundance ratio above 10⁸ solar masses by about one third. After seeing it, we added [six runs](inputs/halo_confirm.json) to complete the lower-cutoff comparisons for both grids and both phases. The [original ten simulations](inputs/halo_plan.json) and primary decision rule were kept unchanged. The two grids share phases, so the four comparisons across the two seeds are correlated.

## Results

The [full report](qa/halo_pilot.json) contains the per-seed FoF counts, number densities, collapsed fractions, cell statistics and all six resolution ratios. The two resolution columns below give the largest absolute percentage change from 192³ to 256³ particles across both seeds and all six statistics at fixed cutoff. The last two columns divide the BT10/PL ratio at 80 h/Mpc by the ratio at 40 h/Mpc, separately for counts and collapsed fractions. Each range spans the two resolutions and two seeds. These ranges describe the tested boxes only.

| Redshift | Minimum mass (solar masses) | At 80 h/Mpc | At 40 h/Mpc | Count ratio change | Collapsed fraction ratio change |
|---:|---:|---:|---:|---:|---:|
| 10 | 10⁸ | 3.9% | 6.9% | 1.360–1.477 | 1.297–1.378 |
| 10 | 3 × 10⁸ | 5.7% | 9.0% | 0.927–1.056 | 0.970–1.101 |
| 10 | 10⁹ | Sparse | 25.0% | 1.091–1.471 | 1.036–1.358 |
| 8 | 10⁸ | 3.0% | 3.3% | 1.338–1.352 | 1.182–1.208 |
| 8 | 3 × 10⁸ | 3.1% | 4.3% | 0.855–0.951 | 0.915–0.971 |
| 8 | 10⁹ | 8.6% | 6.6% | 0.812–0.923 | 0.911–0.991 |

Five of the six redshift and mass combinations pass at each cutoff. At redshift 10 above 10⁹ solar masses, PL has only 16–18 halos per box at 80 h/Mpc. At 40 h/Mpc the first seed gives 20 and 25 PL halos, a 25% change. The second seed passes at this lower cutoff. We leave this combination unresolved at both cutoffs.

The 10⁸ solar mass threshold corresponds to about 88 and 208 particles on the two grids. At redshift 10 with 256³ particles and a cutoff of 80 h/Mpc, PL has 512 and 525 qualifying halos, compared with 4,126 and 4,087 for BT10. The corresponding mass fractions are 1.86% and 1.71% for PL and 10.81% and 10.57% for BT10. Doubling the initial cutoff raises the BT10/PL count ratio by 36–48% at redshift 10 and 34–35% at redshift 8. The effect weakens and can reverse at higher mass. Particle sampling at fixed bandwidth alone cannot establish convergence with respect to the shortest modes.

These results apply to collisionless FoF halos with a sharp mass cut. The turnover parameter in the source model instead controls a smooth duty fraction. The comparison does not determine an effective turnover mass, validate the emissivity model, establish large-scale bias convergence or specify the physical cutoff of the initial spectrum. The production light cones and posterior weights remain unchanged.

The [paired volume study](HALO_VOLUME.md) extends these tests to 8 h⁻¹ Mpc and 120 h/Mpc. It retains all 16 runs in this pilot and adds a separate measurement of halo clustering.

## Reproduction

```sh
python paper/scripts/halo_audit.py
python paper/scripts/halo_table.py
python -m pytest -q paper/tests/test_halo_pilot.py
```

The CPU replay verifies the [plan](inputs/halo_plan.json), [two spectra](inputs/halo_power.npz), [FoF group and cell data](inputs/halo_catalogs.npz) and [per-run receipts](inputs/halo_sources.json). The paired inputs are generated from orthonormal Fourier transforms of 128³ white-noise cubes, using the same retained amplitudes and phases before padding each particle grid. An independent calculation on the original Fourier lattice predicts the first-order displacement RMS. The replay checks this value against ICU at a relative tolerance of 10⁻⁵, checks common phases by digest, and matches the grouped particle counts against the mass assigned to cells. The spectral tables use h/Mpc and (Mpc/h)³. Particle positions and number densities use comoving Mpc.

Regenerating catalogs requires ICU with external white-noise and tabulated-power support, the gravityCU slab executable with GPU FoF outputs, and an allocated GPU node. The input manifest includes the ICU source digests and both executable hashes. Supply `ICU_SRC`, `FFTW_INC`, `FFTW_LIB`, `GRAVITYCU` and `HALO_PYTHON` for the installation. The last path should provide NumPy and SciPy. Use a fresh execution directory with the checkout visible, and set the scheduler account and partition locally. Run the last command in the paper environment.

```sh
set -e
python paper/scripts/halo_plan.py
sbatch --wait paper/scripts/halo_build.sbatch
sbatch --wait --array=0 paper/scripts/halo.sbatch smoke --smoke
sbatch --wait --array=0-9 paper/scripts/halo.sbatch halo
python paper/scripts/halo_plan.py --confirm
sbatch --wait --array=0-5 paper/scripts/halo.sbatch halo --confirm
python paper/scripts/halo_audit.py --freeze halo
python paper/scripts/halo_table.py
```

The build and run paths are relative to the checkout. The worker rejects existing output cases. It stores group sizes, periodic centers, cell counts and run metadata. Individual particle snapshots stay in job-local scratch space and are released when each worker exits.
