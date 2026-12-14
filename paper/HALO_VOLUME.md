# Volume and short-mode checks for the halo pilot

## Design

The [pilot](HALO_PILOT.md) found sensitivity to the upper wavenumber of the initial density field. The [new plan](inputs/halo_volume_plan.json) retains its two seeds, z = 149 initial conditions, PL and BT10 spectra, FoF settings, redshifts 10 and 8 and mass thresholds of 10⁸, 3 × 10⁸ and 10⁹ solar masses. The first threshold is the primary diagnostic. Each row of the matrix runs both shapes with both seeds.

| Side (h⁻¹ Mpc) | Particles | PM mesh | Initial cutoffs (h/Mpc) | Runs |
|---:|---:|---:|---|---:|
| 4 | 192³ | 256³ | 40, 80 | 8 from pilot |
| 4 | 256³ | 256³ | 40, 80 | 8 from pilot |
| 4 | 192³ | 256³ | 120 | 4 new |
| 4 | 256³ | 256³ | 120 | 4 new |
| 8 | 384³ | 512³ | 40, 80, 120 | 12 new |
| 8 | 432³ | 512³ | 80, 120 | 8 new |

The 4 to 8 comparison at 192³ and 384³ keeps the particle mass, comoving force softening and PM spacing fixed. All boxes are periodic. For each pilot seed we Fourier transform a new 320³ real Gaussian field with the seed increased by 20. Below or at 80 h/Mpc the even harmonics along all three axes take their unit-variance coefficients from the original 128³ draw. The 4 h⁻¹ Mpc box uses the even harmonics alone. Both volumes thus share all Gaussian coefficients at common physical wavevectors up to each cutoff. Filtering precedes the second-order displacements. The Fourier normalization of density still depends on volume. The boxes are correlated and the larger one includes longer wavelengths. The small box is not a subvolume cut from the large one.

## Comparisons and criteria

* Change the side at fixed particle mass at 40, 80 and 120 h/Mpc. Compare 384³ and 432³ at fixed side for 80 and 120 h/Mpc. Compare 40 to 80 and 80 to 120 at 384³, with a further 80 to 120 comparison at 432³. Repeat the particle and cutoff tests in the smaller boxes.
* For each mass and redshift require at least 64 particles at the threshold and at least 20 halos for every participating box. Compare the PL and BT10 cumulative number densities, collapsed mass fractions and their two BT10/PL ratios. Check the fractional change relative to the first member of each comparison. A pass requires every absolute change to be at most 10% for each seed. Count densities allow comparisons across volumes.
* Separately test clustering with the same 10% tolerance on PL, BT10 and the BT10/PL ratio for each seed. Use the slope of halo number overdensity on matter overdensity in 1 h⁻¹ Mpc cells for all 44 runs. This statistic includes the effect of cell smoothing.
* For the new runs, measure b = Σ Re(δₕ δₘ*) / Σ |δₘ|² over Fourier modes in each band. Use [π/4, π/2) and [π/2, π) h/Mpc in the larger box. Only the second band is available in both boxes. At 120 h/Mpc also compare the exact same 26 signed wavevectors in this second band, taking the even harmonics of the larger box. Conjugate wavevectors carry identical real products. They do not count as independent samples.
* Assign particles and periodic FoF centers to the same 0.125 h⁻¹ Mpc cells. Repeat with twice the cell width by summing neighboring counts. Use the finer measurement and flag changes over 10% in either model or their ratio under this mesh check. Missing, nonpositive or sparse measurements cannot establish stability. The two seeds provide a sensitivity check, with no confidence interval. No shot-noise subtraction, linear extrapolation, or independent-mode error estimate enters these cross statistics. The lowest wavenumber in the larger volume is π/4 h/Mpc, so the tests cannot establish the zero-wavenumber bias.

## What changes at the lowest mass cut

The following ratios compare BT10 with PL above 10⁸ solar masses for 384³ particles in the larger volume. The endpoints span the two seeds. The same realizations enter all three cutoffs. The two bias columns correspond to the two Fourier bands in increasing order of wavenumber.

| Redshift | Cutoff (h/Mpc) | Number density | Collapsed fraction | Cell slope | Low-band bias | Mid-band bias |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 40 | 5.310–5.669 | 3.803–4.227 | 0.525–0.536 | 0.557–0.589 | 0.510–0.518 |
| 10 | 80 | 7.590–8.208 | 4.979–5.561 | 0.480–0.492 | 0.504–0.553 | 0.460–0.468 |
| 10 | 120 | 7.106–7.687 | 4.749–5.292 | 0.499–0.505 | 0.521–0.561 | 0.472–0.485 |
| 8 | 40 | 3.873–4.203 | 2.743–2.993 | 0.562–0.573 | 0.591–0.596 | 0.537–0.551 |
| 8 | 80 | 5.189–5.494 | 3.262–3.539 | 0.527–0.531 | 0.553–0.569 | 0.507–0.513 |
| 8 | 120 | 4.898–5.187 | 3.133–3.402 | 0.538–0.550 | 0.564–0.589 | 0.521–0.526 |

Increasing the cutoff from 40 to 80 h/Mpc raises the number-density ratio by 31–45%. The next step lowers this ratio by 5.6–6.4%. At each cutoff and redshift the BT10 halos are more abundant and have lower cross bias in both bands. These ratios apply to all qualifying groups. A source-weighted field could have a different response.

At the two higher cutoffs, changing the particle sampling from 384³ to 432³ in the larger box changes the count and mass statistics by up to 2.53% after rounding, and the cell and full-band bias statistics by less than 2.4%. Repeating the 80 to 120 h/Mpc comparison at 432³ lowers the BT10/PL count ratio by 6.1–6.4%. Doubling the measurement cell width changes bias by at most 1.30% at the primary mass cut, including the subset of shared wavevectors.

At matched particle mass, changing the box side from 4 to 8 h⁻¹ Mpc changes at least one mass fraction or its BT10/PL ratio by 22–31% at every cutoff and redshift. As a follow-up we decomposed the difference into contributions from three disjoint mass intervals. At redshift 10 and cutoff 80 h/Mpc, the PL collapsed fraction rises by 25.99% and 19.53% for the two seeds. Groups of at least 10⁹ solar masses contribute 23.85 and 17.26 percentage points of these changes. The two smaller mass intervals together contribute 2.15 and 2.27 points. The [report](qa/halo_volume.json) stores both the absolute changes and the changes divided by the original collapsed fraction above 10⁸ solar masses. Two pairs of boxes cannot determine a correction for a population of independent volumes.

At 120 h/Mpc the mid-band bias check across volumes changes by up to 18.9% at redshift 10 and 12.6% at redshift 8. Restricting both boxes to the same 26 signed wavevectors gives 15.7% and 9.1%. Thus even the matched-mode comparison fails the 10% criterion at redshift 10. Both matched-mode estimates depend on a small number of waves.

## Higher mass thresholds

The [complete tables](qa/halo_volume_summary.md) include every comparison. In the larger volume both particle-resolution checks and both 80 to 120 h/Mpc checks pass for the six redshift and mass combinations in number density, mass fraction, cell slope and the two full Fourier bands. The subset of even harmonics has less information. Above 10⁹ solar masses at redshift 10 its bias changes by 10.34% between particle resolutions at 120 h/Mpc and by 10.67% between the two higher cutoffs at 432³. The failure of this restricted test is retained.

The original sample shortage above 10⁹ solar masses at redshift 10 is relieved in the larger box. For example, at 80 h/Mpc the two 384³ PL runs have 193 and 182 qualifying halos compared with 18 and 17 in the matched small boxes. The cross-volume test still includes the small counts and stays unresolved at this threshold. Agreement at a fixed box size does not settle the volume or longer-wavelength dependence. The light-cone source prescription and all likelihood weights remain unchanged.

The [25 h⁻¹ Mpc extension](HALO_BOX25.md) uses new 8 h⁻¹ Mpc controls at the same particle mass as the 25 h⁻¹ Mpc runs. It follows the two higher mass cuts and adds a band below π/4 h/Mpc.

## Hardware and checks

The 432³ runs reached the memory limit on the 24 GB nodes during the first FoF step. Both models of the first seed stopped, and the other six tasks on those nodes were retired after replacements started. The complete 432³ set runs on 48 GB nodes with the same executables, plan, PM mesh and FoF settings. As a check on changing partitions, the PL and BT10 runs for seed 2026121341 at 384³ and 120 h/Mpc are repeated on the second partition. The two extra runs are diagnostics selected after the memory failure. They are excluded from the 28 planned runs and all primary comparisons. The matched runs have identical input and binary digests. Their catalogs differ slightly. Across both redshifts and all mass thresholds, the largest change in number density, collapsed fraction, cell slope or band bias, including the BT10/PL ratios and common modes, is 0.481%. The largest change above 10⁸ solar masses is 0.155%. This checks one seed at the highest input cutoff.

The [worker](scripts/halo_worker.py) saves the number of particles in each FoF group, periodic center cell indices, particle counts on each analysis mesh and the grouped particle counts in 1 h⁻¹ Mpc cells at each mass cut. Particle positions enter the matter field directly. Halo centers contribute once per qualifying group. The old catalogs have continuous centers and only the 1 h⁻¹ Mpc matter grid. No finer clustering measurement is inferred from them.

The [audit](scripts/halo_volume_audit.py) checks both executable digests and the ICU source digest against the pilot, validates the particle mass, force softening and initial growth, and compares shared coefficient and white-noise hashes. An independent implementation bins the squared Fourier amplitudes by mode radius. It checks the original 16 initial conditions and predicts each new first-order displacement RMS to a relative tolerance of 10⁻⁵. The replay also checks the mass in every thresholded catalog and requires the finer matter mesh to reproduce every 1 h⁻¹ Mpc cell count exactly.

## Reproduction

From the repository root in the [paper environment](REPRODUCE.md), regenerate the [full numerical report](qa/halo_volume.json), [six threshold tables](qa/halo_volume_summary.md) and [Table XIV](halo_volume.tex) on CPU.

```sh
python paper/scripts/halo_volume_audit.py
python paper/scripts/halo_volume_table.py
python -m pytest -q paper/tests/test_halo_volume.py paper/tests/test_halo_pilot.py
```

To regenerate the particle catalogs, first follow the [pilot build instructions](HALO_PILOT.md) with the same ICU and gravityCU binaries. Use a fresh absolute directory in `RAW`. Set `P24` and `P48` to the two GPU partitions and configure the scheduler account for the site. Here the 192³ and 256³ extension uses the 48 GB partition. The offsets keep every array below ten indices. Each job writes to a new directory and removes job-local particle snapshots on normal exit. Run the last two commands with the paper dependencies and the raw directories accessible.

```sh
set -e
: "${RAW:?Set the output directory}" "${P24:?Set the baseline partition}" "${P48:?Set the larger-memory partition}"
python paper/scripts/halo_volume_plan.py
submit_halo_volume_block() {
    sbatch --wait --partition="$1" --array="$2" --mem=44G --time=01:15:00 \
        --export="ALL,HALO_OFFSET=$3" paper/scripts/halo.sbatch "$RAW/$4" --volume
}
submit_halo_volume_block "$P24" 0-7 0 volume
submit_halo_volume_block "$P24" 0-3 8 volume
submit_halo_volume_block "$P48" 0-7 12 volume48
submit_halo_volume_block "$P48" 0-7 20 volume
submit_halo_volume_block "$P48" 0-1 4 hardware
python paper/scripts/halo_volume_audit.py --freeze "$RAW"
python paper/scripts/halo_volume_table.py
```
