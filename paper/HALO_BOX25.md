# Halo abundance and clustering in a 25 h⁻¹ Mpc box

The [4 and 8 h⁻¹ Mpc study](HALO_VOLUME.md) traced most of the change in the PL collapsed fraction at redshift 10 and initial cutoff 80 h/Mpc to halos of at least 10⁹ solar masses. We increased the volume by a further factor of (25/8)³ ≈ 30.52 to test this population and measure halo–matter correlations on longer wavelengths.

## What changes with volume

The [per-seed results and sensitivity tables](qa/halo_box25_summary.md) separate the absolute statistics for PL and BT10 from their ratio. Across the two mass cuts, two redshifts and two choices of the small-box force mesh, the largest changes in the BT10/PL ratios are 4.10% in number density, 9.29% in collapsed fraction, 4.30% in cell slope, 8.92% in the low band and 6.31% in the mid band. The five ratios each meet the 10% criterion.

Absolute changes are larger. At redshift 10 above 10⁹ solar masses, the two large PL boxes contain 5,404 and 5,156 halos. The small PL boxes at PM256 contain 178 and 175. For the first seed, increasing the side lowers the PL mass fraction by 16.9% from PM256 and by 19.4% from PM128. The PL low-band bias rises by 28.9% and 25.0%, respectively. The second seed gives the opposite sign for the bias change. The largest BT10 changes in mass fraction and low-band bias are 11.87% and 19.84%. Only the 3 × 10⁸ solar mass cut at redshift 8 passes every cross-volume test with both small-box meshes.

The [mass decomposition](qa/halo_box25.json) shows what happens to the high-mass contribution. At redshift 10 for the first PL seed, starting from PM256, the mass fraction above 3 × 10⁸ solar masses falls by 11.94%. Halos of 10⁹ solar masses or more account for 9.10 percentage points of this decrease. The same comparison for the second seed gives a 1.45% decrease, with a drop of 2.54 points in the high-mass interval partially offset by a gain of 1.09 points at lower mass. This sensitivity to realizations precludes a universal volume correction.

In the new long band the BT10/PL cross-bias ratio ranges from 0.694 to 0.727 above 3 × 10⁸ solar masses and from 0.869 to 0.887 above 10⁹ solar masses. Doubling the measurement cell width changes the long-band estimates and their ratios by less than 0.08%. No smaller box measures that band. These are counts of collisionless halos with a sharp cut. We retain the original radiation sources, light cones and likelihood weights.

## Comparisons

The [main plan](inputs/halo_box25_plan.json) contains four large boxes and eight matched-mass controls. Each row uses PL and BT10 (break 10 h/Mpc, short-scale slope 2.5) with the same two seeds. All runs start at redshift 149 with a spherical cutoff of 80 h/Mpc on the Gaussian field before second-order displacements. We measure groups at redshifts 10 and 8. A [follow-up](inputs/halo_box25_check.json) connects the force mesh to the earlier catalogs and checks the group finder on identical particle positions.

| Side (h⁻¹ Mpc) | Particles | Force mesh | PM spacing (h⁻¹ Mpc) | Purpose | Runs |
|---:|---:|---:|---:|---|---:|
| 25 | 750³ | 512³ | 0.048828 | Larger volume | 4 |
| 8 | 240³ | 256³ | 0.031250 | Finer spacing | 4 |
| 8 | 240³ | 128³ | 0.062500 | Coarser spacing | 4 |
| 8 | 240³ | 512³ | 0.015625 | Check both group finders | 4 |
| 8 | 384³ | 512³ | 0.015625 | Earlier particle sampling | 4 archived |

Each new run has 30 particles per h⁻¹ Mpc along an axis. The comoving softening is 0.001 h⁻¹ Mpc and each particle represents 4.670 × 10⁶ solar masses. We retain the original requirements of 64 particles at the mass cut and at least 20 groups per realization. The two cuts at 3 × 10⁸ and 10⁹ solar masses correspond to 64.25 and 214.15 particles. The primary 10⁸ solar mass cut of the earlier study would have only 21.42 particles, below even the 32-particle FoF recording limit. We exclude that cut from all new estimates. Matching the earlier 384³ sampling in a 25 h⁻¹ Mpc box would require 1200³ particles.

The solver requires a power of two for the particle mesh. Both 8-to-25 comparisons preserve particle mass and softening. The two small-box meshes bracket the large-box PM spacing. We give results for each and compare the two small boxes directly to diagnose sensitivity to force calculation. Neither comparison holds PM spacing exactly fixed. At side 8 we also compare 256³ to 512³ force meshes and, at fixed 512³, change the particle grid from 240³ to 384³. These checks cannot determine the effect of increasing the particle sampling at side 25.

## Modes and statistics

In each 8 h⁻¹ Mpc box we reuse the [earlier Gaussian coefficients](HALO_VOLUME.md). In each 25 h⁻¹ Mpc box we first transform a 640³ real Gaussian field with the seed incremented by 40. Every shared physical wavevector has the form 2π **j** h/Mpc for an integer triplet **j**, since 8 and 25 are coprime. We copy the unit-variance coefficient at index 8 **j** to index 25 **j** for each shared mode within the cutoff. The remaining modes are independent between volumes. The zero mode is removed. Both shapes use identical white noise within each seed and box. The volume enters the dimensional density normalization.

We count centers once per qualifying group and compute the cumulative bound mass from all its members. As in the earlier study, each test takes the largest absolute fractional change in PL, BT10 and their ratio over the two seeds. The tolerance is 10% for each statistic. We compare number densities in comoving Mpc⁻³ across volumes. The cell statistic regresses halo number overdensity on matter overdensity in 1 h⁻¹ Mpc cells.

For the halo–matter cross bias we assign particles and periodic FoF centers to the same 0.25 h⁻¹ Mpc grid and repeat the measurement at 0.5 h⁻¹ Mpc. We sum the previous 0.125 h⁻¹ Mpc counts to the same cell sizes when comparing to the earlier runs. A change above 10% in either shape or their ratio under this reassignment flags the measurement.

| Band (h/Mpc) | Signed modes at side 8 | Signed modes at side 25 |
|---|---:|---:|
| [2π/25, π/4) | 0 | 122 |
| [π/4, π/2) | 26 | 898 |
| [π/2, π) | 224 | 7196 |

There are no identical wavevectors in these bands across the two volumes. Cross-volume comparisons use the same band edges and different samples of modes. The first band is measured only at side 25. Conjugate modes count twice in the sums and provide one real cross product per pair. The two seeds probe sensitivity to realizations. They do not give a precision estimate of the ensemble mean or the limit at zero wavenumber.


## Small-box controls

Across the two mass cuts and redshifts, changing the force mesh from 128³ to 256³ shifts the count and mass statistics by up to 5.32% and clustering by up to 5.63%. The 256³ to 512³ changes reach 3.02% and 6.39%, respectively. At fixed 512³ mesh, increasing particle sampling from 240³ to 384³ changes the count and mass statistics by up to 8.69% and the cell slope and two full bands by up to 8.15%. The additional subset of 26 signed even harmonics in the upper band retained from the 4-to-8 study has a 10.03% change at redshift 10 above 10⁹ solar masses. This restricted comparison fails the tolerance and is included in the [supplement](qa/halo_box25_summary.md).

## Verification and reproduction

To limit peak GPU memory, the main experiment writes both snapshots, lets gravityCU release its force buffers and runs its periodic FoF library on each snapshot with 16 slabs. The linking length stays at 0.2 times the mean particle spacing. In the four 8 h⁻¹ Mpc controls at PM512, gravityCU also runs the original single-pass finder. We replace each group identifier with the smallest particle index in that group and use a distinct value for ungrouped particles. The hashes of these canonical membership arrays match for both finders on all eight snapshots, including all 13,824,000 particles per snapshot. This checks the implementation on those controls.

The [CPU audit](scripts/halo_box25_audit.py) checks the input, executable and group-finder hashes, particle masses, force softening, growth and particle accounting. It reconstructs initial displacement RMS independently in Fourier shells. For the large box this uses the original 4 h⁻¹ Mpc coefficients at indices 4 **j** directly and transforms the 640³ Gaussian draw in blocks. The tests also sum the new long-band cross power of a saved catalog directly. The [reports](qa/halo_box25.json) and [summary tables](qa/halo_box25_summary.md) are reproducible in the [paper environment](REPRODUCE.md) on CPU.

```sh
python paper/scripts/halo_box25_audit.py
python paper/scripts/halo_box25_table.py
python -m pytest -q paper/tests/test_halo_box25.py
```

For fresh simulations follow the [pilot build instructions](HALO_PILOT.md). The gravityCU executable and its library `grav_cuda_fof.so` must be in the same directory. Set a fresh absolute output path in `RAW`, the two GPU partitions in `P48` and `P24` and a site-specific Slurm account. The large cases each use two 48 GB GPUs. Allow at least 100 GB of temporary storage per large case. Run the final two commands with the paper dependencies and the raw directories accessible.

```sh
set -e
: "${RAW:?Set the output path}" "${P48:?Set the 48 GB partition}" "${P24:?Set the 24 GB partition}"
python paper/scripts/halo_box25_plan.py
sbatch --wait -p "$P48" --array=0-3 --mem=170G --cpus-per-task=16 --time=07:00:00 --gres=gpu:2 \
    paper/scripts/halo.sbatch "$RAW/box" --box25
sbatch --wait -p "$P24" --array=0-7%4 --mem=36G --time=01:00:00 --export=ALL,HALO_OFFSET=4 \
    paper/scripts/halo.sbatch "$RAW/box" --box25
sbatch --wait -p "$P24" --array=0-3 --mem=40G --time=01:00:00 \
    paper/scripts/halo.sbatch "$RAW/box" --box25-check
python paper/scripts/halo_box25_audit.py --freeze "$RAW/box"
python paper/scripts/halo_box25_table.py
```
