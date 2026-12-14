# Massive halos in the 25 h⁻¹ Mpc runs

All four large boxes have 750³ particles and an initial cutoff of 80 h/Mpc. The first table gives the PL count and BT10/PL ratios for count, collapsed mass fraction and halo–matter cross bias over [2π/25, π/4) h/Mpc. The last column is the maximum absolute percentage change in this bias for PL, BT10 or their ratio when the measurement cells double in width.

| z | Mass (M☉) | Seed | PL halos | Count ratio | Mass ratio | Long bias ratio | Mesh (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 3e+08 | 2026121341 | 30857 | 4.969 | 3.523 | 0.694 | 0.03 |
| 10 | 3e+08 | 2026121342 | 30408 | 5.075 | 3.698 | 0.701 | 0.03 |
| 10 | 1e+09 | 2026121341 | 5404 | 2.446 | 1.915 | 0.869 | 0.05 |
| 10 | 1e+09 | 2026121342 | 5156 | 2.500 | 2.006 | 0.883 | 0.05 |
| 8 | 3e+08 | 2026121341 | 69656 | 3.704 | 2.517 | 0.722 | 0.08 |
| 8 | 3e+08 | 2026121342 | 70371 | 3.692 | 2.568 | 0.727 | 0.06 |
| 8 | 1e+09 | 2026121341 | 15095 | 2.123 | 1.627 | 0.885 | 0.02 |
| 8 | 1e+09 | 2026121342 | 14915 | 2.161 | 1.670 | 0.887 | 0.07 |

## Sensitivity to box size by tracer

Entries give the maximum absolute percentage change from 8 to 25 h⁻¹ Mpc across both small-box mesh choices, both seeds, both redshifts and both mass cuts. The ratio is formed within each box before calculating its change. The new long band has no comparison.

| Statistic | Count density | Mass fraction | Cell slope | Low k | Mid k |
|---|---:|---:|---:|---:|---:|
| PL | 6.02 | **19.36** | 7.50 | **28.90** | 7.37 |
| BT10 | 4.82 | **11.87** | 6.39 | **19.84** | 4.83 |
| BT10/PL | 4.10 | 9.29 | 4.30 | 8.92 | 6.31 |

## Individual comparisons

The tables below give maximum absolute percentage changes over PL, BT10, their ratio and both seeds. Bold entries exceed 10% before rounding. A dagger flags a failed assignment-mesh check. The 8 h⁻¹ Mpc controls change the long-range force mesh (PM) at 240³ particles, then particle sampling at PM512. The last column uses the 26 signed even harmonics of the mid band in the 8 h⁻¹ Mpc controls. No identical wavevector lies in either band across the two volumes. See the [methods](../HALO_BOX25.md) and [numerical report](halo_box25.json).

### z = 10, minimum mass 3e+08 solar masses

| Side (h⁻¹ Mpc) and change | Count density | Mass fraction | Cell slope | Low k | Mid k | Even subset |
|---|---:|---:|---:|---:|---:|---:|
| 8 → 25, PM256 start | 3.5 | **11.9** | 4.4 | **14.4** | 1.1 | – |
| 8 → 25, PM128 start | 4.4 | **12.1** | 5.1 | **14.6** | 4.0 | – |
| 8, PM128 → PM256 | 1.7 | 0.7 | 2.0 | 1.0 | 3.8 | 4.0 |
| 8, PM256 → PM512 | 2.2 | 0.8 | 2.4 | 2.5 | 2.9 | 2.0 |
| 8, 240³ → 384³ particles | 4.2 | 4.4 | 4.2 | 3.6 | 5.5 | 4.7 |

### z = 10, minimum mass 1e+09 solar masses

| Side (h⁻¹ Mpc) and change | Count density | Mass fraction | Cell slope | Low k | Mid k | Even subset |
|---|---:|---:|---:|---:|---:|---:|
| 8 → 25, PM256 start | 3.5 | **16.9** | 6.6 | **28.9** | 7.4 | – |
| 8 → 25, PM128 start | 5.8 | **19.4** | 7.2 | **25.0** | 5.9 | – |
| 8, PM128 → PM256 | 5.3 | 3.0 | 2.4 | 4.6 | 5.6 | 5.0 |
| 8, PM256 → PM512 | 3.0 | 2.8 | 4.3 | 3.1 | 6.4 | 4.3 |
| 8, 240³ → 384³ particles | 8.7 | 6.8 | 3.9 | 3.5 | 8.1 | **10.0** |

### z = 8, minimum mass 3e+08 solar masses

| Side (h⁻¹ Mpc) and change | Count density | Mass fraction | Cell slope | Low k | Mid k | Even subset |
|---|---:|---:|---:|---:|---:|---:|
| 8 → 25, PM256 start | 5.2 | 8.4 | 4.2 | 3.5 | 4.0 | – |
| 8 → 25, PM128 start | 6.0 | 8.5 | 5.0 | 3.0 | 4.5 | – |
| 8, PM128 → PM256 | 0.8 | 0.4 | 0.8 | 0.6 | 1.5 | 2.0 |
| 8, PM256 → PM512 | 1.4 | 0.7 | 0.5 | 0.5 | 1.1 | 5.6 |
| 8, 240³ → 384³ particles | 5.5 | 4.6 | 1.6 | 2.9 | 2.3 | 7.5 |

### z = 8, minimum mass 1e+09 solar masses

| Side (h⁻¹ Mpc) and change | Count density | Mass fraction | Cell slope | Low k | Mid k | Even subset |
|---|---:|---:|---:|---:|---:|---:|
| 8 → 25, PM256 start | 5.8 | **12.9** | 4.4 | 9.6 | 5.9 | – |
| 8 → 25, PM128 start | 4.7 | **12.2** | 7.5 | **12.5** | 3.6 | – |
| 8, PM128 → PM256 | 2.2 | 0.9 | 3.8 | 2.6 | 3.1 | 4.3 |
| 8, PM256 → PM512 | 2.8 | 1.1 | 2.8 | 1.8 | 4.5 | 4.6 |
| 8, 240³ → 384³ particles | 3.7 | 3.3 | 2.2 | 1.2 | 4.3 | 3.3 |
