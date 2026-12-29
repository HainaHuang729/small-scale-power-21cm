# Constraining Small-Scale Matter Power with Early Galaxies, Reionization, and 21-cm Power Spectra

**Physical Review D Manuscript & 10D Emulation Codebase**  
Authors: Haina Huang ([ORCID 0009-0004-4765-0358](https://orcid.org/0009-0004-4765-0358)), Tsang Keung Chan ([ORCID 0000-0003-2544-054X](https://orcid.org/0000-0003-2544-054X))  
Department of Physics, The Chinese University of Hong Kong

The [manuscript](paper/manuscript_prd.pdf) studies galaxy counts, reionization and conditional 21-cm forecasts. HERA-272 denotes synthetic power spectra. The historical 10D mocks use a 27-point HST luminosity function and a separate optical depth centered on each injected history.

## Reproduce the paper

From the repository root, use Python 3.12 in a clean environment.

```sh
python -m pip install -r paper/requirements.txt
python paper/scripts/rebuild.py --out /tmp/prd
python paper/scripts/qa_audit_merged.py --out /tmp/prd
python paper/scripts/forecast.py --benchmark bt10
```

The default evaluator enforces the power-law limit. Use `--legacy-v4` to recover the original likelihood. The [follow-up protocol and results](paper/P0_PROTOCOL.md) distinguish numerical repeatability from physical calibration.

The [reproduction guide](paper/REPRODUCE.md) covers the release checksums, posterior diagnostics, matched pilot, native replays and limitations. See also the [offline emulator tests](emulator/TESTING.md).

The [six manuscript figures](paper/figures/figure_manifest.json) follow TeX order. The [audit](paper/qa/QA_REPORT.md) checks layout and a 7 pt minimum including subscripts and exponents. The offline build uses the numerical inputs in the checkout. Omit `--out /tmp/prd` to refresh the paper directory, then recompile the manuscript and run the compiled PDF check below.

### Additional analyses and historical reductions

- [Power projections](paper/figures/fig_power_spectrum_constraints_common.pdf) show the conditional runs and the separate observed-data pilot. The initial 512-particle repeats disagreed. The [new matched runs](paper/qa/p0_matched.json) pass the repeat checks for all six frozen mocks. See Appendix C and Table X for the revised intervals. [Native light cones and conditional noise trials](paper/NATIVE_NOISE.md) expose a failure for BT10 history 2 under both break priors. See Appendix D, Table XI and the [paired comparison](paper/figures/fig_native_noise.pdf).
- [Native history controls](paper/HISTORY_CHECKS.md) compare PL and BT10 after matching ionization and temperature histories. They also isolate the cold BT3 failure and test the optional `--consistent-chunks` correction. See Appendix E and Table XII.
- [Local BT3 calibration](paper/COLD_CHECKS.md) improves six of eight independent tests with only the X-ray parameters free. Shifting the escape fraction exposes a failure outside this plane. The [halo pilot](paper/HALO_PILOT.md) separates changes in particle sampling from changes in the initial spectrum cutoff. See Appendix F and Table XIII.
- [Larger boxes and halo clustering](paper/HALO_VOLUME.md) compare 4 and 8 h⁻¹ Mpc boxes with shared initial modes. The [full tables](paper/qa/halo_volume_summary.md) separate changes in number density, collapsed mass and clustering across six redshift and mass combinations. Table XIV summarizes the 10⁸ solar mass cut.
- The [25 h⁻¹ Mpc study](paper/HALO_BOX25.md) follows the massive halos that dominate the earlier change in collapsed mass. The [comparisons](paper/qa/halo_box25_summary.md) cover 3 × 10⁸ and 10⁹ solar masses and extend the bias measurement to 0.251 h/Mpc. The 10⁸ solar mass cut is unresolved at this particle mass.
- [Eight conditional chains](paper/qa/prd_horizon_8pt_10d_summary.json) include six passes and two failed mixing checks, RT (5, 0.5) and BT (20, 3.0). The [independent restarts](paper/qa/p0_horizons.json) pass with both the original and the projected likelihood. [Separate BT3 tail runs](paper/P0_PROTOCOL.md) remain sensitive to the surrogate. The odds compare slope intervals, with zero prior mass at exact PL.
- [Nuisance-refitted grid](paper/qa/profile_diagnostic.json) counts are 76, 76 and 60 relative to the PL row, or 21, 21 and 57 relative to each grid maximum. Neither count is a probability.

## Repository layout

- [`paper/`](paper/) contains the REVTeX source, bibliography, compiled manuscript, [versioned inputs](paper/artifacts.json), figure scripts and analysis receipts.
- [`emulator/`](emulator/): Merged 10D neural & multi-fidelity `21cmFAST` emulation package (`src/`, `scripts/`, `configs/`, `contracts/`, `tests/`, `tools/`, `docs/`, `pyproject.toml`), including `PSX-emu v1.0`, `psx_8seed_ft`, and frozen SHA-256 simulation contracts (`ps_xhi_fullbox_v1`, `N_THREADS=16`).
- [`atlas/`](atlas/): Merged 1D/2D parameter & MCMC explorers, precomputed JSON/CSV data tables (`web_data/`), plotting scripts, and test suite from `21cm-cosmic-dawn-atlas`.
- [`viewer-3d/`](viewer-3d/): Merged 3D WebGL volume viewer (`cavity.html`, `cavity-renderer.js`, `data.js`), unified 3D/2D/1D portal shell, manifests, and science export/validation scripts from `21cm-reionization-3d`.
- [`scripts/`](scripts/) & [`validation/`](validation/): UV-LF attribution grids (`a2`), stratified posterior direct-simulation validation receipts (`a3`), and MCMC validation summaries.

## Compile the manuscript

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error manuscript_prd.tex
bibtex manuscript_prd
pdflatex -interaction=nonstopmode -halt-on-error manuscript_prd.tex
pdflatex -interaction=nonstopmode -halt-on-error manuscript_prd.tex
python scripts/qa_audit_merged.py --manuscript manuscript_prd.pdf
```

## Related Repositories

- **Unified Physics, Emulator & Manuscript (this repo)**: https://github.com/HainaHuang729/small-scale-power-21cm
- **Archived Standalone 3D Portal (public GitHub Pages preserved)**: https://github.com/HainaHuang729/21cm-reionization-3d
- **Upstream GPU 21cmFAST Engine (3D export script issue tracked)**: https://github.com/HainaHuang729/21cmCU
- **Archived Standalone Atlas Repo (public Pages & data fallback for `21cm-reionization-3d`)**: https://github.com/HainaHuang729/21cm-cosmic-dawn-atlas
- **Archived Standalone Emulator Repo (legacy provenance)**: https://github.com/HainaHuang729/21cm-reionization-emulator
