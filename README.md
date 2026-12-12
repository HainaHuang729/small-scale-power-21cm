# Constraining Small-Scale Matter Power with Early Galaxies, Reionization, and 21-cm Power Spectra

**Physical Review D Manuscript & 10D Emulation Codebase**  
Authors: Haina Huang ([ORCID 0009-0004-4765-0358](https://orcid.org/0009-0004-4765-0358)), Tsang Keung Chan ([ORCID 0000-0003-2544-054X](https://orcid.org/0000-0003-2544-054X))  
Department of Physics, The Chinese University of Hong Kong

The [manuscript](paper/manuscript_prd.pdf) studies galaxy counts, reionization and conditional 21-cm forecasts. HERA-272 denotes synthetic power spectra. The historical 10D mocks use a 27-point HST luminosity function and a separate optical depth centered on each injected history.

## Reproduce the paper

From the repository root, use Python 3.12 in a clean environment.

```sh
python -m pip install -r paper/requirements.txt
python paper/scripts/rebuild.py
python paper/scripts/forecast.py --benchmark bt10
```

The [reproduction guide](paper/REPRODUCE.md) covers the release checksums, posterior diagnostics, matched pilot, native replays and limitations. See also the [offline emulator tests](emulator/TESTING.md).

- [All eight manuscript figures](paper/figures/figure_manifest.json) passed the [layout and PDF text checks](paper/qa/QA_REPORT.md). Filenames preserve their original numbers. The manifest follows TeX order.
- [Power projections](paper/figures/fig_power_spectrum_constraints_common.pdf) show the conditional runs and the separate observed-data pilot. Two repeats disagree even on PL controls. The pilot cannot establish a reliable incremental gain.
- [Eight conditional chains](paper/qa/prd_horizon_8pt_10d_summary.json) include six passes and two failed mixing checks, RT (5, 0.5) and BT (20, 3.0). No finite slope-interval factor can be estimated for BT3. The odds compare slope intervals, with zero prior mass at exact PL.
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
```

## Related Repositories

- **Unified Physics, Emulator & Manuscript (this repo)**: https://github.com/HainaHuang729/small-scale-power-21cm
- **Archived Standalone 3D Portal (public GitHub Pages preserved)**: https://github.com/HainaHuang729/21cm-reionization-3d
- **Upstream GPU 21cmFAST Engine (3D export script issue tracked)**: https://github.com/HainaHuang729/21cmCU
- **Archived Standalone Atlas Repo (public Pages & data fallback for `21cm-reionization-3d`)**: https://github.com/HainaHuang729/21cm-cosmic-dawn-atlas
- **Archived Standalone Emulator Repo (legacy provenance)**: https://github.com/HainaHuang729/21cm-reionization-emulator
