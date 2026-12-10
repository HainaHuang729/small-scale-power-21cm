# Constraining Small-Scale Matter Power with Early Galaxies, Reionization, and 21-cm Power Spectra

**Physical Review D Manuscript & 10D Emulation Codebase**  
Authors: Haina Huang ([ORCID 0009-0004-4765-0358](https://orcid.org/0009-0004-4765-0358)), Tsang Keung Chan ([ORCID 0000-0003-2544-054X](https://orcid.org/0000-0003-2544-054X))  
Department of Physics, The Chinese University of Hong Kong

This repository (`small-scale-power-21cm`) unifies the entire codebase and interactive portals of our project: the physical inference analysis (`early-galaxies-reionization-bt`), the 10D neural emulation package (`21cm-reionization-emulator`, archived), the 1D/2D parameter & MCMC atlas (`21cm-cosmic-dawn-atlas`, archived), and the 3D/2D/1D WebGL volume portal (`21cm-reionization-3d`, archived). It accompanies our 18-page REVTeX4-2 (`aps,prd`) manuscript combining HST/JWST UV luminosity functions, global reionization bounds, a 55-run high-resolution ($768^3/256^3$) five-field cosmic-dawn atlas, an eight-benchmark normalized 10D HERA-272 Bayesian forecast suite, and a unified three-tier $10\times 10$ attribution comparison across $k_p \in [1, 30]\,h\,\mathrm{Mpc}^{-1}$ and $m_s \in [0.5, 4.0]$.

## Repository Layout

- [`paper/`](paper/):
  - `manuscript_prd.tex`, `manuscript_prd.bib`, `manuscript_prd.pdf`: Compiled 18-page REVTeX4-2 manuscript (6 main-text figures + 4 Appendix A/B validation, systematics, 8-point 10D horizon, and 3-tier $10\times 10$ attribution figures).
  - [`figures/`](paper/figures/): All 10 publication-audited vector PDF figures (`fig1_emulation_validation.pdf`–`fig10_3tier_attribution_10x10.pdf`, `>=7.0 pt` minimum typography) and [`figure_manifest.json`](paper/figures/figure_manifest.json).
  - `scripts/` & `qa/`: Reproducible figure-generation scripts, QA audit suite (`10/10 PASS`), systematics benchmark reports, eight-benchmark normalized 10D posterior summary JSONs, and the three-tier $10\times 10$ attribution dataset (`prd_3tier_attribution_10x10.{json,csv}`).
- [`emulator/`](emulator/): Merged 10D neural & multi-fidelity `21cmFAST` emulation package (`src/`, `scripts/`, `configs/`, `contracts/`, `tests/`, `tools/`, `docs/`, `pyproject.toml`), including `PSX-emu v1.0`, `psx_8seed_ft`, and frozen SHA-256 simulation contracts (`ps_xhi_fullbox_v1`, `N_THREADS=16`).
- [`atlas/`](atlas/): Merged 1D/2D parameter & MCMC explorers, precomputed JSON/CSV data tables (`web_data/`), plotting scripts, and test suite from `21cm-cosmic-dawn-atlas`.
- [`viewer-3d/`](viewer-3d/): Merged 3D WebGL volume viewer (`cavity.html`, `cavity-renderer.js`, `data.js`), unified 3D/2D/1D portal shell, manifests, and science export/validation scripts from `21cm-reionization-3d`.
- [`scripts/`](scripts/) & [`validation/`](validation/): UV-LF attribution grids (`a2`), stratified posterior direct-simulation validation receipts (`a3`), and MCMC validation summaries.

## Build Instructions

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
