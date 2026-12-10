"""QA audit and provenance manifest generator for all 10 streamlined PRD figures."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

MANUSCRIPT_DIR = Path("/Users/amadeus/Documents/ChatGPT/论文/output/merged_ab_prd_manuscript")
FIG_DIR = MANUSCRIPT_DIR / "figures"
QA_DIR = MANUSCRIPT_DIR / "qa"
PDF_AUDIT_SCRIPT = Path("/Users/amadeus/.gemini/config/plugins/codex-skills/skills/nature-figure/scripts/audit_pdf_text.py")

FIG_SPECS = [
    ("fig1_emulation_validation", "Fig. 1", "A3 56-run posterior direct validation and 10D psx_8seed_ft 24-draw native closed-loop audit", True),
    ("fig2_lf", "Fig. 2", "Observed z=6-10 UV luminosity functions and benchmark BT fits (unified palette)", True),
    ("fig3_attribution", "Fig. 3", "10x10 (k_p, m_s) galaxy refitting vs fixed-galaxy attribution (unified palette)", True),
    ("fig4_park_corner", "Fig. 4", "Park+19-style 6D corner (UV LF -> +tau+xHI -> +HERA-272 PS) with UV LF, xHI, and z=10 PS quartet", True),
    ("fig5_atlas_5field_slices", "Fig. 5", "21cmFAST-beta 5-field 256x256 2D spatial slices (Matched PL vs BT10 vs BT10_4 at z=14.35 & z=8.17)", True),
    ("fig6_atlas_and_ps", "Fig. 6", "55-run global evolution, orthogonal trough plane, and k=0.24 Mpc^-1 21-cm PS redshift evolution", True),
    ("fig7_10d_kpms_and_pk", "Fig. 7", "Full 10D HERA-272 (k_p, m_s) dual-prior posteriors and reconstructed P_lin(k)/P_PL(k)", True),
    ("fig8_supp_systematics", "Fig. 8", "103-box CHPC systematics, resolution/volume convergence, k_max UV cutoff, and deep blind-spot horizon", True),
    ("fig9_10d_horizon_8pt", "Fig. 9", "Full 10D marginalized detection horizon across 8 benchmarks and k=30 h Mpc^-1 power reconstruction", True),
    ("fig10_3tier_attribution_10x10", "Fig. 10", "Three-tier 10x10 (k_p, m_s) attribution grids across UV LF (4D), +tau_e+x_HI (6D), and +HERA-272 (8D)", True),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True)
    pymupdf_available = importlib.util.find_spec("fitz") is not None

    manifest_items = []
    qa_lines = [
        "# Streamlined 10-Figure PRD Manuscript QA Report",
        "",
        f"- **PyMuPDF (`fitz`) installed locally**: `{pymupdf_available}`",
        "",
        "| Figure | PDF | New/Check BBox & Align | Text Overlaps | Page Clippings | PDF Min Font (pt) | PDF Status | Overall |",
        "|---|---|---|---|---|---|---|---|",
    ]
    all_pass = True

    for name, fnum, desc, has_new_checks in FIG_SPECS:
        pdf_path = FIG_DIR / f"{name}.pdf"
        if not pdf_path.exists():
            raise FileNotFoundError(f"Missing figure PDF: {pdf_path}")

        proc = subprocess.run(
            [sys.executable, str(PDF_AUDIT_SCRIPT), str(pdf_path), "--min-pt", "7.0", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        (QA_DIR / f"{name}.pdf_audit.json").write_text(proc.stdout)
        pdf_audit = json.loads(proc.stdout)
        min_pt = float(pdf_audit["minimum_found_pt"])
        below_cnt = int(pdf_audit["below_minimum_count"])
        pdf_status = "PASS" if (proc.returncode == 0 and below_cnt == 0 and min_pt >= 7.0) else "FAIL"

        if has_new_checks:
            align_data = json.loads((FIG_DIR / f"{name}.alignment.json").read_text())
            bbox_data = json.loads((FIG_DIR / f"{name}.bbox_check.json").read_text())
            align_v = align_data.get("verdict")
            ov = int(bbox_data.get("overlap_count", 1))
            cl = int(bbox_data.get("clipping_count", 1))
            check_ok = (align_v == "PASS" and bbox_data.get("verdict") == "PASS" and ov == 0 and cl == 0)
            align_str = f"PASS (`{align_v}`)" if check_ok else f"FAIL (`{align_v}`)"
        else:
            check_ok = True
            align_str = "Upstream audited"
            ov = 0
            cl = 0

        fig_pass = (pdf_status == "PASS") and check_ok
        if not fig_pass:
            all_pass = False

        qa_lines.append(
            f"| {fnum} | `{name}.pdf` | {align_str} | {ov} | {cl} | {min_pt:.2f} | {pdf_status} | **{'PASS' if fig_pass else 'FAIL'}** |"
        )
        item = {
            "figure_number": fnum,
            "name": name,
            "pdf": f"figures/{name}.pdf",
            "pdf_sha256": _sha256(pdf_path),
            "description": desc,
            "min_font_pt": min_pt,
            "pdf_audit_status": pdf_status,
            "qa_pass": fig_pass,
        }
        png_path = FIG_DIR / f"{name}.png"
        if png_path.exists():
            item["png"] = f"figures/{name}.png"
            item["png_sha256"] = _sha256(png_path)
        manifest_items.append(item)

    qa_lines.extend(["", f"**QA_OVERALL_PASS**: `{all_pass}`"])
    (QA_DIR / "QA_REPORT.md").write_text("\n".join(qa_lines) + "\n")
    (MANUSCRIPT_DIR / "figure_manifest.json").write_text(
        json.dumps({"qa_overall_pass": all_pass, "pymupdf_available": pymupdf_available, "figures": manifest_items}, indent=2) + "\n"
    )
    print(f"QA_OVERALL_PASS={all_pass} ({len(FIG_SPECS)} figures)")
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
