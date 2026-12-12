"""Render in a fresh directory. Only publish after every input and figure passes."""
import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import tempfile


def build():
    from products import ROOT, INPUTS, PAPER, OUTPUT, checked, write_json
    from qa_audit_merged import audit, pdf_stats
    import benchmark
    import power_projection
    import noise_plot

    source = json.loads((PAPER / "artifacts.json").read_text())
    checked(INPUTS, source["inputs"])
    checked(ROOT, source["repository"])
    for module in (
        "draw_fig2_fig3_unified",
        "draw_fig3_3tier_attribution",
        "draw_fig4_park_corner",
        "draw_atlas_figures",
        "draw_fig6_atlas_and_ps",
        "draw_merged_figures",
        "draw_fig8_supp_systematics",
    ):
        importlib.import_module(module).main()
    write_json(OUTPUT / "qa/template_separation.json", benchmark.report())
    power_projection.main()
    noise_plot.main()
    figure = OUTPUT / "figures" / power_projection.STEM
    pdf_stats(figure.with_suffix(".pdf"))
    for suffix in (".bbox_check.json", ".alignment.json"):
        if json.loads(figure.with_suffix(suffix).read_text())["verdict"] != "PASS":
            raise ValueError("Failed pilot layout")
    audit(OUTPUT, generate=True)
    audit(OUTPUT)
    for sidecar in (OUTPUT / "figures").iterdir():
        if (
            sidecar.suffix != ".pdf"
            and sidecar.name != "figure_manifest.json"
            and sidecar.name not in {power_projection.STEM + ".png", noise_plot.STEM + ".png"}
        ):
            sidecar.unlink()


def main():
    paper = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=os.getenv("PRD_INPUTS", paper / "inputs"))
    parser.add_argument("--out", type=Path, default=os.getenv("PRD_OUTPUT", paper))
    args = parser.parse_args()
    os.environ["PRD_INPUTS"] = str(args.inputs.resolve())
    with tempfile.TemporaryDirectory() as scratch:
        os.environ["PRD_OUTPUT"] = scratch
        build()
        for source in sorted(Path(scratch).glob("*/*")):
            dest = args.out / source.relative_to(scratch)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                with source.open("rb") as src:
                    shutil.copyfileobj(src, tmp)
            os.replace(tmp.name, dest)


if __name__ == "__main__":
    main()
