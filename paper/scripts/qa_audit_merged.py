"""Check actual manuscript call order, figure bytes, PDF text and layout receipts."""
import argparse
import json
from pathlib import Path
import re

import pymupdf

from products import PAPER, OUTPUT, sha, write_json


def figures(tex):
    calls = re.findall(
        r"^\\fig(column|wide)\{([^{}]+\.pdf)\}\{(.+)\}\{([^{}]+)\}\s*$", tex.read_text(), re.MULTILINE
    )
    if (
        not calls
        or len({c[1] for c in calls}) != len(calls)
        or len(calls) != len(re.findall(r"^\\fig(?:column|wide)\{", tex.read_text(), re.MULTILINE))
    ):
        raise ValueError("Missing, duplicate or malformed figure call")
    return [
        dict(number=i, width=w, filename=f, label=label, caption=caption)
        for i, (w, f, caption, label) in enumerate(calls, 1)
    ]


def pdf_stats(pdf):
    with pymupdf.open(pdf) as doc:
        if len(doc) != 1:
            raise ValueError(f"Expected one page in {pdf}")
        page = doc[0]
        spans = [
            s
            for b in page.get_text("dict")["blocks"]
            for line in b.get("lines", [])
            for s in line["spans"]
            if s["text"].strip()
        ]
        pt = min(s["size"] for s in spans)
        if pt < 6.999:
            raise ValueError(f"Text smaller than 7 pt in {pdf} ({pt:.3f})")
        return dict(
            sha256=sha(pdf),
            minimum_required_pt=7.0,
            minimum_found_pt=round(pt, 3),
            spans=len(spans),
            width_mm=round(page.rect.width * 25.4 / 72, 3),
        )


def audit(root, *, generate=False):
    fig, qa = root / "figures", root / "qa"
    items = figures(PAPER / "manuscript_prd.tex")
    lines = [
        "# Figure checks in manuscript order",
        "",
        "| No. | File | Min. text (pt) | Layout |",
        "|---:|---|---:|---|",
    ]
    for item in items:
        pdf = fig / item["filename"]
        stats = pdf_stats(pdf)
        receipt = qa / (pdf.stem + ".pdf_audit.json")
        if generate:
            stats.update(
                bbox=json.loads(pdf.with_suffix(".bbox_check.json").read_text()),
                alignment=json.loads(pdf.with_suffix(".alignment.json").read_text()),
            )
        else:
            old = json.loads(receipt.read_text())
            stats.update(bbox=old["bbox"], alignment=old["alignment"])
            if stats != old:
                raise ValueError(f"Stale PDF audit for {pdf.name}")
        if stats["bbox"]["verdict"] != "PASS" or stats["alignment"]["verdict"] != "PASS":
            raise ValueError(f"Failed layout for {pdf.name}")
        if generate:
            write_json(receipt, stats)
        item.update(sha256=stats["sha256"], receipt_sha256=sha(receipt))
        lines.append(f"| {item['number']} | {pdf.name} | {stats['minimum_found_pt']:.2f} | PASS |")
    manifest = fig / "figure_manifest.json"
    report = qa / "QA_REPORT.md"
    lines += [
        "",
        f"All {len(items)} manuscript PDFs passed. Source filenames retain legacy numbering.",
        "The checks cover extracted PDF text, Matplotlib bounding boxes and shared panel edges.",
        "The separate pilot projection is excluded from manuscript numbering.",
        "",
    ]
    if generate:
        write_json(manifest, items)
        report.write_text("\n".join(lines))
    elif json.loads(manifest.read_text()) != items or report.read_text() != "\n".join(lines):
        raise ValueError("Stale manuscript figure manifest or report")
    print(f"{len(items)} figure checks passed")
    return items


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUTPUT)
    audit(p.parse_args().out)
