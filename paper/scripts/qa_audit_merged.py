"""Check actual manuscript call order, figure bytes, PDF text and layout receipts."""
import argparse
import json
from pathlib import Path
import re

import pymupdf

from products import PAPER, OUTPUT, sha, write_json


def figures(tex):
    """Read the manuscript's shorthand calls and explicit REVTeX floats in order."""
    body = tex.read_text().split(r"\begin{document}")[-1].split(r"\end{document}")[0]
    body = re.sub(r"(?<!\\)%[^\n]*", "", body)
    calls = []
    for match in re.finditer(
        r"\\fig(column|wide)\{([^{}]+\.pdf)\}\{(.+)\}\{([^{}]+)\}[ \t]*$"
        r"|\\begin\{(?P<env>figure\*?)\}([\s\S]*?)\\end\{(?P=env)\}",
        body, re.MULTILINE,
    ):
        width, filename, caption, label, env, block = match.groups()
        if env:
            graphic = re.fullmatch(
                r"\s*(?:\[[^]]*\])?\s*(?:\\centering\s*)?"
                r"\\includegraphics\[width=(\d+(?:\.\d+)?mm)\]\{([^{}]+\.pdf)\}\s*"
                r"\\caption\{(.+)\}\s*\\label\{([^{}]+)\}\s*", block, re.DOTALL,
            )
            if not graphic:
                raise ValueError(f"Malformed figure at offset {match.start()}")
            width, filename, caption, label = graphic.groups()
        if Path(filename).name != filename:
            raise ValueError(f"Expected a filename in figures/: {filename}")
        calls.append(dict(number=len(calls) + 1, width=width, filename=filename, label=label, caption=caption))
    if (
        not calls
        or len({c["filename"] for c in calls}) != len(calls)
        or len({c["label"] for c in calls}) != len(calls)
        or len(calls) != len(re.findall(r"\\(?:fig(?:column|wide)|includegraphics)\b", body))
        or len(calls) != len(re.findall(r"\\(?:fig(?:column|wide)\b|begin\{figure\*?\})", body))
    ):
        raise ValueError("Missing, duplicate or malformed figure call")
    return calls


def text_spans(page):
    return [
        s
        for b in page.get_text("dict")["blocks"]
        for line in b.get("lines", [])
        for s in line["spans"]
        if s["text"].strip()
    ]


def minimum_size(spans, location):
    if not spans:
        raise ValueError(f"No extractable text in {location}")
    pt = min(s["size"] for s in spans)
    if pt < 6.999:
        raise ValueError(f"Text smaller than 7 pt in {location} ({pt:.3f})")
    return pt


def pdf_stats(pdf):
    with pymupdf.open(pdf) as doc:
        if len(doc) != 1:
            raise ValueError(f"Expected one page in {pdf}")
        page = doc[0]
        spans = text_spans(page)
        pt = minimum_size(spans, pdf)
        return dict(
            sha256=sha(pdf),
            minimum_required_pt=7.0,
            minimum_found_pt=round(pt, 3),
            spans=len(spans),
            width_mm=round(page.rect.width * 25.4 / 72, 3),
        )


def audit_compiled(manuscript, root, items):
    """Check pdfLaTeX's embedded figures and the size after TeX scaling."""
    expected = {item["filename"] for item in items}
    found = set()
    with pymupdf.open(manuscript) as doc:
        for page in doc:
            fonts = set()
            names = []
            for xref, _, parent, _ in page.get_xobjects():
                if parent:  # Matplotlib's nested markers are not figures.
                    continue
                name = Path(doc.xref_get_key(xref, "PTEX.FileName")[1]).name
                if name not in expected:
                    continue
                with pymupdf.open(root / "figures" / name) as source:
                    if name in found or doc.xref_stream(xref) != source[0].read_contents():
                        raise ValueError(f"Duplicate or stale embedded figure: {name}")
                    fonts.update(s["font"] for s in text_spans(source[0]))
                names.append(name)
                found.add(name)
            if names:
                # STIX is used by the figures. REVTeX uses separate body and math fonts.
                printed = [s for s in text_spans(page) if s["font"] in fonts]
                location = f"page {page.number + 1} ({', '.join(names)})"
                pt = minimum_size(printed, location)
                print(f"{location}: {pt:.3f} pt minimum")
    if found != expected:
        raise ValueError(f"Missing embedded figures in {manuscript}: {sorted(expected - found)}")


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
        f"All {len(items)} manuscript PDFs passed the 7 pt minimum, including mathematical scripts.",
        "The checks cover extracted PDF text, Matplotlib bounding boxes and shared panel edges.",
        "The pilot projection and historical noise diagnostic are separate from the manuscript.",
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
    p.add_argument("--manuscript", type=Path, help="Also verify the compiled pdfLaTeX manuscript")
    args = p.parse_args()
    items = audit(args.out)
    if args.manuscript:
        audit_compiled(args.manuscript, args.out, items)
