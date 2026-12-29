"""The manuscript uses both custom macros and ordinary REVTeX floats."""
import json
import shutil

import pymupdf
import pytest

from products import PAPER
from qa_audit_merged import audit, audit_compiled, figures, pdf_stats


def test_mixed_tex_calls(tmp_path):
    tex = tmp_path / "paper.tex"
    tex.write_text(r"""
\newcommand{\figwide}[3]{\includegraphics[width=168mm]{#1}}
\begin{document}
% \figwide{unused.pdf}{ignored}{fig:old}
\figwide{a.pdf}{A 68\% band}{fig:a} % trailing comment
\begin{figure*}[!tp]
  \centering
  \includegraphics[width=144mm]{b.pdf}
  \caption{\textbf{Title.}
  A $k_{\rm Ny}$ test.}\label{fig:b}
\end{figure*}
\figcolumn{c.pdf}{Third}{fig:c}
\end{document}
""")
    items = figures(tex)
    assert [i["filename"] for i in items] == ["a.pdf", "b.pdf", "c.pdf"]
    assert items[0]["caption"] == r"A 68\% band"
    assert items[1]["label"] == "fig:b"
    assert items[1]["width"] == "144mm"
    assert items[1]["caption"].endswith(r"A $k_{\rm Ny}$ test.")


@pytest.mark.parametrize("extra", [
    r"\figwide{a.pdf}{Duplicate file}{fig:b}",
    r"\figwide{b.pdf}{Duplicate label}{fig:a}",
    r"\figcolumn{b.pdf}{Missing label}",
    r"\begin{figure*}\includegraphics[width=144mm]{b.pdf}\end{figure*}",
    r"\includegraphics[width=140mm]{orphan.pdf}",
])
def test_cannot_skip_bad_calls(tmp_path, extra):
    tex = tmp_path / "paper.tex"
    tex.write_text(r"\figwide{a.pdf}{First}{fig:a}" + "\n" + extra)
    with pytest.raises(ValueError, match="figure"):
        figures(tex)


def test_small_script_or_missing_text_fails(tmp_path):
    for size, error in [(4.83, "smaller than 7 pt"), (None, "No extractable text")]:
        path = tmp_path / f"test-{size}.pdf"
        with pymupdf.open() as doc:
            page = doc.new_page()
            if size is not None:
                page.insert_text((30, 30), "X", fontsize=10)
                page.insert_text((37, 33), "1", fontsize=size)
            doc.save(path)
        with pytest.raises(ValueError, match=error):
            pdf_stats(path)


def test_changed_layout_receipt_fails(tmp_path):
    items = json.loads((PAPER / "figures/figure_manifest.json").read_text())
    pdf = PAPER / "figures" / items[0]["filename"]
    (tmp_path / "figures").mkdir()
    (tmp_path / "qa").mkdir()
    shutil.copy(pdf, tmp_path / "figures")
    receipt = PAPER / "qa" / pdf.with_suffix(".pdf_audit.json").name
    bad = json.loads(receipt.read_text())
    bad["bbox"]["verdict"] = "FAIL"
    (tmp_path / "qa" / receipt.name).write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="Failed layout"):
        audit(tmp_path)


def test_print_scaling_can_fail_even_when_sources_pass(tmp_path):
    items = figures(PAPER / "manuscript_prd.tex")
    scaled = tmp_path / "scaled.pdf"
    with pymupdf.open(PAPER / "manuscript_prd.pdf") as doc:
        # Change placement only. The imported figure streams still match.
        page = next(page for page in doc if page.get_xobjects())
        stream = page.get_contents()[0]
        doc.update_stream(stream, b"0.8 0 0 0.8 0 0 cm\n" + doc.xref_stream(stream))
        doc.save(scaled)
    with pytest.raises(ValueError, match="smaller than 7 pt"):
        audit_compiled(scaled, PAPER, items)


def test_layout_checks_drawn_ticks_and_legend_handles():
    from style_prd import check_text_overlaps, plt

    fig, ax = plt.subplots()
    try:
        ax.set(xscale="log", xlim=(1, 100))
        ax.plot([1, 100], [0, 1], label="line")
        # LogLocator returns extra ticks outside both ends of the viewing range.
        assert check_text_overlaps(fig)["verdict"] == "PASS"
        ax.legend(loc="center left", bbox_to_anchor=(-0.2, 0.5), handlelength=6)
        report = check_text_overlaps(fig)
        assert any(c["text"] == "legend" for c in report["clippings"])
    finally:
        plt.close(fig)
