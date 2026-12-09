"""Page breaks of captioned tables in scripts/md_to_pdf.py (CaptionedTable)."""
import importlib.util
import io
from pathlib import Path

import pytest

pytest.importorskip("reportlab")
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import Paragraph, SimpleDocTemplate, Table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location("md_to_pdf", ROOT / "scripts" / "md_to_pdf.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Recorder(SimpleDocTemplate):
    """Records the page on which the caption and each piece of the table are drawn."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.caption_page, self.table_pages = None, []

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and "Table 1." in flowable.getPlainText():
            self.caption_page = self.page
        elif isinstance(flowable, Table):
            self.table_pages.append(self.page)


def _layout(tmp_path, n_rows):
    mod = _module()
    mod._register_fonts()
    filler = " ".join(["Filler text of the page."] * 120)
    rows = "\n".join(f"| row {i} | value {i} |" for i in range(n_rows))
    md = (f"# Title\n\n{filler}\n\n**Table 1.** Caption of the table.\n\n"
          f"| name | value |\n|---|---|\n{rows}\n")
    doc = _Recorder(io.BytesIO(), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                    topMargin=1.8 * cm, bottomMargin=2 * cm)
    doc.build(mod.Converter(str(tmp_path), doc.width).convert(md))
    return doc.caption_page, doc.table_pages


def test_table_longer_than_a_page_starts_on_the_current_page(tmp_path):
    caption, pages = _layout(tmp_path, 80)
    assert caption == 1              # under the filler, not pushed to page 2
    assert pages[0] == 1 and len(pages) > 1   # split, the rest on the next pages


def test_short_table_still_moves_whole(tmp_path):
    caption, pages = _layout(tmp_path, 34)
    assert caption == 2 and pages == [2]   # caption and every row together on page 2
