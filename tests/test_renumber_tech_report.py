"""scripts/renumber_tech_report.py: shifting hand-written table / figure / equation / section numbers
and the consistency check of the technical report source; scripts/md_to_pdf.py: the height limit
of square and portrait figures."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
rn = pytest.importorskip("renumber_tech_report")

SOURCE = os.path.join(ROOT, "docs", "tech_report", "brain_age_tech_report.src.md")

TEXT = r"""## 4. Models

### 4.4. Ensembles

Table 12 lists the runs and Tables 13 and 14 their scores; see also Tables 12 to 14.
Figure 6(b) and Figures 7 and 8 show them. Eq. (5) defines the mean, Eqs. (5)–(6) both.
Table 13.4 of the other document and the 13 cohorts are not ours. Section 4.4 has the details.

**Table 12.** Runs.

**Table 13.** Scores.

**Table 14.** Costs.

![**Figure 6.** One.](a.png)

![**Figure 7.** Two.](b.png)

![**Figure 8.** Three.](c.png)

$$ m = \tfrac{1}{K}\sum_k y_k \tag{5} $$

$$ e = \lvert m - a \rvert \tag{6} $$
"""


def test_parse_rules_single_range_and_dotted():
    assert rn.parse_rules(["12=13"]) == {"12": "13"}
    assert rn.parse_rules(["14-16=+2"]) == {"14": "16", "15": "17", "16": "18"}
    assert rn.parse_rules(["4.4-4.6=+1"]) == {"4.4": "4.5", "4.5": "4.6", "4.6": "4.7"}
    assert rn.parse_rules(["20-21=-3"]) == {"20": "17", "21": "18"}
    with pytest.raises(ValueError):
        rn.parse_rules(["12-14=20"])                       # a range needs a shift


def test_tables_shift_in_captions_lists_and_ranges():
    out, changes = rn.renumber(TEXT, "table", rn.parse_rules(["13-14=+1"]))
    assert "Table 12 lists the runs and Tables 14 and 15 their scores; see also Tables 12 to 15." in out
    assert "**Table 14.** Scores." in out and "**Table 15.** Costs." in out
    assert "**Table 12.** Runs." in out
    assert "Table 13.4 of the other document and the 13 cohorts" in out      # dotted number, bare count
    assert len(changes) == 5


def test_figures_keep_their_panel_letters():
    out, _ = rn.renumber(TEXT, "figure", rn.parse_rules(["6-8=+2"]))
    assert "Figure 8(b) and Figures 9 and 10 show them." in out
    assert "![**Figure 8.** One.]" in out and "![**Figure 10.** Three.]" in out


def test_equations_shift_in_references_and_tags():
    out, _ = rn.renumber(TEXT, "eq", rn.parse_rules(["5-6=+10"]))
    assert "Eq. (15) defines the mean, Eqs. (15)–(16) both." in out
    assert r"\tag{15}" in out and r"\tag{16}" in out and r"\tag{5}" not in out


def test_sections_shift_in_headings_and_references():
    out, _ = rn.renumber(TEXT, "section", rn.parse_rules(["4.4=4.5"]))
    assert "### 4.5. Ensembles" in out and "Section 4.5 has the details." in out
    assert "## 4. Models" in out
    assert "Table 13.4 of the other document" in out


def test_no_rule_changes_nothing():
    assert rn.renumber(TEXT, "table", {}) == (TEXT, [])
    assert rn.renumber(TEXT, "table", rn.parse_rules(["40=41"]))[0] == TEXT


CONSISTENT = r"""Table 1 lists the runs and Tables 2 and 3 their scores. Figure 1(a) and Figure 2 show them.
Eq. (1) defines the mean and Eq. (2) the error.

**Table 1.** Runs.

**Table 2.** Scores.

**Table 3.** Costs.

![**Figure 1.** One.](a.png)

![**Figure 2.** Two.](b.png)

$$ m = \tfrac{1}{K}\sum_k y_k \tag{1} $$

$$ e = \lvert m - a \rvert \tag{2} $$
"""


def test_check_accepts_a_consistent_text():
    assert rn.check(CONSISTENT) == []


def test_check_reports_gaps_missing_and_uncited_numbers():
    gap = CONSISTENT.replace("**Table 3.** Costs.", "**Table 4.** Costs.")
    assert any("table: defined numbers are not 1..3 in order: [1, 2, 4]" in p for p in rn.check(gap))
    order = CONSISTENT.replace("**Table 1.** Runs.", "**Table 2.** Runs.").replace("**Table 2.** Scores.", "**Table 1.** Scores.")
    assert any("table: defined numbers are not 1..3 in order: [2, 1, 3]" in p for p in rn.check(order))
    missing = CONSISTENT.replace("Eq. (1) defines", "Eq. (9) defines")
    problems = rn.check(missing)
    assert "eq: referenced but not defined: [9]" in problems and "eq: never cited: [1]" in problems
    uncited = CONSISTENT.replace(" and Figure 2 show", " shows")
    assert rn.check(uncited) == ["figure: never cited: [2]"]


def test_a_caption_does_not_cite_itself():
    assert rn.check("**Table 1.** Runs.\n") == ["table: never cited: [1]"]


def test_a_range_cites_every_number_in_it():
    assert rn.referenced("Tables 41 to 44 and Table 50", "table") == {41, 42, 43, 44, 50}
    assert rn.referenced("Eqs. (1)–(3), Eq. (7) or (8)", "eq") == {1, 2, 3, 7, 8}


def test_the_report_source_is_numbered_consistently():
    """Tables, figures and equations of the technical report: each numbered 1..n in order of
    appearance, each cited from the text, and no citation of a number that is not defined."""
    if not os.path.exists(SOURCE):
        pytest.skip("report source not in this checkout")
    with open(SOURCE, encoding="utf-8") as fh:
        assert rn.check(fh.read()) == []


def test_square_and_portrait_figures_get_the_tall_height_limit(tmp_path):
    pytest.importorskip("reportlab")
    pytest.importorskip("matplotlib")
    md_to_pdf = pytest.importorskip("md_to_pdf")
    from PIL import Image as PILImage
    from reportlab.lib.units import cm

    paths = {}
    for name, size in {"wide": (1600, 800), "square": (1000, 1000), "tall": (1000, 1400)}.items():
        paths[name] = str(tmp_path / f"{name}.png")
        PILImage.new("RGB", size, "white").save(paths[name])

    def height(conv, name):
        keep = conv.image("", paths[name], conv.max_image_height)[0]
        image = [f for f in keep._content if f.__class__.__name__ == "Image"][0]
        return image.drawHeight

    width = 17 * cm
    plain = md_to_pdf.Converter(str(tmp_path), width)                         # one limit for every figure
    tall = md_to_pdf.Converter(str(tmp_path), width, tall_image_height=19 * cm)
    assert height(plain, "tall") == pytest.approx(13.5 * cm)
    assert height(tall, "tall") == pytest.approx(19 * cm)
    assert height(tall, "square") == pytest.approx(17 * cm)                   # bound by the text width
    assert height(tall, "wide") == pytest.approx(8.5 * cm)                    # landscape: unchanged
    assert height(plain, "wide") == pytest.approx(8.5 * cm)
