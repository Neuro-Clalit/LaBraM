#!/usr/bin/env python
"""Renumber the tables, figures, equations and subsections of the technical report source.

``docs/tech_report/brain_age_tech_report.src.md`` numbers its tables, figures and equations by
hand, in one sequence each. Inserting or removing one in the middle shifts every later number and
every reference to it. This script applies such a shift to captions, ``\\tag{n}`` and references
alike, so new content can then be written with its final numbers.

A rule is ``OLD=NEW`` or ``FIRST-LAST=+K`` (also ``-K``); numbers without a rule stay. Subsection
rules use the dotted number (``4.4-4.8=+1`` shifts the last part). Examples::

    # a new table 12, two new tables before 13 and one before 36; two new figures before 10
    python scripts/renumber_tech_report.py --table 12=13 13=15 14-35=+2 36-50=+3 --figure 10-24=+2

    # eight new equations after (11), (37) moved to follow (12); a new subsection 4.4
    python scripts/renumber_tech_report.py --eq 12=20 13-36=+9 37=21 38-41=+8 --section 4.4-4.8=+1

What counts as a reference: ``Table 13``, ``Tables 13 and 31``, ``Tables 41 to 47``,
``Figure 7(e)``, ``Figures 8 and 9``, ``Eq. (5)``, ``Eqs. (1)–(4)``, ``Eq. (31) or (32)``,
``Section 4.5``, ``Sections 4.1 to 4.5``, and the captions ``**Table 13.**`` / ``![**Figure 6.**``,
``\\tag{12}`` and ``### 4.4. Title``. A dotted table or figure number (``Table 13.4``, a reference
into another document) is left alone. ``--dry-run`` lists every change with its context; check the
lists that continue over "and" / "or", where the second number could be a count.
"""
import argparse
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SRC = os.path.join(HERE, "..", "docs", "tech_report", "brain_age_tech_report.src.md")

SEP = re.compile(r"\s*(?:,\s*and\s+|,\s*|\s+and\s+|\s+to\s+|\s+or\s+|–|-)")
PANELS = re.compile(r"\([a-z]\)(?:(?:,\s*|\s+and\s+|\s+to\s+|–)\([a-z]\))*")
KINDS = {
    # head of a reference, one item (group 1 = the number), whether panel letters may follow an item
    "table": (re.compile(r"\bTables?\s+"), re.compile(r"(\d+)(?!\d|\.\d)"), False),
    "figure": (re.compile(r"\bFigures?\s+"), re.compile(r"(\d+)(?!\d|\.\d)"), True),
    "eq": (re.compile(r"\bEqs?\.\s*"), re.compile(r"\((\d+)\)"), False),
    "section": (re.compile(r"\bSections?\s+"), re.compile(r"(\d+(?:\.\d+)?)(?!\d)"), False),
}


def parse_rules(specs):
    """``["12=13", "14-35=+2", "4.4-4.8=+1"]`` -> {old: new} with numbers as strings."""
    out = {}
    for spec in specs or []:
        left, right = spec.split("=")
        first, _, last = left.partition("-")
        last = last or first
        prefix, _, a = first.rpartition(".")
        b = last.rpartition(".")[2]
        dot = prefix + "." if prefix else ""
        for n in range(int(a), int(b) + 1):
            new = n + int(right) if right[0] in "+-" else int(right.rpartition(".")[2])
            if right[0] not in "+-" and a != b:
                raise ValueError(f"{spec}: a range needs a shift (+K or -K)")
            out[f"{dot}{n}"] = f"{dot}{new}"
    return out


RANGE = ("to", "–", "-")
CAPTION = {"table": r"(?m)^\*\*Table \d+\.\*\*", "figure": r"(?m)^!\[\*\*Figure \d+\.\*\*"}


def items(text, kind):
    """Every number of one kind that the text refers to, in order, as ``(match, separator)``:
    group 1 of the match is the number, and the separator is the word or dash between it and the
    number before it in the same list (None for the first number after "Table", "Eq." ...)."""
    head, item, panels = KINDS[kind]
    pos = 0
    for h in head.finditer(text):
        if h.start() < pos:                         # inside a list that was already read
            continue
        m, sep = item.match(text, h.end()), None
        while m:
            yield m, sep
            pos = end = m.end()
            if panels:
                p = PANELS.match(text, end)
                end = p.end() if p else end
            s = SEP.match(text, end)
            sep = s.group(0).strip(" ,") if s else None
            m = item.match(text, s.end()) if s else None


def renumber(text, kind, rules):
    """``text`` with the numbers of one kind replaced by ``rules``; also the list of changes
    ``(old, new, context)`` for a dry run."""
    if not rules:
        return text, []
    out, changes, pos = [], [], 0
    for m, _ in items(text, kind):
        old = m.group(1)
        new = rules.get(old, old)
        out.append(text[pos:m.start(1)] + new)
        pos = m.end(1)
        if new != old:
            start = text.rfind("\n", 0, m.start()) + 1
            stop = text.find("\n", m.end())
            line = text[start:stop if stop >= 0 else len(text)]
            at = m.start() - start
            changes.append((old, new, line[max(at - 40, 0):at + 30]))
    out.append(text[pos:])
    text = "".join(out)
    if kind == "eq":
        def tag(m):
            new = rules.get(m.group(1), m.group(1))
            if new != m.group(1):
                changes.append((m.group(1), new, m.group(0)))
            return f"\\tag{{{new}}}"
        text = re.sub(r"\\tag\{(\d+)\}", tag, text)
    if kind == "section":
        def heading(m):
            new = rules.get(m.group(2), m.group(2))
            if new != m.group(2):
                changes.append((m.group(2), new, m.group(0)))
            return f"{m.group(1)}{new}."
        text = re.sub(r"(?m)^(#{2,4} )(\d+(?:\.\d+)?)\.", heading, text)
    return text, changes


def defined(text):
    """The numbers the source defines, in order of appearance: table and figure captions, tags."""
    return {"table": [int(n) for n in re.findall(r"(?m)^\*\*Table (\d+)\.\*\*", text)],
            "figure": [int(n) for n in re.findall(r"(?m)^!\[\*\*Figure (\d+)\.\*\*", text)],
            "eq": [int(n) for n in re.findall(r"\\tag\{(\d+)\}", text)]}


def referenced(text, kind):
    """The numbers of one kind that the text cites outside the captions; a range ("Tables 41 to
    47", "Eqs. (1)–(4)") counts for every number in it."""
    if kind in CAPTION:
        text = re.sub(CAPTION[kind], "", text)
    found, last = set(), None
    for m, sep in items(text, kind):
        n = int(m.group(1))
        if sep in RANGE and last is not None:
            found.update(range(last, n))
        found.add(n)
        last = n
    return found


def check(text):
    """Problems of the numbering: a sequence that is not 1..n in order, a reference to a number
    that is not defined, a defined number that the text never cites."""
    problems = []
    for kind, nums in defined(text).items():
        cited = referenced(text, kind)
        if nums != list(range(1, len(nums) + 1)):
            problems.append(f"{kind}: defined numbers are not 1..{len(nums)} in order: {nums}")
        if cited - set(nums):
            problems.append(f"{kind}: referenced but not defined: {sorted(cited - set(nums))}")
        if set(nums) - cited:
            problems.append(f"{kind}: never cited: {sorted(set(nums) - cited)}")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", default=DEFAULT_SRC)
    for kind in KINDS:
        ap.add_argument(f"--{kind}", nargs="*", default=[], metavar="RULE")
    ap.add_argument("--dry-run", action="store_true", help="list the changes, write nothing")
    ap.add_argument("--check", action="store_true", help="only check that the numbering is consistent")
    args = ap.parse_args()
    text = open(args.src, encoding="utf-8").read()
    if args.check:
        problems = check(text)
        print("\n".join(problems) if problems else "numbering consistent")
        raise SystemExit(1 if problems else 0)
    for kind in KINDS:
        text, changes = renumber(text, kind, parse_rules(getattr(args, kind)))
        print(f"{kind}: {len(changes)} numbers changed")
        if args.dry_run:
            for old, new, ctx in changes:
                print(f"  {old:>5} -> {new:<5} {ctx}")
    if not args.dry_run:
        with open(args.src, "w", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
