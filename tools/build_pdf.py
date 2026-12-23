"""Build the report with python tools/build_pdf.py.

Install once with python -m pip install pypandoc_binary typst
"""

import json
import re
from pathlib import Path

import pypandoc
import typst

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Report_Group_H" / "main.md"
OUTPUT = SOURCE.with_name("report.pdf")

STYLE = r"""
#set page(paper: "us-letter", columns: 2, margin: (x: 0.75in, top: 57pt, bottom: 100pt))
#set columns(gutter: 24pt)
#set text(size: 9pt)
#set par(justify: true, leading: 0.56em, spacing: 0.56em, first-line-indent: 1em)
#set heading(numbering: "1.1\u{2002}")
#show <abstract>: set heading(numbering: none)
#show heading: set text(size: 11pt, hyphenate: false)
#show heading.where(level: 1): set block(above: 20pt, below: 7pt)
#show heading.where(level: 2): set block(above: 11pt, below: 7pt)
#show heading.where(level: 3): it => context [
  #block(height: 0pt, above: 10pt, below: 0pt, sticky: true)[]
  #text(9pt, weight: "regular", style: "italic")[#counter(heading).display() #it.body.]
]
#show math.equation.where(block: true): set block(spacing: 8pt)
#show math.equation.where(block: true): set text(size: 8pt)
#show raw: set text(size: 7pt)

#show figure.where(kind: table): set figure(scope: "parent")
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.caption: set text(size: 8.5pt, weight: "bold")
#set table(stroke: none, inset: (x: 6pt, y: 3.25pt))
#show table: it => block(stroke: (top: 0.7pt, bottom: 0.7pt), it)
#set figure(placement: auto, gap: 5pt)
#show figure: set block(spacing: 10pt)
#set image(width: 100%)
#set ref(supplement: none)

#let (title, authors, university, location) = json(bytes(sys.inputs.header))
#set document(title: title, author: authors.map(a => a.first()))
#place(top + center, float: true, scope: "parent", clearance: 13pt)[
  #set align(center)
  #set par(first-line-indent: 0pt, justify: false)
  #text(17pt, weight: "bold", title)
  #v(6pt)
  #set text(size: 9.5pt)
  #grid(columns: (49%, 49%), row-gutter: 16pt,
    ..authors.map(((name, email)) => [
      #text(12pt, name) \ #university \ #location \ #link("mailto:" + email)
    ]))
]
"""


def main():
    title, byline, affiliation, markdown = SOURCE.read_text(encoding="utf-8").split("\n\n", 3)
    authors = re.findall(r"\*\*(.+?)\*\* \(<(.+?)>\)", byline)
    header = [title.removeprefix("# "), authors, *affiliation.strip("*").split(", ", 1)]

    # Print adjacent duplicate headings and draft placeholders only once.
    markdown = re.sub(r"(?m)^(# .+|\*\\\[TODO:.+)\n\n\1$", r"\1", markdown)

    # Unwrap the wide tables so Typst can place them across both columns.
    markdown = re.sub(r"(?ms)^::: table\*\n(.+?)\n:::$", r"\1", markdown)
    captions = {
        "Category": "Retrieval models and evaluation metrics.",
        "Model": "Retrieval performance at $k=10$. {#tab:rq1_k10}",
    }
    for column, caption in captions.items():
        label = f"\n  **{column}**"
        markdown = markdown.replace(label, f"\n: {caption}\n{label}", 1)

    # Pandoc needs its HTML reader for the embedded figures and their captions.
    parts = re.split(r"(<figure\b.*?</figure>)", markdown, flags=re.DOTALL)
    body = "\n".join(
        pypandoc.convert_text(
            part, "typst", format="html" if part.startswith("<figure") else "markdown"
        )
        for part in parts if part.strip()
    )
    pdf = typst.compile(
        (STYLE + body).encode(), root=str(SOURCE.parent), sys_inputs={"header": json.dumps(header)}
    )
    OUTPUT.write_bytes(pdf)
    print(OUTPUT)


if __name__ == "__main__":
    main()
