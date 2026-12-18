"""Split a 10-K HTML document into its Items (1, 1A, 7, ...), skipping the table of contents.

A filing that does not use Item headings comes back as one section with item ""."""
import re
import warnings
from dataclasses import dataclass

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)  # 10-Ks are iXBRL (XHTML); HTML parsing is intended

# "Item 1A. Risk Factors", "ITEM 7:", "ITEMS 1 AND 2. BUSINESS AND PROPERTIES" (first number wins)
HEADING = re.compile(r"^items?\s+(\d{1,2}[a-c]?)(?:\s*(?:and|&|,)\s*\d{1,2}[a-c]?)*\b\s*[.:\-–—]?\s*(.*)$",
                     re.IGNORECASE)
# Line breaks only at block elements: inline tags (span, a, ix:nonfraction) stay inside their sentence.
BLOCKS = ["p", "div", "tr", "td", "th", "li", "br", "h1", "h2", "h3", "h4", "h5", "h6", "table", "section",
          "ul", "ol", "pre", "blockquote", "title"]
MAX_HEADING_LEN = 200  # real headings are short lines; longer lines are sentences mentioning an Item

MAX_CELL_LEN = 300  # longer "cells" are prose laid out in columns, not data
BULLETS = {"•", "●", "▪", "◦", "■", "–", "-", "*", "o"}


@dataclass(frozen=True)
class Section:
    item: str
    title: str
    text: str


def _table_row(tr) -> str | None:
    """A data row as one line, "Japan | $30,908 | 8%", so a number keeps its label. None: leave the row as it is."""
    if tr.find("table"):
        return None
    cells = [c for c in (" ".join(td.get_text().split()) for td in tr.find_all(["td", "th"])) if c]
    if len(cells) < 2 or max(map(len, cells)) > MAX_CELL_LEN or HEADING.match(cells[0]):
        return None
    if cells[0] in BULLETS:
        return " ".join(cells)
    row = " | ".join(cells)
    return re.sub(r" \| (?=[)%])", "", re.sub(r"(?<=[$€£(]) \| ", "", row))  # "$", "%" and ")" have cells of their own


def _lines(html: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "ix:header"]):
        tag.decompose()
    for tag in soup.find_all(BLOCKS):
        tag.insert_before("\n")
        tag.insert_after("\n")
    for tr in soup.find_all("tr"):
        if (row := _table_row(tr)) is not None:
            tr.string = f"\n{row}\n"
    text = soup.get_text().replace("\xa0", " ")
    return [ln for ln in (" ".join(raw.split()) for raw in text.splitlines()) if ln]


def _is_title(rest: str) -> bool:
    """Headings carry a capitalized title or none; 'Item 7 of this report...' is a sentence."""
    return not rest or not rest[0].islower()


def split_items(html: str) -> list[Section]:
    lines = _lines(html)
    heads = [(i, m) for i, ln in enumerate(lines)
             if len(ln) <= MAX_HEADING_LEN and (m := HEADING.match(ln)) and _is_title(m.group(2))]
    # Runs: consecutive headings of the same Item are one section (page headers repeat "Item 1A" on every page).
    runs: list[list] = []  # [start_line, item, titles, body_lines]
    for n, (i, m) in enumerate(heads):
        end = heads[n + 1][0] if n + 1 < len(heads) else len(lines)
        item, rest, body = m.group(1).upper(), m.group(2).strip(), lines[i + 1:end]
        if runs and runs[-1][1] == item:
            runs[-1][2].append(rest)
            runs[-1][3] += body
        else:
            runs.append([i, item, [rest], list(body)])
    # Each Item appears in the TOC and again in the body; the body run is the longest.
    best: dict[str, tuple[int, str, str]] = {}
    for start, item, titles, body in runs:
        title = next((t for t in titles if t), "")
        if not title and body:
            title, body = body[0], body[1:]
        text = "\n".join(body)
        if item not in best or len(text) > len(best[item][2]):
            best[item] = (start, title, text)
    sections = [Section(item, title, text)
                for item, (start, title, text) in sorted(best.items(), key=lambda kv: kv[1][0])]
    front = "\n".join(lines[:heads[0][0]] if heads else lines)
    if len(front) > sum(map(len, lines)) / 2:  # no Item headings, or only an index at the end: keep the text unlabelled
        sections.insert(0, Section("", "", front))
    return sections
