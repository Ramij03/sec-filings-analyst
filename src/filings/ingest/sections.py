"""Split a 10-K HTML document into its Items (1, 1A, 7, ...), skipping the table of contents."""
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


@dataclass(frozen=True)
class Section:
    item: str
    title: str
    text: str


def _lines(html: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    for tag in soup.find_all(BLOCKS):
        tag.insert_before("\n")
        tag.insert_after("\n")
    text = soup.get_text().replace("\xa0", " ")
    return [ln for ln in (" ".join(raw.split()) for raw in text.splitlines()) if ln]


def _is_title(rest: str) -> bool:
    """Headings carry a capitalized title or none; 'Item 7 of this report...' is a sentence."""
    return not rest or not rest[0].islower()


def split_items(html: str) -> list[Section]:
    lines = _lines(html)
    heads = [(i, m) for i, ln in enumerate(lines)
             if len(ln) <= MAX_HEADING_LEN and (m := HEADING.match(ln)) and _is_title(m.group(2))]
    # Each Item appears in the TOC and again as a real heading; the real one has the longest body.
    best: dict[str, tuple[int, str, str]] = {}
    for n, (i, m) in enumerate(heads):
        end = heads[n + 1][0] if n + 1 < len(heads) else len(lines)
        body = lines[i + 1:end]
        title = m.group(2).strip() or (body[0] if body else "")
        if m.group(2).strip() == "" and body:
            body = body[1:]
        text = "\n".join(body)
        item = m.group(1).upper()
        if item not in best or len(text) > len(best[item][2]):
            best[item] = (i, title, text)
    return [Section(item, title, text) for item, (i, title, text) in sorted(best.items(), key=lambda kv: kv[1][0])]
