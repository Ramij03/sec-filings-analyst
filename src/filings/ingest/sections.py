"""Split a 10-K HTML document into its Items (1, 1A, 7, ...), skipping the table of contents."""
import re
from dataclasses import dataclass

from bs4 import BeautifulSoup

HEADING = re.compile(r"^item\s+(\d{1,2}[a-c]?)\b\s*[.:\-–—]?\s*(.*)$", re.IGNORECASE)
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
    text = soup.get_text("\n").replace("\xa0", " ")
    return [ln for ln in (" ".join(raw.split()) for raw in text.splitlines()) if ln]


def split_items(html: str) -> list[Section]:
    lines = _lines(html)
    heads = [(i, m) for i, ln in enumerate(lines)
             if len(ln) <= MAX_HEADING_LEN and (m := HEADING.match(ln))]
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
