import hashlib
import re
from dataclasses import dataclass

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from filings.ingest.sections import Section

ENCODING = "cl100k_base"


@dataclass(frozen=True)
class Chunk:
    section: str
    index: int
    text: str
    content_hash: str
    token_count: int
    context: str  # embedded in front of the text, never stored in it: says whose filing, which year and section


NAMES = {"1": "Business", "1A": "Risk factors", "7": "Management's discussion and analysis", "7A": "Market risk",
         "8": "Financial statements"}
ROW = " | "  # how sections.py joins the cells of a table row
DATE = re.compile(r"\b(?:19|20)\d\d\b|"
                  r"\b(?:jan|feb|mar|apr|may|june?|july?|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2}\b", re.IGNORECASE)


def _blocks(text: str) -> list[list[str]]:
    """The lines of a section, split into prose and tables; a table starts with the line above it, its caption."""
    blocks, table, gap = [[]], False, 0
    for line in text.split("\n"):
        if ROW in line:
            if not table:
                blocks.append([blocks[-1].pop()] if blocks[-1] else [])
            table, gap = True, 0
        elif table:
            gap += 1
            if gap > 1 or len(line) > 100:  # one short line inside a table is a sub-heading such as "Debt"
                blocks.append([])
                table = False
        blocks[-1].append(line)
    return [b for b in blocks if b]


def _split_table(lines: list[str], tokens, max_tokens: int) -> list[str]:
    """Cut a long table between rows and repeat its caption and column headings in every piece."""
    n = 1
    while n < min(len(lines), 6) and not re.search(r"\d", DATE.sub("", lines[n])):
        n += 1
    head = "\n".join(lines[:n])
    pieces, cur = [], head
    for line in lines[n:]:
        if cur != head and tokens(f"{cur}\n{line}") > max_tokens:
            pieces.append(cur)
            cur = head
        cur += f"\n{line}"
    return [*pieces, cur]


def chunk_sections(sections: list[Section], accession: str, document: str = "", max_tokens: int = 700,
                   overlap: int = 80) -> list[Chunk]:
    """Token-bounded chunks that never cross an Item boundary: prose is split recursively (paragraph, line, word),
    a table stays whole, or is cut between rows when it is too long. Hash = stable id across re-ingests."""
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=ENCODING, chunk_size=max_tokens, chunk_overlap=overlap)
    enc = tiktoken.get_encoding(ENCODING)
    chunks = []

    def tokens(text: str) -> int:
        return len(enc.encode(text))

    def atoms(text: str) -> list[str]:
        """What is never cut: a table (or a piece of a long one) and a paragraph (or a piece of a long one)."""
        out = []
        for block in _blocks(text):
            whole, is_table = "\n".join(block), any(ROW in line for line in block)
            if is_table:
                block = [whole] if tokens(whole) <= max_tokens else _split_table(block, tokens, max_tokens)
            out += [p for part in block for p in (splitter.split_text(part) if tokens(part) > max_tokens else [part])]
        return [a for a in out if a.strip()]

    def pieces(text: str) -> list[str]:
        out, cur, size = [], [], 0  # cur: (atom, its tokens + a line break)
        for atom in atoms(text):
            n = tokens(atom) + 1
            if cur and size + n > max_tokens:
                out.append("\n".join(a for a, _ in cur))
                while cur and (size > overlap or size + n > max_tokens):  # keep only the last lines, as overlap
                    size -= cur.pop(0)[1]
            cur.append((atom, n))
            size += n
        return [*out, "\n".join(a for a, _ in cur)] if cur else out

    for s in sections:
        context = f"{document}, Item {s.item} {NAMES.get(s.item, '')}".strip() if s.item else document
        for i, text in enumerate(pieces(s.text)):
            digest = hashlib.sha256(f"{accession}|{context}|{text}".encode()).hexdigest()
            chunks.append(Chunk(s.item, i, text, digest, tokens(text), context))
    return chunks
