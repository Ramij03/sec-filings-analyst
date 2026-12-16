import hashlib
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


def chunk_sections(sections: list[Section], accession: str, max_tokens: int = 700, overlap: int = 80) -> list[Chunk]:
    """Token-bounded chunks that never cross an Item boundary. Hash = stable id across re-ingests."""
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=ENCODING, chunk_size=max_tokens, chunk_overlap=overlap)
    enc = tiktoken.get_encoding(ENCODING)
    chunks = []
    for s in sections:
        for i, text in enumerate(splitter.split_text(s.text)):
            digest = hashlib.sha256(f"{accession}|{s.item}|{text}".encode()).hexdigest()
            chunks.append(Chunk(s.item, i, text, digest, len(enc.encode(text))))
    return chunks
