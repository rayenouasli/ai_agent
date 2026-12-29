"""Split Markdown documents into sections small enough to search and quote."""

import re
from dataclasses import dataclass
from pathlib import Path

MAX_CHARS = 1500


@dataclass(frozen=True)
class Chunk:
    source: str  # file name, used as the citation
    heading: str  # "Refunds > Refund window"
    text: str


def load_chunks(folder: Path) -> list[Chunk]:
    chunks = []
    for path in sorted(folder.rglob("*.md")):
        source = path.relative_to(folder).as_posix()
        chunks += split_markdown(source, path.read_text(encoding="utf-8"))
    return chunks


def split_markdown(source: str, markdown: str) -> list[Chunk]:
    markdown = re.sub(r"<!--.*?-->", "", markdown, flags=re.DOTALL)
    chunks: list[Chunk] = []
    path: list[str] = []  # headings above the current line
    body: list[str] = []
    in_code = False

    def flush() -> None:
        for text in _split_long("\n".join(body).strip()):
            chunks.append(Chunk(source, " > ".join(filter(None, path)), text))
        body.clear()

    for line in markdown.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        heading = None if in_code else re.match(r"(#{1,6})\s+(.+)", line)
        if heading is None:
            body.append(line)
            continue
        flush()
        level = len(heading[1])
        path = path[: level - 1]
        path += [""] * (level - 1 - len(path)) + [heading[2].strip()]
    flush()
    return chunks


def _split_long(text: str) -> list[str]:
    """Cut between paragraphs. A single huge paragraph stays whole."""
    parts: list[str] = []
    for paragraph in filter(None, re.split(r"\n\s*\n", text)):
        if parts and len(parts[-1]) + len(paragraph) + 2 <= MAX_CHARS:
            parts[-1] += "\n\n" + paragraph
        else:
            parts.append(paragraph)
    return parts
