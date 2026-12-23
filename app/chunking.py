import re
from dataclasses import dataclass

MAX_CHARS = 1200  # roughly 300 tokens
OVERLAP_CHARS = 150  # tail of the previous chunk repeated at the start of the next
BREADCRUMB_SEP = " › "

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True)
class Chunk:
    index: int
    heading: str | None  # breadcrumb, e.g. "Masters › UPC › Deadlines"
    text: str


def _split_sections(markdown: str) -> list[tuple[str | None, str]]:
    """Split on Markdown headings (ignoring '#' lines inside code fences).

    Returns (breadcrumb, body) pairs. Text before the first heading has breadcrumb None.
    """
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    stack: list[tuple[int, str]] = []  # (level, title) of the current heading path
    marker: str | None = None  # open code fence marker, if any
    for line in markdown.splitlines():
        fence = _FENCE.match(line)
        if marker is None and fence:
            marker = fence.group(1)
        elif marker is not None and line.strip().startswith(marker):
            marker = None
        elif marker is None:
            m = _HEADING.match(line)
            if m:
                level = len(m.group(1))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, m.group(2)))
                sections.append((BREADCRUMB_SEP.join(t for _, t in stack), []))
                continue
        sections[-1][1].append(line)
    return [(h, "\n".join(lines).strip()) for h, lines in sections]


def _blocks(body: str) -> list[str]:
    """Split a section body into paragraphs. A fenced code block stays in one piece."""
    blocks: list[str] = []
    current: list[str] = []
    marker: str | None = None
    for line in body.splitlines():
        if marker is None:
            if not line.strip():
                if current:
                    blocks.append("\n".join(current))
                    current = []
                continue
            fence = _FENCE.match(line)
            if fence:
                marker = fence.group(1)
        elif line.strip().startswith(marker):
            marker = None
        current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def _greedy(units: list[str], limit: int, joiner: str) -> list[str]:
    """Join consecutive units while the result stays within limit."""
    out: list[str] = []
    current = ""
    for u in units:
        if current and len(current) + len(joiner) + len(u) > limit:
            out.append(current)
            current = u
        else:
            current = f"{current}{joiner}{u}" if current else u
    if current:
        out.append(current)
    return out


def _fit(text: str, limit: int) -> list[str]:
    """Break text into pieces of at most limit chars: lines/sentences, then words, then hard cut."""
    if len(text) <= limit:
        return [text]
    if "\n" in text:
        units, joiner = text.split("\n"), "\n"
    else:
        units, joiner = re.split(r"(?<=[.!?])\s+", text), " "
        if len(units) == 1:
            units = text.split(" ")
            if len(units) == 1:
                return [text[i : i + limit] for i in range(0, len(text), limit)]
    pieces: list[str] = []
    for u in units:
        pieces.extend(_fit(u, limit))
    return _greedy(pieces, limit, joiner)


def _pack(body: str, limit: int) -> list[str]:
    units: list[str] = []
    for block in _blocks(body):
        units.extend(_fit(block, limit))
    return _greedy(units, limit, "\n\n")


def _tail(text: str, n: int) -> str:
    """Last ~n chars of text, starting at a word boundary."""
    if len(text) <= n:
        return text
    tail = text[-n:]
    m = re.search(r"\s", tail)
    return tail[m.end() :] if m else ""


def chunk_markdown(
    markdown: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP_CHARS
) -> list[Chunk]:
    overlap = min(overlap, max_chars // 4)
    budget = max_chars - overlap - 2  # leaves room for the overlap prefix + separator
    chunks: list[Chunk] = []
    for heading, body in _split_sections(markdown):
        previous: str | None = None
        for piece in _pack(body, budget):
            text = piece
            if previous is not None and overlap:
                tail = _tail(previous, overlap)
                if tail:
                    text = f"{tail}\n\n{piece}"
            chunks.append(Chunk(index=len(chunks), heading=heading, text=text))
            previous = piece
    return chunks
