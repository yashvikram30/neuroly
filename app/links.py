"""Extract and resolve explicit links between Markdown notes.

Supports Obsidian [[wikilinks]] (with optional #heading and |alias) and relative
Markdown links [text](path.md), ignoring fenced code blocks, inline code spans,
embeds (![[...]], ![...]), external URLs, and self-links.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import unquote

_FENCE = re.compile(r"^\s*(```|~~~)")
_INLINE_CODE = re.compile(r"(`+)(?:(?!\1).)+?\1")
_WIKILINK = re.compile(r"(?<!!)\[\[([^\]\n]+)\]\]")
_MD_LINK = re.compile(r"(?<!!)\[[^\]\n]*\]\(([^)\n]+)\)")
_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_NON_NOTE_EXTS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".svg",
        ".pdf",
        ".mp3",
        ".mp4",
        ".wav",
        ".mov",
        ".zip",
        ".csv",
        ".json",
        ".canvas",
        ".excalidraw",
    }
)


@dataclass(frozen=True)
class ExtractedLink:
    raw_target: str
    link_kind: str  # "wikilink" | "markdown"


def _strip_code(markdown: str) -> str:
    """Remove fenced code blocks and inline backtick spans."""
    lines: list[str] = []
    marker: str | None = None
    for line in markdown.splitlines():
        fence = _FENCE.match(line)
        if marker is None and fence:
            marker = fence.group(1)
            continue
        if marker is not None:
            if line.strip().startswith(marker):
                marker = None
            continue
        lines.append(_INLINE_CODE.sub("", line))
    return "\n".join(lines)


def _normalize_posix(parts: list[str]) -> str | None:
    """Resolve '.' and '..' segments; return None if the path escapes root."""
    out: list[str] = []
    for part in parts:
        if not part or part == ".":
            continue
        if part == "..":
            if not out:
                return None
            out.pop()
        else:
            out.append(part)
    return "/".join(out) if out else None


def _normalize_wikilink(inner: str) -> str | None:
    target = inner.split("|", 1)[0]
    target = target.split("#", 1)[0]
    target = target.split("^", 1)[0]
    target = target.strip().replace("\\", "/")
    if not target:
        return None
    if target.startswith("/"):
        target = target.lstrip("/")
    normalized = _normalize_posix(target.split("/"))
    if not normalized:
        return None
    suffix = PurePosixPath(normalized).suffix.lower()
    if suffix in _NON_NOTE_EXTS:
        return None
    return normalized


def _normalize_markdown_link(raw_href: str, source_path: str | None) -> str | None:
    href = raw_href.strip()
    if not href:
        return None
    if href.startswith("<") and ">" in href:
        href = href[1 : href.index(">")].strip()
    else:
        # Drop optional link title: path.md "Title"
        href = href.split(None, 1)[0]
    if not href or href.startswith("#") or _SCHEME.match(href):
        return None
    href = href.split("#", 1)[0].split("?", 1)[0]
    href = unquote(href).replace("\\", "/").strip()
    if not href or not href.lower().endswith(".md"):
        return None
    if href.startswith("/"):
        parts = href.lstrip("/").split("/")
    elif source_path:
        parent = PurePosixPath(source_path).parent.as_posix()
        base = [] if parent == "." else parent.split("/")
        parts = base + href.split("/")
    else:
        parts = href.split("/")
    return _normalize_posix(parts)


def extract_links(markdown: str, source_path: str | None = None) -> list[ExtractedLink]:
    """Extract deduplicated explicit links from Markdown note content."""
    cleaned = _strip_code(markdown)
    seen: set[ExtractedLink] = set()
    links: list[ExtractedLink] = []

    def _add(target: str | None, kind: str) -> None:
        if not target:
            return
        if source_path and target == source_path:
            return
        link = ExtractedLink(raw_target=target, link_kind=kind)
        if link not in seen:
            seen.add(link)
            links.append(link)

    for m in _WIKILINK.finditer(cleaned):
        _add(_normalize_wikilink(m.group(1)), "wikilink")

    for m in _MD_LINK.finditer(cleaned):
        _add(_normalize_markdown_link(m.group(1), source_path), "markdown")

    return links


class PathIndex:
    """Fast lookup index for resolving wikilinks and markdown paths against live notes."""

    def __init__(self, paths: list[str] | set[str]):
        self.exact: set[str] = set(paths)
        self.lower: dict[str, str] = {}
        self.no_ext_lower: dict[str, list[str]] = defaultdict(list)
        self.stem_lower: dict[str, list[str]] = defaultdict(list)
        for p in sorted(self.exact):
            pl = p.lower()
            self.lower.setdefault(pl, p)
            no_ext = pl[:-3] if pl.endswith(".md") else pl
            self.no_ext_lower[no_ext].append(p)
            stem = PurePosixPath(no_ext).name
            self.stem_lower[stem].append(p)

    def resolve(self, raw_target: str, link_kind: str = "wikilink") -> str | None:
        """Return canonical vault-relative path for a link target, or None if unresolved."""
        target = raw_target.strip().replace("\\", "/")
        if not target:
            return None
        if target in self.exact:
            return target
        tl = target.lower()
        if tl in self.lower:
            return self.lower[tl]
        if link_kind == "markdown":
            return None

        # Wikilink resolution: allow omitting .md, unique path suffix, or unique stem.
        t_no_ext = tl[:-3] if tl.endswith(".md") else tl
        matches = self.no_ext_lower.get(t_no_ext)
        if matches and len(matches) == 1:
            return matches[0]
        if "/" in t_no_ext:
            suffix = f"/{t_no_ext}"
            suffix_matches = [
                p for k, ps in self.no_ext_lower.items() if k.endswith(suffix) for p in ps
            ]
            if len(suffix_matches) == 1:
                return suffix_matches[0]
        else:
            stem_matches = self.stem_lower.get(t_no_ext)
            if stem_matches and len(stem_matches) == 1:
                return stem_matches[0]
        return None


def resolve_target(
    raw_target: str,
    known_paths: list[str] | set[str],
    link_kind: str = "wikilink",
) -> str | None:
    """Resolve one raw link target against the known vault note paths."""
    return PathIndex(known_paths).resolve(raw_target, link_kind)
