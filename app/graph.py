"""Knowledge graph construction: explicit links, backlinks, semantic similarity, pending notes."""

from __future__ import annotations

import difflib
import math
from collections import defaultdict, deque
from pathlib import PurePosixPath

import psycopg

from app.ingest import note_title
from app.links import PathIndex
from app.proposals import ProposalError, get_pending, list_pending, validate_path
from app.tools import get_context

DEFAULT_MIN_SIMILARITY = 0.65
DEFAULT_TOP_K = 5


def _folder(path: str) -> str:
    return path.split("/", 1)[0] if "/" in path else "root"


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else vec


def _mean_vector(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return []
    dim = len(vectors[0])
    total = [0.0] * dim
    for vec in vectors:
        for i, val in enumerate(vec):
            total[i] += val
    return _normalize(total)


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def compute_similar_map(
    note_vectors: dict[str, list[float]],
    *,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, list[tuple[str, float]]]:
    """Return top-k semantically similar neighbors per note above min_similarity."""
    paths = sorted(note_vectors)
    result: dict[str, list[tuple[str, float]]] = {}
    if len(paths) < 2 or top_k <= 0:
        return {p: [] for p in paths}

    for i, pa in enumerate(paths):
        va = note_vectors[pa]
        if not va:
            result[pa] = []
            continue
        candidates: list[tuple[str, float]] = []
        for j, pb in enumerate(paths):
            if i == j:
                continue
            vb = note_vectors[pb]
            if not vb:
                continue
            score = _dot(va, vb)
            if score >= min_similarity:
                candidates.append((pb, score))
        candidates.sort(key=lambda item: (-item[1], item[0]))
        result[pa] = candidates[:top_k]
    return result


def _load_notes_and_links(conn: psycopg.Connection):
    note_rows = conn.execute(
        "select id, path, title, updated_at from notes order by path"
    ).fetchall()
    notes_by_path = {
        path: {"id": nid, "path": path, "title": title, "updated_at": updated_at}
        for nid, path, title, updated_at in note_rows
    }
    id_to_path = {nid: path for nid, path, _, _ in note_rows}
    link_rows = conn.execute(
        "select source_note_id, raw_target, link_kind from note_links"
        " order by source_note_id, raw_target, link_kind"
    ).fetchall()
    raw_links = [
        (id_to_path[src_id], raw_target, kind)
        for src_id, raw_target, kind in link_rows
        if src_id in id_to_path
    ]
    return notes_by_path, raw_links, PathIndex(notes_by_path.keys())


def _load_note_vectors(conn: psycopg.Connection) -> dict[str, list[float]]:
    rows = conn.execute(
        "select n.path, c.embedding from chunks c"
        " join notes n on n.id = c.note_id"
        " where c.embedding is not null"
        " order by n.path, c.chunk_index"
    ).fetchall()
    grouped: dict[str, list[list[float]]] = defaultdict(list)
    for path, emb in rows:
        grouped[path].append([float(x) for x in emb])
    return {path: _mean_vector(vecs) for path, vecs in grouped.items()}


def _unresolved_key(raw_target: str) -> str:
    return raw_target.strip().lower().removesuffix(".md")


def _unresolved_label(raw_target: str) -> str:
    name = PurePosixPath(raw_target.strip()).name
    return name[:-3] if name.lower().endswith(".md") else name


def _merge_link_kind(existing: str | None, new: str) -> str:
    if existing is None or existing == new:
        return new
    return "both"


def build_graph(
    conn: psycopg.Connection,
    *,
    center: str | None = None,
    depth: int = 1,
    include_semantic: bool = True,
    include_unresolved: bool = True,
    include_pending: bool = False,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    top_k: int = DEFAULT_TOP_K,
) -> dict:
    """Build a graph payload ({nodes, edges, stats}) from notes, links, embeddings, and pending proposals."""
    depth = max(1, min(depth, 4))
    top_k = max(1, min(top_k, 20))
    min_similarity = max(0.0, min(float(min_similarity), 1.0))

    notes_by_path, raw_links, path_index = _load_notes_and_links(conn)

    center_path: str | None = None
    if center is not None and center.strip():
        center_path = validate_path(center)
        if center_path not in notes_by_path:
            raise ProposalError(f"no note at {center_path}")

    nodes: dict[str, dict] = {
        path: {
            "id": path,
            "kind": "note",
            "path": path,
            "label": info["title"],
            "folder": _folder(path),
            "updated_at": info["updated_at"].isoformat(),
            "degree": 0,
        }
        for path, info in notes_by_path.items()
    }

    explicit_edges: dict[tuple[str, str], str] = {}
    unresolved_edges: dict[tuple[str, str], str] = {}

    for src_path, raw_target, link_kind in raw_links:
        resolved = path_index.resolve(raw_target, link_kind)
        if resolved is not None:
            if resolved == src_path:
                continue
            key = (src_path, resolved)
            explicit_edges[key] = _merge_link_kind(explicit_edges.get(key), link_kind)
        elif include_unresolved:
            ukey = _unresolved_key(raw_target)
            uid = f"unresolved:{ukey}"
            if uid not in nodes:
                nodes[uid] = {
                    "id": uid,
                    "kind": "unresolved",
                    "path": raw_target,
                    "label": _unresolved_label(raw_target),
                    "folder": "unresolved",
                    "degree": 0,
                }
            ekey = (src_path, uid)
            unresolved_edges[ekey] = _merge_link_kind(
                unresolved_edges.get(ekey), link_kind
            )

    edges: list[dict] = [
        {
            "source": src,
            "target": dst,
            "kind": "link",
            "weight": 1.0,
            "link_kind": kind,
        }
        for (src, dst), kind in sorted(explicit_edges.items())
    ]
    edges.extend(
        {
            "source": src,
            "target": dst,
            "kind": "unresolved",
            "weight": 0.6,
            "link_kind": kind,
        }
        for (src, dst), kind in sorted(unresolved_edges.items())
    )

    if include_semantic and len(notes_by_path) >= 2:
        vectors = _load_note_vectors(conn)
        sim_map = compute_similar_map(
            vectors, min_similarity=min_similarity, top_k=top_k
        )
        semantic_pairs: dict[tuple[str, str], float] = {}
        for src, neighbors in sim_map.items():
            for dst, score in neighbors:
                pair = (src, dst) if src < dst else (dst, src)
                if score > semantic_pairs.get(pair, -1.0):
                    semantic_pairs[pair] = score
        for (src, dst), score in sorted(semantic_pairs.items()):
            edges.append(
                {
                    "source": src,
                    "target": dst,
                    "kind": "semantic",
                    "weight": round(score, 4),
                }
            )

    if include_pending:
        for p in list_pending(conn):
            pid = f"pending:{p.id}"
            title = note_title(p.content, PurePosixPath(p.path))
            nodes[pid] = {
                "id": pid,
                "kind": "pending",
                "pending_id": p.id,
                "action": p.action,
                "path": p.path,
                "label": title,
                "folder": "pending",
                "agent": p.agent,
                "reason": p.reason,
                "created_at": p.created_at.isoformat(),
                "degree": 0,
            }
            if p.action == "update" and p.path in notes_by_path:
                edges.append(
                    {
                        "source": pid,
                        "target": p.path,
                        "kind": "pending",
                        "weight": 0.85,
                    }
                )

    if center_path is not None:
        adj: dict[str, set[str]] = defaultdict(set)
        for e in edges:
            adj[e["source"]].add(e["target"])
            adj[e["target"]].add(e["source"])
        visited = {center_path}
        queue: deque[tuple[str, int]] = deque([(center_path, 0)])
        while queue:
            cur, dist = queue.popleft()
            if dist >= depth:
                continue
            for nxt in adj.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, dist + 1))
        nodes = {nid: n for nid, n in nodes.items() if nid in visited}
        edges = [e for e in edges if e["source"] in visited and e["target"] in visited]

    degrees: dict[str, int] = defaultdict(int)
    for e in edges:
        degrees[e["source"]] += 1
        degrees[e["target"]] += 1
    for nid, node in nodes.items():
        node["degree"] = degrees.get(nid, 0)

    node_list = sorted(nodes.values(), key=lambda n: (n["kind"], n["path"], n["id"]))
    return {
        "nodes": node_list,
        "edges": edges,
        "stats": {
            "notes": sum(1 for n in node_list if n["kind"] == "note"),
            "unresolved": sum(1 for n in node_list if n["kind"] == "unresolved"),
            "pending": sum(1 for n in node_list if n["kind"] == "pending"),
            "links": sum(1 for e in edges if e["kind"] == "link"),
            "semantic": sum(1 for e in edges if e["kind"] == "semantic"),
        },
    }


def get_related(
    conn: psycopg.Connection,
    path: str,
    *,
    limit: int = 5,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> dict:
    """Return outgoing links, backlinks, and semantically similar notes for one note."""
    limit = max(1, min(limit, 20))
    min_similarity = max(0.0, min(float(min_similarity), 1.0))
    rel = validate_path(path)
    notes_by_path, raw_links, path_index = _load_notes_and_links(conn)
    if rel not in notes_by_path:
        raise ProposalError(f"no note at {rel}")

    outgoing_map: dict[tuple[str, bool], str] = {}
    backlink_map: dict[str, str] = {}
    for src_path, raw_target, link_kind in raw_links:
        resolved = path_index.resolve(raw_target, link_kind)
        if src_path == rel:
            if resolved == rel:
                continue
            if resolved is not None:
                key = (resolved, True)
            else:
                key = (raw_target, False)
            outgoing_map[key] = _merge_link_kind(outgoing_map.get(key), link_kind)
        elif resolved == rel:
            backlink_map[src_path] = _merge_link_kind(
                backlink_map.get(src_path), link_kind
            )

    outgoing = [
        {
            "path": target,
            "title": notes_by_path[target]["title"] if is_resolved else _unresolved_label(target),
            "link_kind": kind,
            "resolved": is_resolved,
        }
        for (target, is_resolved), kind in sorted(
            outgoing_map.items(), key=lambda item: (not item[0][1], item[0][0])
        )
    ]
    backlinks = [
        {
            "path": src,
            "title": notes_by_path[src]["title"],
            "link_kind": kind,
        }
        for src, kind in sorted(backlink_map.items())
    ]

    similar: list[dict] = []
    vectors = _load_note_vectors(conn)
    if rel in vectors and len(vectors) >= 2:
        sim_map = compute_similar_map(
            vectors, min_similarity=min_similarity, top_k=limit
        )
        for other, score in sim_map.get(rel, []):
            similar.append(
                {
                    "path": other,
                    "title": notes_by_path[other]["title"],
                    "score": round(score, 4),
                }
            )

    return {
        "path": rel,
        "title": notes_by_path[rel]["title"],
        "outgoing": outgoing,
        "backlinks": backlinks,
        "similar": similar,
    }


def get_note_detail(
    conn: psycopg.Connection,
    path: str,
    *,
    limit: int = 8,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> dict:
    """Full note context plus outgoing links, backlinks, and similar notes."""
    ctx = get_context(conn, path)
    related = get_related(conn, ctx["path"], limit=limit, min_similarity=min_similarity)
    ctx["outgoing"] = related["outgoing"]
    ctx["backlinks"] = related["backlinks"]
    ctx["similar"] = related["similar"]
    return ctx


def get_pending_detail(conn: psycopg.Connection, pid: str) -> dict:
    """Read-only detail view of a pending note proposal, with diff for updates."""
    p = get_pending(conn, pid)
    diff: str | None = None
    if p.action == "update":
        row = conn.execute(
            "select content from notes where path = %s", (p.path,)
        ).fetchone()
        if row and row[0] is not None:
            diff_lines = list(
                difflib.unified_diff(
                    row[0].splitlines(),
                    p.content.splitlines(),
                    fromfile="current",
                    tofile="proposed",
                    lineterm="",
                )
            )
            diff = "\n".join(diff_lines)
    return {
        "id": p.id,
        "action": p.action,
        "path": p.path,
        "agent": p.agent,
        "reason": p.reason,
        "status": p.status,
        "created_at": p.created_at.isoformat(),
        "content": p.content,
        "diff": diff,
    }
