from app.links import ExtractedLink, PathIndex, extract_links, resolve_target


def test_extracts_wikilinks_with_alias_and_heading():
    md = (
        "See [[masters/upc|UPC]] and [[timeline#Key Dates|dates]] "
        "and [[#Local Heading]] and [[notes/plan.md]]."
    )
    assert extract_links(md, source_path="index.md") == [
        ExtractedLink("masters/upc", "wikilink"),
        ExtractedLink("timeline", "wikilink"),
        ExtractedLink("notes/plan.md", "wikilink"),
    ]


def test_extracts_relative_markdown_links():
    md = (
        "Compare [other](../shared/other.md#sec) and [sub](sub/child.md \"Title\") "
        "and [spaced](<my%20note.md>) and [web](https://example.com/a.md) "
        "and [img](pic.png) and [self](a.md) and [escape](../../outside.md)."
    )
    assert extract_links(md, source_path="folder/a.md") == [
        ExtractedLink("shared/other.md", "markdown"),
        ExtractedLink("folder/sub/child.md", "markdown"),
        ExtractedLink("folder/my note.md", "markdown"),
    ]


def test_ignores_code_fences_inline_code_and_embeds():
    md = """
Inline `[[not-a-link]]` and `[nope](fake.md)`.
Embed ![[diagram.png]] and ![photo](pic.md).

```markdown
[[inside-fence]]
[also-inside](fence.md)
```

~~~
[[tilde-fence]]
~~~

Real [[target]] link.
"""
    assert extract_links(md, source_path="note.md") == [
        ExtractedLink("target", "wikilink")
    ]


def test_deduplicates_links_preserving_order():
    md = "[[alpha]] and [[alpha|A]] and [a](alpha.md) and [a2](alpha.md#top)."
    assert extract_links(md, source_path="root.md") == [
        ExtractedLink("alpha", "wikilink"),
        ExtractedLink("alpha.md", "markdown"),
    ]


def test_path_index_resolution():
    paths = [
        "masters/upc.md",
        "masters/eth.md",
        "work/upc.md",
        "timeline.md",
        "sub/deep/unique.md",
    ]
    idx = PathIndex(paths)
    # exact and case-insensitive
    assert idx.resolve("timeline.md", "markdown") == "timeline.md"
    assert idx.resolve("Timeline.md", "markdown") == "timeline.md"
    # markdown links don't do fuzzy stem matching
    assert idx.resolve("unique", "markdown") is None
    # wikilink resolution: without .md, unique stem, unique suffix
    assert idx.resolve("timeline", "wikilink") == "timeline.md"
    assert idx.resolve("unique", "wikilink") == "sub/deep/unique.md"
    assert idx.resolve("deep/unique", "wikilink") == "sub/deep/unique.md"
    # ambiguous stem stays unresolved
    assert idx.resolve("upc", "wikilink") is None
    # disambiguated path resolves
    assert idx.resolve("masters/upc", "wikilink") == "masters/upc.md"
    # convenience helper
    assert resolve_target("masters/eth", paths) == "masters/eth.md"
    assert resolve_target("missing", paths) is None
