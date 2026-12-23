from app.chunking import chunk_markdown

SAMPLE = """# Intro
Some opening text.

## Deadlines
Alpha closes in March.

Beta closes in May.

## Other
Nothing here.
"""


def test_splits_on_headings_with_breadcrumbs():
    chunks = chunk_markdown(SAMPLE)
    assert [c.heading for c in chunks] == [
        "Intro",
        "Intro › Deadlines",
        "Intro › Other",
    ]
    assert "Alpha" in chunks[1].text and "Beta" in chunks[1].text


def test_breadcrumb_pops_back_up_levels():
    md = "# A\n## B\ntext b\n# C\ntext c\n"
    assert [c.heading for c in chunk_markdown(md)] == ["A › B", "C"]


def test_indexes_are_sequential():
    assert [c.index for c in chunk_markdown(SAMPLE)] == [0, 1, 2]


def test_empty_sections_are_dropped():
    assert chunk_markdown("# Only a heading\n") == []


def test_hash_lines_inside_code_fence_are_not_headings():
    md = "# Title\n```python\n# not a heading\nx = 1\n\ny = 2\n```\n"
    chunks = chunk_markdown(md)
    assert [c.heading for c in chunks] == ["Title"]
    assert "# not a heading" in chunks[0].text
    assert (
        "x = 1\n\ny = 2" in chunks[0].text
    )  # blank line inside fence did not split it


def _long_section():
    paras = [f"Item {i} " + " ".join(f"w{i}x{j}" for j in range(30)) for i in range(20)]
    return "# Big\n" + "\n\n".join(paras)


def test_long_section_is_split_under_limit():
    chunks = chunk_markdown(_long_section(), max_chars=500)
    assert len(chunks) > 1
    assert all(len(c.text) <= 500 for c in chunks)
    assert all(c.heading == "Big" for c in chunks)


def test_overlap_repeats_end_of_previous_chunk():
    chunks = chunk_markdown(_long_section(), max_chars=500)
    last_token = chunks[0].text.split()[-1]
    assert last_token in chunks[1].text[:160]


def test_no_overlap_when_disabled():
    chunks = chunk_markdown(_long_section(), max_chars=500, overlap=0)
    assert chunks[0].text.split()[-1] not in chunks[1].text


def test_no_overlap_across_headings():
    chunks = chunk_markdown("# A\nalpha text\n\n# B\nbeta text\n")
    assert "alpha" not in chunks[1].text


def test_single_huge_word_is_hard_cut():
    chunks = chunk_markdown("# H\n" + "A" * 3000, max_chars=500)
    assert len(chunks) > 1
    assert all(len(c.text) <= 500 for c in chunks)


def test_long_paragraph_sentences_rejoined_with_spaces():
    para = " ".join(f"Sentence number {i} is here." for i in range(60))
    chunks = chunk_markdown("# H\n" + para, max_chars=300, overlap=0)
    assert len(chunks) > 1
    assert all("\n\n" not in c.text for c in chunks)
