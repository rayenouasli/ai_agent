from pathlib import Path

import pytest

from ai_agent.rag.chunks import MAX_CHARS, Chunk, load_chunks, split_markdown
from ai_agent.rag.index import MAX_RESULTS, DocumentIndex
from ai_agent.tools.docs import search_docs_tool


def test_splits_by_heading_and_drops_comments():
    text = "<!-- note -->\n# Refunds\nIntro\n## Window\n30 days\n# Other\nText"
    assert split_markdown("a.md", text) == [
        Chunk("a.md", "Refunds", "Intro"),
        Chunk("a.md", "Refunds > Window", "30 days"),
        Chunk("a.md", "Other", "Text"),
    ]


def test_hash_inside_code_is_not_a_heading():
    [chunk] = split_markdown("a.md", "# Title\n```\n# comment\n```")
    assert "# comment" in chunk.text


def test_long_section_is_cut_between_paragraphs():
    paragraphs = [letter * 900 for letter in "abc"]
    chunks = split_markdown("a.md", "# T\n" + "\n\n".join(paragraphs))
    assert [c.text for c in chunks] == paragraphs
    assert all(len(c.text) <= MAX_CHARS for c in chunks)


class FakeEmbedder:
    """Knows only that money words are alike. Everything else is the same."""

    dimensions = 2

    def embed(self, text):
        money = any(word in text.lower() for word in ("refund", "reimburse"))
        return [1.0, 0.0] if money else [0.0, 1.0]


REFUND = Chunk("refunds.md", "Refunds", "Refund within 30 days.")
SHIPPING = Chunk("shipping.md", "Shipping", "Parcels leave on Monday.")
CODES = Chunk("codes.md", "Codes", "Error E77 means a blocked card.")


@pytest.fixture
def index(redis_namespace):
    redis, namespace = redis_namespace
    index = DocumentIndex(redis, FakeEmbedder(), namespace)
    index.replace_all([REFUND, SHIPPING, CODES])
    return index


def test_finds_by_meaning_without_shared_words(index):
    assert index.search("reimbursement?")[0] == REFUND


def test_finds_by_exact_keyword(index):
    # By meaning, SHIPPING and CODES are tied: the keyword decides.
    assert index.search("What is E77?")[0] == CODES


@pytest.mark.parametrize("question", ["is the", "???", "a | b) @text:{*} -(", "l'été"])
def test_unusual_questions_do_not_fail(index, question):
    assert len(index.search(question)) == MAX_RESULTS


def test_reindexing_removes_old_sections(index):
    index.replace_all([SHIPPING])
    assert index.search("refund") == [SHIPPING]


def test_failed_reindex_keeps_the_old_sections(index, monkeypatch):
    def fail(self, text):
        raise RuntimeError("no credit")

    with monkeypatch.context() as patch:
        patch.setattr(FakeEmbedder, "embed", fail)
        with pytest.raises(RuntimeError):
            index.replace_all([SHIPPING])
    assert index.search("refund")[0] == REFUND


def test_tool_says_when_nothing_is_indexed(redis_namespace):
    redis, namespace = redis_namespace
    tool = search_docs_tool(DocumentIndex(redis, FakeEmbedder(), namespace))
    with pytest.raises(RuntimeError, match="python -m ai_agent.rag"):
        tool.run(query="refund")


def test_project_documents_are_searchable(redis_namespace):
    chunks = load_chunks(Path(__file__).parent.parent / "docs")
    assert chunks
    redis, namespace = redis_namespace
    index = DocumentIndex(redis, FakeEmbedder(), namespace)
    index.replace_all(chunks)
    assert index.search(chunks[0].heading + " " + chunks[0].text)[0] == chunks[0]
