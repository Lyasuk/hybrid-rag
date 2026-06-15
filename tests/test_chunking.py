import pytest

from app.chunking import chunk_text


def test_short_text_single_chunk():
    assert chunk_text("hello world", size=10, overlap=2) == ["hello world"]


def test_empty_text():
    assert chunk_text("", size=10, overlap=2) == []


def test_windows_have_expected_overlap():
    words = " ".join(str(i) for i in range(10))  # "0 1 ... 9"
    chunks = chunk_text(words, size=4, overlap=2)
    # step = size - overlap = 2
    assert chunks[0].split() == ["0", "1", "2", "3"]
    assert chunks[1].split() == ["2", "3", "4", "5"]


def test_covers_all_words():
    words = " ".join(str(i) for i in range(23))
    chunks = chunk_text(words, size=5, overlap=1)
    seen = {w for c in chunks for w in c.split()}
    assert seen == {str(i) for i in range(23)}


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("a b c", size=3, overlap=3)
