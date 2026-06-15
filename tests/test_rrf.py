from app.retrieval import rrf_fuse


def test_rrf_rewards_agreement():
    # doc 1 is top of both lists -> must win.
    dense = [1, 2, 3]
    bm25 = [1, 3, 2]
    assert rrf_fuse([dense, bm25], k=60, top=3)[0] == 1


def test_rrf_includes_items_seen_in_only_one_list():
    dense = [10, 20]
    bm25 = [30, 40]
    fused = rrf_fuse([dense, bm25], top=4)
    assert set(fused) == {10, 20, 30, 40}


def test_rrf_respects_top_cutoff():
    assert len(rrf_fuse([[1, 2, 3, 4, 5]], top=2)) == 2


def test_rrf_score_formula():
    # single list: rank 0 -> 1/(k+1). With k=0, top doc score is 1.0.
    assert rrf_fuse([[7, 8]], k=0, top=1) == [7]


def test_rrf_empty():
    assert rrf_fuse([[], []], top=5) == []
