import pytest


@pytest.mark.parametrize(
    "score,evaluation_triples_scores,adjust_for_1_indexing,expected",
    [
        # Example from the docstring: score=0.5 -> pessimistic=4
        (0.5, [0.2, 0.5, 0.5, 0.8], 1, 4),
        # Smaller than all
        (0.1, [0.2, 0.5, 0.5, 0.8], 1, 5),
        # Larger than all
        (0.9, [0.2, 0.5, 0.5, 0.8], 1, 1),
    ],
)
def test_pessimistic_rank(score, evaluation_triples_scores, adjust_for_1_indexing, expected):
    from src.rank_based_evaluator import pessimistic_rank
    assert pessimistic_rank(score, evaluation_triples_scores, adjust_for_1_indexing) == expected


@pytest.mark.parametrize(
    "score,evaluation_triples_scores,adjust_for_1_indexing,expected",
    [
        # Example from the docstring: score=0.5 -> optimistic=2
        (0.5, [0.2, 0.5, 0.5, 0.8], 1, 2),
        # Smaller than all
        (0.1, [0.2, 0.5, 0.5, 0.8], 1, 5),
        # Larger than all
        (0.9, [0.2, 0.5, 0.5, 0.8], 1, 1),
    ],
)
def test_optimistic_rank(score, evaluation_triples_scores, adjust_for_1_indexing, expected):
    from src.rank_based_evaluator import optimistic_rank
    assert optimistic_rank(score, evaluation_triples_scores, adjust_for_1_indexing) == expected


@pytest.mark.parametrize(
    "opt_val,pess_val,expected",
    [
        # Example from docstring: 2 + 4 -> 3
        (2, 4, 3),
        # Same rank
        (1, 1, 1),
        # Another check
        (3, 5, 4),
    ],
)
def test_realistic_rank(opt_val, pess_val, expected):
    from src.rank_based_evaluator import realistic_rank
    result = realistic_rank(opt_val, pess_val)
    # realistic_rank returns a float, so either compare float equality or cast to int if desired
    assert result == pytest.approx(expected)