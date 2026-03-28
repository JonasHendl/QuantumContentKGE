import pytest
import numpy as np

@pytest.mark.parametrize(
    "test_data, train_data, expected",
    [
        # No leakage
        (np.array([[0, 0, 1]]), np.array([[0, 0, 0, -1]]), []),
        # single same value, no leakage but corrupted triples
        (np.array([[0, 0, 0]]), np.array([[0, 0, 0, -1]]), [-1]),
        # single different value, leakage
        (np.array([[0, 0, 0]]), np.array([[0, 0, 0, 1]]), [1]),
    ],
)
def test_realistic_rank(test_data, train_data, expected):
    """test the function check_for_leakage which is ment to ensure there is no leakage into the testing data"""
    from src.utils import check_for_leakage
    result = check_for_leakage(test_data=test_data, train_data=train_data)
    assert result == expected