from src import calculator as c
import pytest

def test_vectorized_add():
    assert c.fun1([1,2,3],[4,5,6]) == [5,7,9]

def test_broadcast_and_len_mismatch():
    assert c.fun2([10,10,10], 1) == [9,9,9]
    with pytest.raises(ValueError):
        c.fun3([1,2], [3])

def test_division_policy_and_mean():
    assert c.fun5_div(1, 0, on_error="nan") != c.fun5_div(1, 0, on_error="inf")
    assert c.fun6_mean([1,2,3,4]) == 2.5
