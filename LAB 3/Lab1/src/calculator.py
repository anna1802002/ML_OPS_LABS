from typing import Iterable, List, Sequence, Tuple, Union, overload

Number = Union[int, float]
Seq = Union[List[Number], Tuple[Number, ...]]

__all__ = [
    "fun1", "fun2", "fun3", "fun4",
    "fun5_div", "fun6_mean",
]


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)

def _is_sequence(x) -> bool:
    if isinstance(x, (list, tuple)):
        return all(_is_number(v) for v in x)
    return False

def _ensure_numeric_or_sequence(*args):
    for a in args:
        if not (_is_number(a) or _is_sequence(a)):
            raise ValueError("Inputs must be numbers or sequences of numbers.")

def _to_elementwise(a, b) -> Tuple[Seq, Seq, bool]:
   
    a_is_seq, b_is_seq = _is_sequence(a), _is_sequence(b)
    if not a_is_seq and not b_is_seq:
        return [a], [b], False
    if a_is_seq and b_is_seq:
        if len(a) != len(b):
            raise ValueError("Sequences must be the same length for element-wise operations.")
        return list(a), list(b), True
    
    seq = list(a if a_is_seq else b)
    scalar = a if not a_is_seq else b
    return seq, [scalar] * len(seq), True



def fun1(x: Union[Number, Seq], y: Union[Number, Seq]):
   
    _ensure_numeric_or_sequence(x, y)
    A, B, vec = _to_elementwise(x, y)
    out = [a + b for a, b in zip(A, B)]
    return out if vec else out[0]

def fun2(x: Union[Number, Seq], y: Union[Number, Seq]):
    
    _ensure_numeric_or_sequence(x, y)
    A, B, vec = _to_elementwise(x, y)
    out = [a - b for a, b in zip(A, B)]
    return out if vec else out[0]

def fun3(x: Union[Number, Seq], y: Union[Number, Seq]):
    
    _ensure_numeric_or_sequence(x, y)
    A, B, vec = _to_elementwise(x, y)
    out = [a * b for a, b in zip(A, B)]
    return out if vec else out[0]

def fun4(x: Union[Number, Seq], y: Union[Number, Seq], z: Union[Number, Seq]):
   
    _ensure_numeric_or_sequence(x, y, z)

    
    xy = fun1(x, y)
    out = fun1(xy, z)
    return out


def fun5_div(x: Union[Number, Seq], y: Union[Number, Seq], *, on_error: str = "raise"):
   
    _ensure_numeric_or_sequence(x, y)
    if on_error not in {"raise", "nan", "inf"}:
        raise ValueError("on_error must be 'raise', 'nan', or 'inf'.")

    A, B, vec = _to_elementwise(x, y)
    out: List[float] = []

    for a, b in zip(A, B):
        if b == 0:
            if on_error == "raise":
                raise ZeroDivisionError("Division by zero.")
            out.append(float("nan") if on_error == "nan" else float("inf"))
        else:
            out.append(a / b)

    return out if vec else out[0]

def fun6_mean(values: Seq) -> float:

    if not _is_sequence(values) or len(values) == 0:
        raise ValueError("values must be a non-empty sequence of numbers.")
    return sum(values) / len(values)
