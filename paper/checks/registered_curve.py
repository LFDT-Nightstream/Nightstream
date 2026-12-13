"""Cross-check Claims.Compression.History.Curve with exact rational arithmetic."""

from fractions import Fraction
from math import isqrt

from akita_checkpoint import EXPECTED

FIELD = 2**64 - 59
TREE = max(EXPECTED.values())
TEN = Fraction(1, 2**10)
HALF = Fraction(1, 2)


def charge(queries, fold, opening, hf, ha):
    stage = (Fraction(236 + 25 * queries, FIELD**2) + Fraction(3, 5**64)
             + Fraction(2 * (queries + 1), 2**128) + Fraction(1, 2**23))
    history = 63 * stage + Fraction(1, 2**19) + Fraction(fold, 2**hf)
    shared = Fraction(queries, 2**120) + Fraction(3, 2**19) + Fraction(opening, 2**ha)
    return 32 * history + shared


def full(t, hf, ha):
    def replay(queries):
        fold = (1 + 63 * (3 * queries + 4)) * t
        opening = (queries + 3) * TREE * t
        return charge(queries, fold, opening, hf, ha)
    return replay


def equal(cap, work, price):
    return price(cap) + Fraction(work, cap + 1)


def optimum(work, price, ratio=1):
    """For affine price and H+1 = ratio (Q+1), test both neighbors of the real minimum."""
    slope = price(1) - price(0)
    root = isqrt(work // (slope * ratio))

    def bound(q):
        return price(q) + Fraction(work, ratio * (q + 1))

    q = min((max(0, root - 1), root), key=bound)
    assert bound(q) <= bound(q + 1) and (q == 0 or bound(q) < bound(q - 1))
    return bound(q)


def threshold(work, price, goal, ratio):
    assert optimum(work, price, ratio) < goal <= optimum(work, price, ratio - 1)
    print(f"work = {work}, target = {goal}, minimum ratio = {ratio}")


def main():
    small = full(2**32, 137, 118)
    assert equal(2**29, 2**22, small) < Fraction(1, 32)
    assert small(2**24) + Fraction(2**22, 2**34 + 1) < TEN
    assert optimum(2**22, full(2**32, 137, 127)) >= TEN
    strong = full(2**32, 137, 128)
    for cap, delta in [(9385652786, -1), (18842781519, 1)]:
        assert equal(cap, 2**22, strong) < TEN <= equal(cap + delta, 2**22, strong)
    threshold(2**22, small, TEN, 910)
    forty = full(2**64, 137, 190)
    assert TEN <= optimum(2**40, forty) <= equal(2**50, 2**40, forty) < Fraction(1, 256)
    threshold(2**40, forty, TEN, 7)
    hundred = full(2**100, 177, 214)
    assert optimum(2**100, hundred) >= 1
    threshold(2**100, hundred, HALF, 2649977380797)
    for exponent, factor, goal in [(118, 2**15, Fraction(28, 100)), (107, 44, HALF)]:
        assert charge(2**106, 2**129, factor * 2**100, 137, exponent) + Fraction(2**100, 2**106 + 1) < goal
    assert optimum(2**100, lambda q: charge(q, 2**129, 45 * 2**100, 137, 107)) >= HALF


if __name__ == "__main__":
    main()
