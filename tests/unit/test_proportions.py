"""Reference values cross-checked against scipy.stats / statsmodels."""

import itertools
import math

import pytest

from verdict.stats.proportions import (
    bootstrap_diff,
    family_p_values,
    fisher_exact,
    wilson_interval,
)


class TestWilson:
    def test_known_value(self):
        lo, hi = wilson_interval(8, 10)
        assert lo == pytest.approx(0.4902, abs=1e-4)
        assert hi == pytest.approx(0.9433, abs=1e-4)

    def test_all_pass_stays_in_bounds(self):
        lo, hi = wilson_interval(10, 10)
        assert hi == 1.0
        assert lo == pytest.approx(0.7225, abs=1e-4)

    def test_zero_of_n(self):
        lo, hi = wilson_interval(0, 20)
        assert lo == 0.0
        assert 0.0 < hi < 0.2

    def test_empty(self):
        assert wilson_interval(0, 0) == (0.0, 1.0)

    def test_invalid(self):
        with pytest.raises(ValueError):
            wilson_interval(5, 3)


class TestFisher:
    @pytest.mark.parametrize(
        "table,expected",
        [
            ((10, 0, 4, 6), 0.010836),
            ((3, 1, 1, 3), 0.485714),
            ((8, 2, 1, 5), 0.034965),
            ((5, 5, 5, 5), 1.0),
        ],
    )
    def test_matches_scipy(self, table, expected):
        assert fisher_exact(*table) == pytest.approx(expected, abs=1e-5)

    def test_symmetric_in_direction(self):
        assert fisher_exact(10, 0, 4, 6) == pytest.approx(fisher_exact(4, 6, 10, 0))

    def test_degenerate(self):
        assert fisher_exact(0, 0, 0, 0) == 1.0
        assert fisher_exact(10, 0, 10, 0) == 1.0


class TestBootstrapDiff:
    def test_identical_sides(self):
        p, lo, hi = bootstrap_diff([True] * 10, [True] * 10)
        assert (p, lo, hi) == (1.0, 0.0, 0.0)

    def test_clear_drop_is_significant(self):
        p, lo, hi = bootstrap_diff([True] * 95 + [False] * 5, [True] * 60 + [False] * 40)
        assert p < 0.01
        assert hi < 0

    def test_deterministic_with_seed(self):
        a, b = [True, False] * 20, [True, True, False] * 13
        assert bootstrap_diff(a, b, seed=7) == bootstrap_diff(a, b, seed=7)


class TestFamilyPValues:
    """Many cases are tested at once; one of them looks bad. Chance, or a real fall?"""

    def test_a_single_table_keeps_its_p_value(self):
        assert family_p_values([(5, 0, 0, 5)]) == pytest.approx([fisher_exact(5, 0, 0, 5)])

    def test_cases_that_cannot_look_bad_do_not_dilute_a_real_fall(self):
        # 61 cases passed every run on both sides. Bonferroni would give 62 * 0.0079 = 0.49.
        p = family_p_values([(5, 0, 0, 5)] + [(5, 0, 5, 0)] * 61)
        assert p[0] == pytest.approx(2 / 252)
        assert p[1:] == [1.0] * 61

    def test_shaky_cases_do(self):
        # 40 cases with 5 failures in 10 runs could each split 5-0 by chance.
        p = family_p_values([(5, 0, 0, 5)] + [(3, 2, 2, 3)] * 40)
        assert p[0] == pytest.approx(1 - (1 - 2 / 252) ** 41)

    def test_matches_counting_every_outcome(self):
        tables = [(4, 0, 1, 3), (3, 1, 2, 2), (4, 0, 3, 1)]

        def splits(a, b, c, d):
            """(probability, p-value) of every table with the same margins."""
            r1, r2, c1 = a + b, c + d, a + c
            total = math.comb(r1 + r2, c1)
            for x in range(max(0, c1 - r2), min(r1, c1) + 1):
                weight = math.comb(r1, x) * math.comb(r2, c1 - x) / total
                yield weight, fisher_exact(x, r1 - x, c1 - x, r2 - c1 + x)

        for got, table in zip(family_p_values(tables), tables):
            observed = fisher_exact(*table)
            by_hand = sum(
                math.prod(w for w, _ in combo)
                for combo in itertools.product(*(list(splits(*t)) for t in tables))
                if min(p for _, p in combo) <= observed * (1 + 1e-9)
            )
            assert got == pytest.approx(by_hand)

    def test_empty(self):
        assert family_p_values([]) == []
        assert family_p_values([(0, 0, 0, 0)]) == [1.0]
