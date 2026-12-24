import itertools
import unittest
from fractions import Fraction
from math import factorial

from cayleydiamlab.core import (
    bfs_distances,
    cycles,
    diameter_achievers,
    diameter_formula,
    distance_distribution,
    epsilon,
    excess_from_counts,
    generator_count,
    generators,
    greedy_descent,
    hub_routing,
    internal_cycle_counts,
    mean_distance,
    mean_unrestricted,
    part_of,
    part_types,
    splits,
    word_length,
)


class TestPartTypes(unittest.TestCase):
    def test_counts_orders_2_to_8_total_58(self):
        counts = [len(part_types(n)) for n in range(2, 9)]
        self.assertEqual(counts, [1, 2, 4, 6, 10, 14, 21])
        self.assertEqual(sum(counts), 58)

    def test_types_are_sorted_partitions_with_at_least_two_parts(self):
        for n in range(2, 10):
            for parts in part_types(n):
                self.assertEqual(sum(parts), n)
                self.assertGreaterEqual(len(parts), 2)
                self.assertEqual(list(parts), sorted(parts))

    def test_generator_count_formula(self):
        for n in range(2, 9):
            for parts in part_types(n):
                self.assertEqual(len(generators(parts)), generator_count(parts))

    def test_generators_are_cross_part_only(self):
        for parts in [(2, 2, 2), (1, 7), (3, 5)]:
            po = part_of(parts)
            for i, j in generators(parts):
                self.assertNotEqual(po[i], po[j])


class TestDiameterFormula(unittest.TestCase):
    def test_epsilon_cases(self):
        self.assertEqual(epsilon((2, 2, 2)), 1)
        self.assertEqual(epsilon((2, 2, 3)), 1)
        self.assertEqual(epsilon((3, 3, 3)), 1)
        self.assertEqual(epsilon((2, 2, 2, 2, 2)), 1)  # k = 5 odd
        self.assertEqual(epsilon((2, 2, 2, 2)), 0)     # k even
        self.assertEqual(epsilon((2, 2, 4)), 0)        # a part of size 4
        self.assertEqual(epsilon((1, 2, 3)), 0)        # a part of size 1
        self.assertEqual(epsilon((3, 3)), 0)

    def test_diameter_matches_bfs_all_types_up_to_7(self):
        for n in range(2, 8):
            for parts in part_types(n):
                dist = bfs_distances(parts)
                self.assertEqual(max(dist.values()), diameter_formula(parts), parts)

    def test_diameter_matches_bfs_selected_order_8_and_9(self):
        for parts in [(1, 7), (4, 4), (2, 2, 2, 2), (2, 3, 3), (3, 3, 3)]:
            dist = bfs_distances(parts)
            self.assertEqual(max(dist.values()), diameter_formula(parts), parts)

    def test_complete_graph_diameter_is_n_minus_1(self):
        for n in range(2, 9):
            self.assertEqual(diameter_formula((1,) * n), n - 1)


class TestWordLength(unittest.TestCase):
    def test_excess_from_counts(self):
        self.assertEqual(excess_from_counts([0, 0, 0]), 0)
        self.assertEqual(excess_from_counts([1, 0]), 2)
        self.assertEqual(excess_from_counts([1, 1]), 2)   # paired across parts
        self.assertEqual(excess_from_counts([2, 0]), 4)   # same part: no pairing
        self.assertEqual(excess_from_counts([2, 2]), 4)
        self.assertEqual(excess_from_counts([3, 1]), 6)
        self.assertEqual(excess_from_counts([1, 1, 1]), 4)  # one pair + one alone
        self.assertEqual(excess_from_counts([1, 1, 1, 1]), 4)

    def test_word_length_matches_bfs_every_permutation(self):
        for parts in [(2, 2, 2), (3, 3), (1, 6), (2, 2, 3), (4, 4)]:
            dist = bfs_distances(parts)
            for p, d in dist.items():
                self.assertEqual(word_length(p, parts), d, (parts, p))

    def test_identity_and_generators(self):
        parts = (2, 3, 3)
        self.assertEqual(word_length(tuple(range(8)), parts), 0)
        for i, j in generators(parts):
            p = list(range(8))
            p[i], p[j] = p[j], p[i]
            self.assertEqual(word_length(tuple(p), parts), 1)

    def test_internal_transpositions_all_parts(self):
        # (2,2,2): swap inside every part -> base 3 + excess 4 = diameter 7.
        self.assertEqual(word_length((1, 0, 3, 2, 5, 4), (2, 2, 2)), 7)
        # (3,3,3): a 3-cycle inside every part -> base 6 + excess 4 = 10.
        p = (1, 2, 0, 4, 5, 3, 7, 8, 6)
        self.assertEqual(word_length(p, (3, 3, 3)), 10)

    def test_parity(self):
        # Every generator is odd, so word length parity = permutation parity.
        parts = (2, 2, 3)
        for p in itertools.permutations(range(7)):
            self.assertEqual(word_length(p, parts) % 2,
                             (7 - len(cycles(p))) % 2)

    def test_internal_cycle_counts(self):
        self.assertEqual(internal_cycle_counts((1, 0, 3, 2, 4, 5), (2, 2, 2)),
                         [1, 1, 0])
        # A cycle touching two parts is not internal.
        self.assertEqual(internal_cycle_counts((2, 1, 0, 3, 4, 5), (2, 2, 2)),
                         [0, 0, 0])


class TestCensusStatistics(unittest.TestCase):
    def test_distribution_sums_to_factorial(self):
        for parts in [(2, 2, 2), (3, 5)]:
            dist = bfs_distances(parts)
            self.assertEqual(sum(distance_distribution(dist).values()),
                             factorial(sum(parts)))

    def test_unique_diameter_achiever_222(self):
        dist = bfs_distances((2, 2, 2))
        diam, achievers = diameter_achievers(dist)
        self.assertEqual(diam, 7)
        self.assertEqual(achievers, [(1, 0, 3, 2, 5, 4)])

    def test_mean_all_singletons_is_unrestricted(self):
        dist = bfs_distances((1,) * 7)
        self.assertEqual(mean_distance(dist), mean_unrestricted(7))
        self.assertEqual(mean_unrestricted(7), Fraction(617, 140))

    def test_mean_excess_positive_when_a_part_has_size_at_least_2(self):
        for parts in [(1, 7), (4, 4), (2, 2, 2, 2)]:
            dist = bfs_distances(parts)
            self.assertGreater(mean_distance(dist), mean_unrestricted(8))


class TestHeuristics(unittest.TestCase):
    def test_hub_routing_never_beats_optimum_and_is_even_over(self):
        parts = (2, 2, 3)
        dist = bfs_distances(parts)
        for p, d in dist.items():
            over = hub_routing(p, parts) - d
            self.assertGreaterEqual(over, 0)
            self.assertEqual(over % 2, 0)

    def test_greedy_descent_never_beats_optimum(self):
        parts = (2, 2, 2)
        dist = bfs_distances(parts)
        for p, d in dist.items():
            g = greedy_descent(p, parts)
            self.assertIsNotNone(g)
            self.assertGreaterEqual(g, d)

    def test_greedy_internal_tiebreak_is_optimal_census(self):
        for parts in [(2, 2, 2), (3, 3)]:
            dist = bfs_distances(parts)
            for p, d in dist.items():
                self.assertEqual(greedy_descent(p, parts, tie="internal"), d)

    def test_greedy_lexicographic_tiebreak_wanders(self):
        parts = (2, 2, 2)
        dist = bfs_distances(parts)
        overs = [greedy_descent(p, parts, tie="lexicographic") - d
                 for p, d in dist.items()]
        self.assertGreater(max(overs), 0)
        self.assertTrue(all(o % 2 == 0 for o in overs))


class TestSplits(unittest.TestCase):
    def test_splits_add_generators(self):
        for parts in part_types(8):
            for sp in splits(parts):
                self.assertEqual(sum(sp), 8)
                self.assertGreater(generator_count(sp), generator_count(parts))

    def test_split_never_increases_diameter_formula(self):
        for n in range(3, 11):
            for parts in part_types(n):
                for sp in splits(parts):
                    self.assertLessEqual(diameter_formula(sp),
                                         diameter_formula(parts))


if __name__ == "__main__":
    unittest.main()
