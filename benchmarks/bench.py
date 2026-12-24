"""Benchmark / census tables for cayleydiam-lab.

Run:  python3 -m benchmarks.bench
All numbers exact (integers / Fractions); floats only as ~ approximations.
"""

import time
from collections import Counter
from fractions import Fraction
from math import factorial

from cayleydiamlab.core import (
    bfs_distances,
    cycle_profile,
    cycles,
    diameter_achievers,
    diameter_formula,
    epsilon,
    generator_count,
    greedy_descent,
    hub_routing,
    internal_cycle_counts,
    mean_distance,
    mean_unrestricted,
    part_types,
    splits,
    word_length,
)

_CACHE = {}


def dist(parts):
    if parts not in _CACHE:
        _CACHE[parts] = bfs_distances(parts)
    return _CACHE[parts]


def table1_census_58_types():
    print("== 1. Census: all 58 part types of orders 2..8 ==")
    total_types = 0
    total_perms = 0
    bad_diam = 0
    bad_word = 0
    for n in range(2, 9):
        types = part_types(n)
        total_types += len(types)
        for parts in types:
            d = dist(parts)
            total_perms += len(d)
            if max(d.values()) != diameter_formula(parts):
                bad_diam += 1
            for p, dd in d.items():
                if word_length(p, parts) != dd:
                    bad_word += 1
        print(f"  n={n}: {len(types)} types, {factorial(n)} perms each")
    print(f"  total {total_types} types, {total_perms} (type, perm) pairs; "
          f"diameter-formula mismatches {bad_diam}, "
          f"word-length-formula mismatches {bad_word}")


def table2_epsilon_boundary():
    print("== 2. The epsilon term and its boundary ==")
    for parts in [(2, 2, 2), (2, 2, 3), (2, 3, 3), (3, 3, 3),
                  (2, 2, 2, 2), (2, 2, 4), (1, 2, 3), (3, 3, 4),
                  (2, 2, 2, 2, 2), (3, 3, 3, 3, 3)]:
        n = sum(parts)
        base = n - 1 + max(parts) // 2
        print(f"  {parts}: n={n} k={len(parts)} A={max(parts)} "
              f"eps={epsilon(parts)} diam={diameter_formula(parts)} "
              f"(without eps {base})")


def table3_order8_tradeoff():
    print("== 3. Order 8: generators vs diameter vs mean distance ==")
    rows = []
    for parts in part_types(8):
        d = dist(parts)
        diam, achievers = diameter_achievers(d)
        rows.append((generator_count(parts), parts, diam,
                     mean_distance(d), len(achievers)))
    for gens, parts, diam, mean, nach in sorted(rows):
        print(f"  {str(parts):24s} |S|={gens:2d} diam={diam:2d} "
              f"mean={mean} ~{float(mean):.4f} achievers={nach}")
    pareto = []
    for gens, parts, diam, mean, nach in sorted(rows):
        if all(not (g2 <= gens and dm2 <= diam and (g2, dm2) != (gens, diam))
               for g2, _, dm2, _, _ in rows):
            pareto.append((parts, gens, diam))
    print(f"  Pareto frontier (|S|, diameter): {pareto}")


def table4_excess_distribution():
    print("== 4. Excess over unrestricted n - #cycles ==")
    for parts in [(2, 2, 2), (3, 3, 3), (2, 2, 2, 2), (4, 4), (3, 5), (1, 7)]:
        d = dist(parts)
        n = sum(parts)
        exc = Counter(dd - (n - len(cycles(p))) for p, dd in d.items())
        print(f"  {parts}: {sorted(exc.items())}  "
              f"(total {sum(exc.values())})")


def table5_internal_counts_determine_excess():
    print("== 5. Excess is a function of internal-cycle counts alone ==")
    for parts in [(4, 4), (3, 5), (2, 6), (3, 3, 3), (2, 2, 2, 2)]:
        d = dist(parts)
        n = sum(parts)
        by = {}
        for p, dd in d.items():
            counts = tuple(sorted(internal_cycle_counts(p, parts), reverse=True))
            by.setdefault(counts, Counter())[dd - (n - len(cycles(p)))] += 1
        summary = {k: dict(v) for k, v in sorted(by.items())}
        print(f"  {parts}: {summary}")


def table6_achiever_profiles():
    print("== 6. Diameter achievers: cycle profiles ==")
    for parts in [(2, 2, 2), (3, 3, 3), (2, 2, 2, 2), (4, 4), (1, 7), (3, 5)]:
        d = dist(parts)
        diam, achievers = diameter_achievers(d)
        profiles = Counter(cycle_profile(p, parts) for p in achievers)
        print(f"  {parts}: diam={diam} achievers={len(achievers)} "
              f"({Fraction(len(achievers), len(d))} of perms) "
              f"profiles={profiles.most_common()}")


def table7_heuristics():
    print("== 7. Heuristics vs optimal (over = heuristic - optimal) ==")
    for parts in [(2, 2, 2), (3, 3), (2, 2, 3), (1, 7), (4, 4), (3, 3, 3)]:
        d = dist(parts)
        hub = Counter(hub_routing(p, parts) - dd for p, dd in d.items())
        print(f"  hub    {parts}: {sorted(hub.items())}")
    for tie in ["internal", "lexicographic"]:
        for parts in [(2, 2, 2), (3, 3), (2, 2, 3)]:
            d = dist(parts)
            greedy = Counter()
            stuck = 0
            for p, dd in d.items():
                g = greedy_descent(p, parts, tie=tie)
                if g is None:
                    stuck += 1
                else:
                    greedy[g - dd] += 1
            print(f"  greedy-{tie} {parts}: {sorted(greedy.items())} "
                  f"stuck={stuck}")


def table8_splits():
    print("== 8. Splitting a part (order 8): more generators, shorter words ==")
    rows = []
    for parts in part_types(8):
        d0 = dist(parts)
        for sp in splits(parts):
            d1 = dist(sp)
            rows.append((parts, sp,
                         generator_count(sp) - generator_count(parts),
                         max(d0.values()) - max(d1.values()),
                         mean_distance(d0) - mean_distance(d1)))
    print(f"  split edges {len(rows)}; diameter-drop distribution "
          f"{dict(sorted(Counter(r[3] for r in rows).items()))}")
    print(f"  (added generators, diameter drop): "
          f"{sorted(Counter((r[2], r[3]) for r in rows).items())}")
    biggest = max(rows, key=lambda r: r[4])
    smallest = min((r for r in rows if r[4] > 0), key=lambda r: r[4])
    print(f"  largest mean drop {biggest[0]} -> {biggest[1]}: {biggest[4]} "
          f"~{float(biggest[4]):.4f} (+{biggest[2]} generators)")
    print(f"  smallest positive mean drop {smallest[0]} -> {smallest[1]}: "
          f"{smallest[4]} (+{smallest[2]} generators)")
    print(f"  splits with zero mean drop: {sum(1 for r in rows if r[4] == 0)}")


def table9_mean_excess():
    print("== 9. Mean distance vs unrestricted mean n - H_n ==")
    for parts in [(1, 7), (2, 6), (3, 5), (4, 4), (2, 2, 2, 2),
                  (1,) * 8, (2, 2, 2), (3, 3, 3)]:
        d = dist(parts)
        n = sum(parts)
        mean = mean_distance(d)
        print(f"  {str(parts):24s} mean={mean} ~{float(mean):.4f} "
              f"unrestricted={mean_unrestricted(n)} "
              f"mean excess={mean - mean_unrestricted(n)} "
              f"~{float(mean - mean_unrestricted(n)):.4f}")


def table10_beyond_bfs():
    print("== 10. Beyond BFS range: formula predictions (not BFS-verified) ==")
    # Epsilon family (k odd, parts in {2,3}): one internal cycle per part
    # has word length (n - k) + (k + 1) = n + 1, exactly the predicted
    # diameter -- the epsilon term is attained by this candidate.
    for parts in [(2, 2, 2, 2, 2), (3, 3, 3, 3, 3), (2, 3, 2, 3, 2),
                  (3,) * 7, (2,) * 9]:
        p = []
        start = 0
        for a in parts:
            p.extend(start + (i + 1) % a for i in range(a))
            start += a
        print(f"  {parts}: predicted diameter {diameter_formula(parts)}, "
              f"one-internal-cycle-per-part candidate word length "
              f"{word_length(tuple(p), parts)}")


def main():
    t0 = time.time()
    table1_census_58_types()
    table2_epsilon_boundary()
    table3_order8_tradeoff()
    table4_excess_distribution()
    table5_internal_counts_determine_excess()
    table6_achiever_profiles()
    table7_heuristics()
    table8_splits()
    table9_mean_excess()
    table10_beyond_bfs()
    print(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
