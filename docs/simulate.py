"""How often the 95% intervals contain the true value, on invented data. Run: python docs/simulate.py [repeats]

Every repeat draws new items, a new judge's answers and a new sample for people, then runs the same code as 'jeoul report'.
"""

import random
import sys

from jeoul.analyse import _done, bias, compare, drawn_at_random, estimates
from jeoul.data import Row


def items(rng, size, rate, sens, spec, system=""):
    out = []
    for i in range(size):
        good = rng.random() < rate
        judged = rng.random() < (sens if good else 1 - spec)
        out.append((Row(i, str(i), system, "", "1" if judged else "0", None), "1" if good else "0"))
    return out


def label(rng, pairs, n):
    for k in rng.sample(range(len(pairs)), n):
        pairs[k][0].human = pairs[k][1]
    return [r for r, _ in pairs]


def by_ai(rng, pairs, n):
    """Half of the labels in each AI label."""
    for x in "01":
        own = [p for p in pairs if p[0].ai == x]
        for r, truth in rng.sample(own, min(n // 2, len(own))):
            r.human = truth
        for r, _ in own:
            r.stratum = x
    return [r for r, _ in pairs]


def inside(d, truth):
    return d["low"] <= truth <= d["high"]


def table(name, hits, widths, repeats):
    cells = ", ".join(f"{k} {100 * v / repeats:.1f}% (width {widths[k] / repeats:.3f})" for k, v in hits.items())
    print(f"{name}: {cells}", flush=True)


def shares(name, repeats, size, n, rate, sens, spec, strata=False, seed=1):
    rng = random.Random(seed)
    hits, widths = {}, {}
    for _ in range(repeats):
        rows = (by_ai if strata else label)(rng, items(rng, size, rate, sens, spec), n)
        for k, d in estimates(rows, "1", True).items():
            if d or not strata:
                hits[k] = hits.get(k, 0) + bool(d and inside(d, rate))
                widths[k] = widths.get(k, 0) + (d["high"] - d["low"] if d else 0)
    table(name, hits, widths, repeats)
    return {k: v / repeats for k, v in hits.items()}


def scores(name, repeats, size, n, skewed, seed=1):
    rng = random.Random(seed)
    hits, widths = {}, {}
    for _ in range(repeats):
        pairs = []
        for i in range(size):
            y = rng.expovariate(1) if skewed else rng.gauss(1, 1)
            pairs.append((Row(i, str(i), "", "", repr(0.8 * y + 0.7 + rng.gauss(0, 0.4)), None), repr(y)))
        for k, d in estimates(label(rng, pairs, n), None, False).items():
            if d:
                hits[k] = hits.get(k, 0) + inside(d, 1)
                widths[k] = widths.get(k, 0) + d["high"] - d["low"]
    table(name, hits, widths, repeats)
    return {k: v / repeats for k, v in hits.items()}


def systems(name, repeats, size, n, rate_a, rate_b, spec_a, spec_b, paired, seed=1):
    """Two systems on the same items. When paired, the truth and the judge's errors also depend on how hard the item is."""
    rng = random.Random(seed)
    hits, widths, wrong = {}, {}, 0
    for _ in range(repeats):
        a, b = [], []
        for i in range(size):
            hard, u, v = rng.random(), rng.random(), rng.random()
            for out, sys_, rate, spec in ((a, "A", rate_a, spec_a), (b, "B", rate_b, spec_b)):
                good = (hard if u < 0.5 and paired else rng.random()) < rate
                judged = (v if u < 0.7 and paired else rng.random()) < (0.9 if good else 1 - spec)
                out.append((Row(i, str(i), sys_, "", "1" if judged else "0", None), "1" if good else "0"))
        picks = rng.sample(range(size), n)
        for k in picks:
            a[k][0].human = a[k][1]
        for k in picks if paired else rng.sample(range(size), n):
            b[k][0].human = b[k][1]
        ra, rb = [r for r, _ in a], [r for r, _ in b]
        c = compare(ra, rb, "1", estimates(ra, "1", True), estimates(rb, "1", True))
        assert c["how"] == ("paired" if paired else "separate")
        extra = (0.9 * rate_a + (1 - spec_a) * (1 - rate_a) - rate_a) - (0.9 * rate_b + (1 - spec_b) * (1 - rate_b) - rate_b)
        for k, truth in (("naive", rate_a - rate_b), ("corrected", rate_a - rate_b), ("favour", extra)):
            hits[k] = hits.get(k, 0) + inside(c[k], truth)
            widths[k] = widths.get(k, 0) + c[k]["high"] - c[k]["low"]
        wrong += c["naive"]["low"] > 0
    table(name, hits, widths, repeats)
    print(f"  the uncorrected scores called A clearly better in {100 * wrong / repeats:.1f}%")
    return {k: v / repeats for k, v in hits.items()}


def leaning(repeats, seed=1):
    rng = random.Random(seed)
    hit = 0
    for _ in range(repeats):
        rows = label(rng, items(rng, 1000, 0.6, 0.95, 0.8), 100)
        hit += inside(bias(rows, "1"), 0.95 * 0.6 + 0.2 * 0.4 - 0.6)
    print(f"judge's lean, 1000 items, 100 labels: {100 * hit / repeats:.1f}%")
    return hit / repeats


def alarms(repeats, seed=1):
    """How often the check speaks up on a truly random sample, and on one that took doubtful items or the top of a file."""
    rng = random.Random(seed)
    false = first = most = 0
    for _ in range(repeats):
        pairs = items(rng, 1000, 0.3, 0.9, 0.9)
        rows = label(rng, pairs, 100)
        false += drawn_at_random({"": rows}, "binary", ["1"])["worst"]["p_adjusted"] < 0.01
        for r in _done(rows):
            r.human = None
        for r, t in pairs[:100]:
            r.human = t
        first += drawn_at_random({"": rows}, "binary", ["1"])["worst"]["p_adjusted"] < 0.001
        for r in _done(rows):
            r.human = None
        for r, t in rng.choices(pairs, weights=[2.5 if r.ai == "1" else 1 for r, _ in pairs], k=100):
            r.human = t
        most += drawn_at_random({"": rows}, "binary", ["1"])["worst"]["p_adjusted"] < 0.001
    print(f"random check, 1000 items, 100 labels: warned on {100 * false / repeats:.1f}% of random samples, refused {100 * first / repeats:.1f}% of samples from the top of the file "
          f"and {100 * most / repeats:.1f}% of samples with AI-positive items 2.5 times as likely")


def main(repeats):
    shares("share 60%, judge 90% and 70%, 2000 items, 200 labels", repeats, 2000, 200, 0.6, 0.9, 0.7)
    shares("share 60%, judge 90% and 70%, 2000 items, 40 labels", repeats, 2000, 40, 0.6, 0.9, 0.7)
    shares("share 5%, judge 80% and 95%, 2000 items, 200 labels", repeats, 2000, 200, 0.05, 0.8, 0.95)
    shares("share 5%, judge 80% and 95%, 2000 items, 200 labels by AI label", repeats, 2000, 200, 0.05, 0.8, 0.95, strata=True)
    shares("share 90%, judge 99% and 97%, 2000 items, 100 labels", repeats, 2000, 100, 0.9, 0.99, 0.97)
    shares("share 95%, judge no better than chance, 600 items, 30 labels", repeats, 600, 30, 0.95, 0.5, 0.5)
    shares("share 5%, judge 30% and 40%, worse than chance, 600 items, 60 labels", repeats, 600, 60, 0.05, 0.3, 0.4)
    scores("scores, bell-shaped, 1000 items, 50 labels", repeats, 1000, 50, False)
    scores("scores, skewed, 1000 items, 50 labels", repeats, 1000, 50, True)
    systems("two systems, both 60%, judge kinder to A, same items, 150 labels each", repeats, 600, 150, 0.6, 0.6, 0.65, 0.9, True)
    systems("two systems, both 60%, judge kinder to A, separate samples, 150 labels each", repeats, 600, 150, 0.6, 0.6, 0.65, 0.9, False)
    systems("two systems, 95% and 90%, judge almost perfect, same items, 60 labels each", repeats, 600, 60, 0.95, 0.9, 0.98, 0.98, True)
    leaning(repeats)
    alarms(repeats)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
