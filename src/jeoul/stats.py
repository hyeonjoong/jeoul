"""The arithmetic. Every interval here is a 95% interval."""

from __future__ import annotations

import math
from collections import defaultdict

Z = 1.959963984540054


def wilson(x: float, n: float) -> tuple[float, float]:
    """Wilson score interval for a proportion. Without data it is the whole range."""
    if n <= 0:
        return 0.0, 1.0
    mid = (x + Z * Z / 2) / (n + Z * Z)
    half = Z / (n + Z * Z) * math.sqrt(max(0.0, x * (n - x) / n) + Z * Z / 4)
    return max(0.0, mid - half), min(1.0, mid + half)


def _t_inside(t: float, df: int) -> float:
    """P(-t < T < t) for a whole number of degrees of freedom (finite series, Abramowitz and Stegun 26.7.3 and 26.7.4)."""
    a = math.atan(t / math.sqrt(df))
    s, c = math.sin(a), math.cos(a)
    if df % 2:
        term = total = c if df > 1 else 0.0
        for k in range(3, df - 1, 2):
            term *= c * c * (k - 1) / k
            total += term
        return 2 / math.pi * (a + s * total)
    term = total = 1.0
    for k in range(2, df - 1, 2):
        term *= c * c * (k - 1) / k
        total += term
    return s * total


def t95(df: int) -> float:
    """The multiplier for a 95% interval from Student's t."""
    if df < 1:
        raise ValueError("no degrees of freedom")
    if df > 2000:
        return Z
    low, high = 1.9, 13.0
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if _t_inside(mid, df) < 0.95 else (low, mid)
    return high


def mean(v) -> float:
    return math.fsum(v) / len(v)


def cov(a, b) -> float:
    ma, mb = mean(a), mean(b)
    return math.fsum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True)) / (len(a) - 1)


def by_cells(cells: list[tuple[int, int, int, float]]) -> dict:
    """Rate of a population split into cells, from (all items, labelled items, labelled and positive, rate to assume if none is labelled).

    The point is the sum of each cell's share times its rate. The interval joins the cells' Wilson intervals by the
    square-and-add rule (Newcombe), plus a term for the shares themselves being a sample. A cell without labels counts
    with the interval 0 to 1.
    """
    total = sum(c[0] for c in cells)
    parts = []
    for size, n, x, assumed in cells:
        low, high = wilson(x, n)
        parts.append((size / total, x / n if n else assumed, low, high))
    p = math.fsum(w * r for w, r, _, _ in parts)
    shares = Z * Z * math.fsum(w * (r - p) ** 2 for w, r, _, _ in parts) / total
    down = math.sqrt(math.fsum((w * (r - low)) ** 2 for w, r, low, _ in parts) + shares)
    up = math.sqrt(math.fsum((w * (high - r)) ** 2 for w, r, _, high in parts) + shares)
    return {"value": p, "low": max(0.0, p - down), "high": min(1.0, p + up), "shares": shares}


def two_phase(strata: list[tuple[list[float], list[float], list[float]]], tuned: bool = True, discrete: bool = False) -> dict:
    """Mean of human scores from (AI scores of all items, AI scores of labelled items, human scores of labelled items) per stratum.

    The human mean of the sample, moved by weight times (AI mean of all items minus AI mean of the sample). The weight is
    the one with the smallest estimated variance, kept between 0 and 1 (PPI++); with tuned=False it is 0, which is the
    human sample alone. discrete=True adds one unit to the sum of squares, so that a small sample without a single error
    does not get an interval of zero width.
    """
    total = sum(len(s[0]) for s in strata)
    n = sum(len(s[1]) for s in strata)
    if any(len(s[1]) < 2 for s in strata):
        raise ValueError("a stratum has fewer than 2 human labels")
    rows = [(len(a) / total, 1 / len(f) - 1 / len(a), a, f, y) for a, f, y in strata]
    weight = 0.0
    if tuned:
        spread = math.fsum(w * w * k * cov(f, f) for w, k, _, f, _ in rows)
        weight = min(1.0, max(0.0, math.fsum(w * w * k * cov(f, y) for w, k, _, f, y in rows) / spread)) if spread > 0 else 0.0
    value = math.fsum(w * (mean(y) + weight * (mean(a) - mean(f))) for w, _, a, f, y in rows)
    extra = 1.0 / len(rows) if discrete else 0.0
    sampling = 0.0
    spread_y = 0.0
    for w, k, _, f, y in rows:
        rest = [b - weight * a for a, b in zip(f, y, strict=True)]
        sampling += w * w * k * (cov(rest, rest) + extra / (len(y) - 1))
        spread_y += w * (cov(y, y) + (mean(y) - value) ** 2)
    df = max(1, n - len(rows) - (1 if tuned and weight > 0 else 0))
    t = t95(df)
    half = t * math.sqrt(sampling + spread_y / total)
    return {"value": value, "low": value - half, "high": value + half, "weight": weight, "shares": t * t * spread_y / total}


def ppi(unlabelled: list[float], f: list[float], y: list[float]) -> dict:
    """Prediction-powered mean as first published (Angelopoulos et al. 2023): AI mean of the unlabelled items plus the mean error on the labelled ones."""
    rest = [b - a for a, b in zip(f, y, strict=True)]
    value = mean(unlabelled) + mean(rest)
    half = Z * math.sqrt(cov(unlabelled, unlabelled) / len(unlabelled) + cov(rest, rest) / len(rest))
    return {"value": value, "low": value - half, "high": value + half}


def rogan_gladen(x: int, n: int, true_pos: int, pos: int, true_neg: int, neg: int) -> dict | None:
    """Rogan and Gladen's estimate with the Lang and Reiczigel interval, as written out by Lee et al. (arXiv 2511.21140, equations 5 to 8).

    x of n items were judged positive; the judge was right on true_pos of pos and true_neg of neg. None if the judge is
    no better than chance, because the correction then divides by zero or less.
    """
    if not (n and pos and neg):
        return None
    p, q1, q0 = x / n, true_pos / pos, true_neg / neg
    if q0 + q1 - 1 <= 0:
        return None
    value = (p + q0 - 1) / (q0 + q1 - 1)
    big = n + Z * Z
    p, m0, m1 = (x + Z * Z / 2) / big, neg + 2, pos + 2
    q0, q1 = (true_neg + 1) / m0, (true_pos + 1) / m1
    gain = q0 + q1 - 1
    if gain <= 0:
        return None
    mid = (p + q0 - 1) / gain
    v0, v1 = q0 * (1 - q0) / m0, q1 * (1 - q1) / m1
    shift = 2 * Z * Z * (-(1 - mid) * v0 + mid * v1)
    half = Z * math.sqrt(p * (1 - p) / big + (1 - mid) ** 2 * v0 + mid**2 * v1) / gain
    clip = lambda v: min(1.0, max(0.0, v))  # noqa: E731
    return {"value": clip(value), "raw": value, "low": clip(mid + shift - half), "high": clip(mid + shift + half)}


def weighted_mean(strata: list[tuple[int, list[float]]], discrete: bool = False) -> dict:
    """Mean over strata given as (all items, values of the labelled ones)."""
    total = sum(s[0] for s in strata)
    value = math.fsum(size / total * mean(v) for size, v in strata)
    if any(len(v) < 2 for _, v in strata):
        return {"value": value, "low": None, "high": None}
    extra = 1.0 / len(strata) if discrete else 0.0
    var = math.fsum((size / total) ** 2 * (cov(v, v) + extra / (len(v) - 1)) / len(v) for size, v in strata)
    half = t95(sum(len(v) for _, v in strata) - len(strata)) * math.sqrt(var)
    return {"value": value, "low": value - half, "high": value + half}


def difference(a: dict, b: dict) -> dict:
    """Interval of a minus b for independent estimates, by the square-and-add rule."""
    d = a["value"] - b["value"]
    return {"value": d, "low": d - math.hypot(a["value"] - a["low"], b["high"] - b["value"]), "high": d + math.hypot(a["high"] - a["value"], b["value"] - b["low"])}


def kappa(rows: list[tuple[str, str, float]]) -> float | None:
    """Cohen's kappa from (one label, other label, weight). None if both used a single label."""
    total = math.fsum(w for _, _, w in rows)
    a: dict[str, float] = defaultdict(float)
    b: dict[str, float] = defaultdict(float)
    for x, y, w in rows:
        a[x] += w / total
        b[y] += w / total
    chance = math.fsum(a[x] * b[x] for x in list(a) if x in b)
    same = math.fsum(w for x, y, w in rows if x == y) / total
    return None if chance > 1 - 1e-12 else (same - chance) / (1 - chance)


def drawn_z(strata: list[tuple[list[float], list[float]]]) -> float | None:
    """How far the labelled items' total is from what random picking gives, in standard errors. Takes (all values, labelled values)."""
    gap = var = 0.0
    for everyone, picked in strata:
        size, n = len(everyone), len(picked)
        if size < 2 or not n:
            continue
        m = mean(everyone)
        gap += math.fsum(picked) - n * m
        var += n * (size - n) / size * cov(everyone, everyone)
    return gap / math.sqrt(var) if var > 1e-12 else None


def two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2))
