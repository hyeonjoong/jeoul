"""From rows to results. The headline estimate is fixed by the kind of labels, not chosen after looking at the numbers."""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations

from . import stats
from .data import JeoulError, Row, number

FEW = 30  # labels in one system below which intervals are flagged as rough
GROUP_MIN = 10  # labels a group needs to get numbers of its own
REFUSE, WARN = 0.001, 0.01


def _value(label: str, target: str | None) -> float:
    return number(label) if target is None else float(label == target)


def _within_range(d: dict, limit: float, floor: float) -> dict:
    """A share cannot leave 0 to 1, nor a difference of shares -1 to 1, although a normal interval can."""
    return d | {k: min(limit, max(floor, d[k])) for k in ("value", "low", "high") if d[k] is not None}


def _strata(rows: list[Row]) -> list[list[Row]]:
    out = defaultdict(list)
    for r in rows:
        out[r.stratum].append(r)
    return [out[k] for k in sorted(out)]


def _done(rows: list[Row]) -> list[Row]:
    return [r for r in rows if r.human is not None]


def estimates(rows: list[Row], target: str | None, binary: bool) -> dict:
    """Naive, human-only and corrected values of one share (target is a label) or of the mean score (target is None)."""
    strata = _strata(rows)
    done = _done(rows)
    ai = [_value(r.ai, target) for r in rows]
    out: dict = {}
    if target is None:
        m = stats.mean(ai)
        half = stats.t95(len(ai) - 1) * math.sqrt(stats.cov(ai, ai) / len(ai))
        out["naive"] = {"value": m, "low": m - half, "high": m + half}
        data = [([_value(r.ai, None) for r in s], [_value(r.ai, None) for r in _done(s)], [_value(r.human, None) for r in _done(s)]) for s in strata]
        out["human_only"] = stats.two_phase(data, tuned=False)
        out["corrected"] = stats.two_phase(data)
    else:
        x = int(sum(ai))
        out["naive"] = dict(zip(("low", "high"), stats.wilson(x, len(rows)), strict=True)) | {"value": x / len(rows)}
        whole, split = [], []
        for s in strata:
            d = _done(s)
            rate = sum(r.human == target for r in d) / len(d)
            whole.append((len(s), len(d), sum(r.human == target for r in d), rate))
            for label in sorted({r.ai for r in s}):
                cell = [r for r in s if r.ai == label]
                c = _done(cell)
                split.append((len(cell), len(c), sum(r.human == target for r in c), rate))
        out["human_only"] = stats.by_cells(whole)
        out["corrected"] = stats.by_cells(split)
    rest = [r for r in rows if r.human is None]
    out["ppi"] = out["rogan_gladen"] = None
    if len(strata) == 1 and len(rest) > 1:
        out["ppi"] = stats.ppi([_value(r.ai, target) for r in rest], [_value(r.ai, target) for r in done], [_value(r.human, target) for r in done])
        if target is not None:
            out["ppi"] = _within_range(out["ppi"], 1.0, 0.0)
        if binary:
            pos, neg = [r for r in done if r.human == target], [r for r in done if r.human != target]
            out["rogan_gladen"] = stats.rogan_gladen(sum(r.ai == target for r in rest), len(rest), sum(r.ai == target for r in pos), len(pos), sum(r.ai != target for r in neg), len(neg))
    return out


def bias(rows: list[Row], target: str | None) -> dict:
    """AI minus human, on average over all items, from the labelled ones."""
    return stats.weighted_mean([(len(s), [_value(r.ai, target) - _value(r.human, target) for r in _done(s)]) for s in _strata(rows)], discrete=target is not None)


def _rate(hits: list[tuple[bool, float]]) -> dict | None:
    """A weighted share with a Wilson interval on the effective number of items. Exact Wilson when all weights are equal."""
    if not hits:
        return None
    w = math.fsum(k for _, k in hits)
    p = math.fsum(k for h, k in hits if h) / w
    size = w * w / math.fsum(k * k for _, k in hits)
    low, high = stats.wilson(p * size, size)
    return {"value": p, "low": low, "high": high, "of": len(hits)}


def quality(rows: list[Row], kind: str, targets: list[str | None]) -> dict:
    """How the judge does against people on the labelled items, weighted back to all items."""
    trio = [(r.ai, r.human, len(s) / len(d)) for s in _strata(rows) for d in [_done(s)] for r in d]
    if kind == "numeric":
        a, h, w = [number(x) for x, _, _ in trio], [number(y) for _, y, _ in trio], [k for _, _, k in trio]
        t = math.fsum(w)
        ma, mh = math.fsum(x * k for x, k in zip(a, w, strict=True)) / t, math.fsum(y * k for y, k in zip(h, w, strict=True)) / t
        saa, shh = math.fsum(k * (x - ma) ** 2 for x, k in zip(a, w, strict=True)), math.fsum(k * (y - mh) ** 2 for y, k in zip(h, w, strict=True))
        sah = math.fsum(k * (x - ma) * (y - mh) for x, y, k in zip(a, h, w, strict=True))
        return {"correlation": sah / math.sqrt(saa * shh) if saa > 0 and shh > 0 else None, "mean_absolute_error": math.fsum(k * abs(x - y) for x, y, k in zip(a, h, w, strict=True)) / t}
    out: dict = {"agreement": _rate([(a == h, w) for a, h, w in trio]), "kappa": stats.kappa(trio), "labels": {}}
    for t in targets:
        out["labels"][t] = {"sensitivity": _rate([(a == t, w) for a, h, w in trio if h == t]), "specificity": _rate([(a != t, w) for a, h, w in trio if h != t]),
                            "precision": _rate([(h == t, w) for a, h, w in trio if a == t])}
    return out


def drawn_at_random(systems: dict[str, list[Row]], kind: str, targets: list) -> dict:
    """Signs that the labelled items were not picked at random. Passing is not proof that they were."""
    found = []
    for name, rows in systems.items():
        strata = _strata(rows)
        tests = [("place in the file", lambda r: float(r.n), None)]
        if kind == "numeric":
            tests.append(("AI score", lambda r: number(r.ai), None))
        else:
            labels = sorted({r.ai for r in rows})
            tests += [(f"AI label '{x}'", lambda r, x=x: float(r.ai == x), x) for x in (labels[:1] if len(labels) == 2 else labels)]
        groups = sorted({r.group for r in rows})
        if len(groups) > 1:
            tests += [(f"group '{g}'", lambda r, g=g: float(r.group == g), g) for g in (groups[:1] if len(groups) == 2 else groups)]
        for what, f, share in tests:
            data = [([f(r) for r in s], [f(r) for r in _done(s)]) for s in strata]
            if share is not None:  # the normal approximation needs a handful of items on both sides
                expect = math.fsum(len(d) * stats.mean(a) for a, d in data)
                if min(expect, sum(len(d) for _, d in data) - expect) < 5:
                    continue
            z = stats.drawn_z(data)
            if z is not None:
                found.append({"system": name, "what": what, "z": z, "p": stats.two_sided(z)})
    for f in found:
        f["p_adjusted"] = min(1.0, f["p"] * len(found))
    return {"tests": len(found), "worst": min(found, key=lambda f: f["p"]) if found else None}


def _paired(a: list[Row], b: list[Row]) -> list[tuple[Row, Row]] | None:
    """The two systems' answers side by side, if both answered the same items and people labelled both answers."""
    other = {r.item: r for r in b}
    if len(a) != len(b) or any(r.item not in other for r in a) or any(r.stratum for r in a + b):
        return None
    pairs = [(r, other[r.item]) for r in a]
    if any((x.human is None) != (y.human is None) for x, y in pairs):
        return None
    return pairs


def compare(a: list[Row], b: list[Row], target: str | None, est_a: dict, est_b: dict) -> dict:
    pairs = _paired(a, b)
    if pairs and sum(x.human is not None for x, _ in pairs) >= 3:
        d_ai = [_value(x.ai, target) - _value(y.ai, target) for x, y in pairs]
        both = [(x, y) for x, y in pairs if x.human is not None]
        d_ai_done = [_value(x.ai, target) - _value(y.ai, target) for x, y in both]
        d_human = [_value(x.human, target) - _value(y.human, target) for x, y in both]
        naive = stats.weighted_mean([(len(d_ai), d_ai)], discrete=target is not None)
        fixed = stats.two_phase([(d_ai, d_ai_done, d_human)], discrete=target is not None)
        favour = stats.weighted_mean([(len(d_ai), [p - q for p, q in zip(d_ai_done, d_human, strict=True)])], discrete=target is not None)
        how = "paired"
    else:
        naive, fixed = stats.difference(est_a["naive"], est_b["naive"]), stats.difference(est_a["corrected"], est_b["corrected"])
        ba, bb = bias(a, target), bias(b, target)
        favour = stats.difference(ba, bb) if ba["low"] is not None and bb["low"] is not None else {"value": ba["value"] - bb["value"], "low": None, "high": None}
        how = "separate"
    if target is not None:
        naive, fixed = _within_range(naive, 1.0, -1.0), _within_range(fixed, 1.0, -1.0)
    return {"label": target, "how": how, "naive": naive, "corrected": fixed, "favour": favour, "verdict": verdict(naive, fixed)}


def side(d: dict) -> int:
    """1 or -1 if the whole interval is on one side of zero, otherwise 0."""
    return 0 if d["low"] is None else (d["low"] > 0) - (d["high"] < 0)


def verdict(naive: dict, fixed: dict) -> str:
    n, f = side(naive), side(fixed)
    if n and f:
        return "holds" if n == f else "reversed"
    return "lost" if n else "gained" if f else "undecided"


def more_labels(e: dict, n: int, size: int, target: str | None, within: float | None) -> dict | None:
    """Labels needed for a wanted half-width. The part of the variance that human labels reduce shrinks with their number."""
    now = (e["corrected"]["high"] - e["corrected"]["low"]) / 2
    fixed = e["corrected"]["shares"]
    if now <= 0:
        return None
    want = within or now / 2
    if target is None:  # for scores the part that labels reduce is gone when every item is labelled, see two_phase
        falls = max(0.0, now * now - fixed) / (1 / n - 1 / size) if n < size else 0.0
        fixed -= falls / size
    else:
        falls = max(0.0, now * now - fixed) * n
    best = math.sqrt(max(0.0, falls / size + fixed))
    room = want * want - fixed
    out = {"now": now, "wanted": want, "labels_now": n, "labels_needed": None, "best_possible": best, "human_only_would_need": None}
    if room > 0 and (need := math.ceil(falls / room - 1e-9)) <= size:
        out["labels_needed"] = max(need, 2)
    if target is not None:
        p = min(max(e["corrected"]["value"], 1 / size), 1 - 1 / size)
        out["human_only_would_need"] = math.ceil(p * (1 - p) * stats.Z**2 / want**2)
    return out


def analyse(rows: list[Row], kind: str, labels: list[str], positive: str | None, chosen: dict, *, within: float | None = None, anyway: bool = False) -> dict:
    """chosen has 'how' (random, strata or other), 'strata' and, for a recorded draw, 'plan'."""
    targets: list = [None] if kind == "numeric" else [positive] if kind == "binary" else labels
    systems = defaultdict(list)
    for r in rows:
        systems[r.system].append(r)
    systems = dict(sorted(systems.items()))
    out: dict = {"kind": kind, "positive": positive, "labels": labels, "items": len(rows), "labelled": len(_done(rows)), "chosen": chosen, "corrected": chosen["how"] != "other", "warnings": [], "systems": {}, "comparisons": []}
    warn = out["warnings"].append
    if not out["labelled"]:
        raise JeoulError("No item has a human label. The judge can only be checked against people. 'jeoul sample' picks items for them.")
    if not out["corrected"]:
        for name, own in systems.items():
            d = _done(own)
            if d:
                for r in d:
                    r.stratum = ""
                out["systems"][name] = {"items": len(own), "labelled": len(d), "quality": quality(d, kind, targets), "bias": [bias(d, t) for t in targets]}
        warn("The labelled items were not a random sample, so nothing here says how the judge does on the rest, and there is no corrected estimate. More labels do not repair this. Draw a random sample with 'jeoul sample'.")
        return out
    for name, own in systems.items():
        whose = f"{name}: " if name else ""
        for s in _strata(own):
            need = 2 if kind == "numeric" else 1
            if len(_done(s)) < need:
                where = f"stratum '{s[0].stratum}'" if s[0].stratum else "these items"
                raise JeoulError(f"{whose}{where} ({len(s)} items) has {len(_done(s))} human labels and needs at least {need}. Nothing can be said about items nobody checked.")
        if len(_done(own)) < 2 or len(own) < 2:
            raise JeoulError(f"{whose}at least 2 human labels are needed, and that would still be very few.")
    if not chosen.get("verified"):
        check = drawn_at_random(systems, kind, targets)
        out["random_check"] = check
        w = check["worst"]
        if w and w["p_adjusted"] < WARN:
            whose = f" in {w['system']}" if w["system"] else ""
            text = f"The labelled items differ from the rest by {w['what']}{whose}, more than random picking explains (p = {w['p_adjusted']:.2g} after counting {check['tests']} checks)."
            if w["p_adjusted"] < REFUSE and not anyway:
                raise JeoulError(text + " A corrected estimate would be wrong in an unknown direction, so none is given. If they were picked by a rule, such as doubtful items first, say --chosen other. If they were random within strata, name the column with --strata. To see the numbers in spite of this, add --anyway.")
            warn(text + (" Shown because of --anyway. Do not report these corrected numbers as unbiased." if w["p_adjusted"] < REFUSE else " Check how they were picked."))
    for name, own in systems.items():
        done = _done(own)
        whose = f"{name}: " if name else ""
        if len(done) < FEW:
            warn(f"{whose}only {len(done)} human labels. Intervals from so few are rough.")
        est = [estimates(own, t, kind == "binary") for t in targets]
        part = {"items": len(own), "labelled": len(done), "quality": quality(own, kind, targets), "estimates": [{"label": t} | e | {"bias": bias(own, t)} for t, e in zip(targets, est, strict=True)],
                "more_labels": [{"label": t} | m for t, e in zip(targets, est, strict=True) if (m := more_labels(e, len(done), len(own), t, within))], "groups": {}}
        for g in sorted({r.group for r in own} - {""}):
            sub = [r for r in own if r.group == g]
            d = _done(sub)
            entry: dict = {"items": len(sub), "labelled": len(d)}
            if len(d) >= GROUP_MIN and all(len(_done(s)) >= 2 for s in _strata(sub)):
                entry |= {"quality": quality(sub, kind, targets), "estimates": [{"label": t} | estimates(sub, t, kind == "binary") | {"bias": bias(sub, t)} for t in targets]}
            part["groups"][g] = entry
        if kind != "numeric":
            bare = [(s[0].stratum, x, sum(r.ai == x for r in s)) for s in _strata(own) for x in sorted({r.ai for r in s}) if not any(r.ai == x for r in _done(s))]
            for s, x, count in bare:
                warn(f"{whose}nobody has checked any of the {count} items the AI labelled '{x}'" + (f" in stratum '{s}'" if s and s != x else "") + ". Their true labels are treated as unknown, which widens the interval.")
            g = quality(own, kind, targets)["labels"][positive] if kind == "binary" else None
            if g and g["sensitivity"] and g["specificity"] and g["sensitivity"]["value"] + g["specificity"]["value"] <= 1:
                warn(f"{whose}the judge does no better than chance here (sensitivity plus specificity is not above 100%).")
        elif all(number(r.human) == number(done[0].human) for r in done):
            warn(f"{whose}every human score is the same, so the interval is not meaningful.")
        out["systems"][name] = part
    names = list(systems)
    for a, b in combinations(names, 2):
        for i, t in enumerate(targets):
            out["comparisons"].append({"a": a, "b": b} | compare(systems[a], systems[b], t, out["systems"][a]["estimates"][i], out["systems"][b]["estimates"][i]))
    if len(out["comparisons"]) > 1:
        warn(f"{len(out['comparisons'])} comparisons are shown. Each interval is 95% by itself, so with this many, one that excludes zero by chance is more likely.")
    return out
