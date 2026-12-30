"""Choosing which items people should label, and keeping a record of the draw."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from . import __version__
from .data import KEY, JeoulError, Row, columns

AI_STRATUM = "the AI label"


def fingerprint(rows: list[Row], with_ai: bool) -> str:
    text = json.dumps([[r.item, r.system, r.ai if with_ai else ""] for r in rows], ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def set_strata(rows: list[Row], table: list[dict], names: list[str]) -> None:
    for name in names:
        if name != AI_STRATUM and name not in columns(table):
            raise JeoulError(f"There is no column '{name}' to use as strata.")
    for r in rows:
        r.stratum = " / ".join(r.ai if s == AI_STRATUM else (table[r.n].get(s, "").strip() or "(blank)") for s in names)


def share_out(sizes: dict, free: dict, n: int) -> dict:
    """How many to draw from each stratum: half of n in equal parts and half by size, never more than are left."""
    out = {k: 0 for k in sizes}
    total = sum(sizes.values())
    want = {k: n / 2 / len(sizes) + n / 2 * s / total for k, s in sizes.items()}
    for _ in range(n):
        open_ = [k for k in sizes if out[k] < free[k]]
        if not open_:
            break
        best = min(open_, key=lambda k: ((out[k] + 1) / want[k], str(k)))
        out[best] += 1
    return out


def draw(rows: list[Row], n: int, *, strata: list[str], pairs: bool, seed: int, before: dict | None) -> dict:
    """Pick n more items at random. Returns the plan, which has every pick so far in the order they should be labelled."""
    if n < 1:
        raise JeoulError("--n has to be at least 1.")
    old = dict(before["keys"]) if before else {}
    taken = {tuple(v) for v in old.values()}
    if not before and any(r.human is not None for r in rows):
        raise JeoulError("Some items already have human labels. If jeoul drew them, add --after with that plan. If not, draw from a file without them: only a draw on record can be combined.")
    # A seed of its own for every batch, so that a second draw does not repeat the first one's sequence.
    rng = random.Random(f"{seed}/{len(old)}")
    if pairs:
        by = defaultdict(list)
        for r in rows:
            by[r.item].append(r)
        systems = {r.system for r in rows}
        if len(systems) < 2 or any(len(v) != len(systems) for v in by.values()):
            raise JeoulError("--pairs needs a system column and every item answered by every system.")
        left = [i for i, v in by.items() if (i, v[0].system) not in taken]
        if n > len(left):
            raise JeoulError(f"Only {len(left)} items are left to draw.")
        chosen = [r for i in rng.sample(left, n) for r in by[i]]
    else:
        pools, sizes = defaultdict(list), defaultdict(int)
        for r in rows:
            cell = (r.system, r.stratum) if strata else ()
            sizes[cell] += 1
            pools[cell] += [] if (r.item, r.system) in taken else [r]
        if n > sum(map(len, pools.values())):
            raise JeoulError(f"Only {sum(map(len, pools.values()))} items are left to draw.")
        if strata and n + len(old) < 2 * len(sizes):
            raise JeoulError(f"There are {len(sizes)} strata, and each needs at least 2 human labels. Draw at least {2 * len(sizes) - len(old)}.")
        counts = share_out(sizes, {k: len(v) for k, v in pools.items()}, n)
        if strata:
            for k in sizes:  # at least two everywhere, taken from the largest share
                have = sum((r.item, r.system) in taken for r in rows if (r.system, r.stratum) == k)
                while counts[k] + have < 2 and counts[k] < len(pools[k]):
                    counts[max(counts, key=lambda c: counts[c])] -= 1
                    counts[k] += 1
        chosen = [r for k in sorted(pools) for r in rng.sample(pools[k], counts[k])]
    rng.shuffle(chosen)
    keys = old | {f"j{i:05d}": [r.item, r.system] for i, r in enumerate(chosen, len(old) + 1)}
    seeds = [*(before.get("seeds", [before["seed"]]) if before else []), seed]
    return {"made_by": "jeoul sample", "version": __version__, "strata": strata, "pairs": pairs, "seed": seed, "seeds": seeds, "items": len(rows), "drawn_now": len(chosen),
            "fingerprint": fingerprint(rows, AI_STRATUM in strata), "keys": keys}


def write(plan: dict, rows: list[Row], table: list[dict], hide: set[str], out: Path, plan_file: Path) -> list[str]:
    """Write the sheet for the people who label, without the AI's answer, and the plan. Returns the columns left out."""
    if out.suffix.lower() != ".csv":
        raise JeoulError("The labelling sheet is a .csv file.")
    for f in (out, plan_file):
        if f.exists():
            raise JeoulError(f"{f} already exists. Choose another name with --out.")
    at = {(r.item, r.system): r.n for r in rows}
    left_out = [c for c in columns(table) if c in hide]
    show = [c for c in columns(table) if c not in hide]
    with out.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([KEY, *show, "human"])
        for key in list(plan["keys"])[-plan["drawn_now"]:]:
            w.writerow([key, *(table[at[tuple(plan["keys"][key])]].get(c, "") for c in show), ""])
    with plan_file.open("x", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=1)
    return left_out


def read_plan(path) -> dict:
    try:
        plan = json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise JeoulError(f"{Path(path).name} is not a plan file.") from e
    if not isinstance(plan, dict) or plan.get("made_by") != "jeoul sample":
        raise JeoulError(f"{Path(path).name} is not a plan made by 'jeoul sample'.")
    if not {"strata", "pairs", "seed", "items", "fingerprint", "keys"} <= plan.keys():
        raise JeoulError(f"{Path(path).name} is not complete. Use the plan as 'jeoul sample' wrote it.")
    return plan


def check_plan(plan: dict, rows: list[Row]) -> tuple[int, int, bool]:
    """Compare the labels with the plan: drawn, labelled, and whether the labelled ones are a random part of the draw."""
    if len(rows) != plan["items"] or fingerprint(rows, AI_STRATUM in plan["strata"]) != plan["fingerprint"]:
        raise JeoulError("The items" + (" or their AI labels" if AI_STRATUM in plan["strata"] else "") + " have changed since the sample was drawn, so the plan no longer describes them. Use the file the sample was drawn from.")
    done = {(r.item, r.system) for r in rows if r.human is not None}
    order = [tuple(v) for v in plan["keys"].values()]
    extra = done - set(order)
    if extra:
        raise JeoulError(f"{len(extra)} items have a human label but were not drawn, such as {sorted(extra)[0][0]}. Labels chosen by hand would spoil the random sample. Take them out.")
    flags = [k in done for k in order]
    in_order = flags == sorted(flags, reverse=True)
    return len(order), len(done), in_order
