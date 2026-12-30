from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, report
from .analyse import analyse
from .data import KEY, JeoulError, columns, kind_of, load, number, read_table
from .sample import AI_STRATUM, check_plan, draw, read_plan, set_strata, write


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="jeoul", description="Correct the scores of an AI judge with a small random sample of human labels.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    def cmd(name, text):
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument("items", type=Path, help="every item with its AI label: .csv, .tsv or .jsonl")
        p.add_argument("--ai", metavar="COLUMN", help="column with the AI label")
        p.add_argument("--human", metavar="COLUMN", help="column with the human label, blank where there is none")
        p.add_argument("--item", metavar="COLUMN", help="column that names the item")
        p.add_argument("--system", metavar="COLUMN", help="column that says which system made the item, to compare systems")
        p.add_argument("--strata", action="append", default=[], metavar="COLUMN", help="items are drawn at random within each value of this column; can be repeated")
        p.add_argument("--strata-ai", action="store_true", help="items are drawn at random within each AI label")
        return p

    p = cmd("report", "how good the judge is, and what the scores are after correction")
    p.add_argument("--chosen", choices=["random", "other"], help="how the human-labelled items were chosen; not needed with --plan")
    p.add_argument("--labels", type=Path, action="append", default=[], metavar="FILE", help="human labels in a file of their own, such as a filled-in sheet or a ttaro export; can be repeated")
    p.add_argument("--plan", type=Path, metavar="FILE", help="the plan written by 'jeoul sample'")
    p.add_argument("--group", metavar="COLUMN", help="also report each value of this column")
    p.add_argument("--kind", choices=["binary", "categories", "numeric"], help="what the labels are; worked out if not given")
    p.add_argument("--positive", metavar="LABEL", help="which of two labels to count")
    p.add_argument("--within", metavar="WIDTH", help="wanted precision, such as 3%% or 0.03 for shares, 0.1 for scores")
    p.add_argument("--anyway", action="store_true", help="show corrected numbers although the labelled items do not look random")
    p.add_argument("--json", action="store_true", help="everything as JSON")
    p.add_argument("--methods", action="store_true", help="a methods paragraph in Markdown")
    p = cmd("sample", "draw items for people to label, and write a sheet without the AI's answer")
    p.add_argument("--n", type=int, required=True, help="how many items to draw")
    p.add_argument("--out", type=Path, required=True, metavar="FILE", help="the .csv sheet to write; the plan goes next to it")
    p.add_argument("--pairs", action="store_true", help="draw items and take every system's answer to them, which compares systems best")
    p.add_argument("--after", type=Path, metavar="PLAN", help="draw more items on top of an earlier plan")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--hide", action="append", default=[], metavar="COLUMN", help="leave this column out of the sheet too")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    try:
        print(_sample(a) if a.cmd == "sample" else _report(a), end="")
        return 0
    except (JeoulError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def _within(text: str | None, kind: str) -> float | None:
    if text is None:
        return None
    share = kind != "numeric" and text.strip().endswith("%")
    v = number(text.strip()[:-1] if share else text)
    if v is not None and share:
        v /= 100
    if v is None or v <= 0 or (kind != "numeric" and v >= 0.5):
        raise JeoulError(f"--within {text} is not a precision that can be used. Write " + ("a plain number above zero, such as 0.1." if kind == "numeric" else "3% or 0.03 for plus or minus 3 points."))
    return v


def _strata_names(a) -> list[str]:
    return ([AI_STRATUM] if a.strata_ai else []) + a.strata


def _report(a) -> str:
    plan = read_plan(a.plan) if a.plan else None
    names = _strata_names(a)
    if plan:
        if a.chosen or names:
            raise JeoulError("The plan already says how the items were drawn. Leave out --chosen and --strata.")
        names = plan["strata"]
    elif not a.chosen and not names:
        raise JeoulError("Say how the human-labelled items were chosen, because the correction is only right for a random sample.\n"
                         "  --chosen random   by lot from all items\n  --strata COLUMN   by lot within each value of a column (--strata-ai: within each AI label)\n"
                         "  --chosen other    any other way, such as doubtful items first or the ones at hand\nItems drawn with 'jeoul sample' come with a plan: use --plan.")
    if a.chosen == "other" and names:
        raise JeoulError("--strata means random within strata. It does not go with --chosen other.")
    rows, source = load(a.items, ai=a.ai, human=a.human, item=a.item, system=a.system, group=a.group, labels=a.labels, plan=plan)
    kind, labels, positive = kind_of(rows, a.kind, a.positive)
    set_strata(rows, read_table(a.items) if names else [], names)
    chosen: dict = {"how": "strata" if names else a.chosen or "random", "strata": names, "pairs": bool(plan and plan["pairs"])}
    notes = list(source.pop("notes"))
    if plan:
        drawn, done, in_order = check_plan(plan, rows)
        chosen |= {"seeds": plan.get("seeds", [plan["seed"]]), "version": plan.get("version"), "drawn": drawn, "verified": done == drawn or in_order}
        if not chosen["verified"]:
            notes.append(f"{drawn - done} of the {drawn} drawn items have no human label, and they are not simply the last ones on the sheet. If people skipped the hard ones, the rest is no longer a random sample.")
        elif done < drawn:
            notes.append(f"{done} of the {drawn} drawn items are labelled, in the order of the sheet, so they are still a random sample.")
    result = analyse(rows, kind, labels, positive, chosen, within=_within(a.within, kind), anyway=a.anyway)
    result["columns"] = source
    result["warnings"] = notes + result["warnings"]
    if a.json:
        return json.dumps(result, ensure_ascii=False, indent=1) + "\n"
    if a.methods:
        return report.methods(result)
    used = ", ".join(f"{k} from '{v}'" for k, v in source.items() if v)
    return f"Read: {used}\n" + report.text(result)


def _sample(a) -> str:
    before = read_plan(a.after) if a.after else None
    names = _strata_names(a)
    if before:
        if names or a.pairs:
            raise JeoulError("More items are drawn the same way as in the earlier plan. Leave out --strata and --pairs.")
        names, a.pairs = before["strata"], before["pairs"]
    if a.pairs and names:
        raise JeoulError("--pairs and --strata cannot be combined.")
    table = read_table(a.items)
    rows, source = load(a.items, ai=a.ai, human=a.human, item=a.item, system=a.system, need_human=False)
    set_strata(rows, table, names)
    for h in a.hide:
        if h not in columns(table):
            raise JeoulError(f"There is no column '{h}' to hide.")
    hide = {source["ai"], source["system"], source["human"], "human", KEY, *a.hide, *(s for s in names if s != AI_STRATUM)}
    if before:
        check_plan(before, rows)
    plan = draw(rows, a.n, strata=names, pairs=a.pairs, seed=a.seed, before=before)
    plan_file = a.out.with_suffix(".plan.json")
    left_out = write(plan, rows, table, hide, a.out, plan_file)
    how = f"at random within {' and '.join(names)}" if names else "at random"
    drawn = f"{plan['drawn_now']} items" if not a.pairs else f"{a.n} items with every system's answer, {plan['drawn_now']} rows,"
    return (f"Drew {drawn} {how} (seed {a.seed}) and wrote them to {a.out}.\n"
            f"Left out of the sheet, so that nobody is led by it: {', '.join(left_out)}.\n"
            f"Shown: {', '.join(c for c in columns(table) if c not in hide)}. Leave out any that gives the AI's view away with --hide.\n"
            f"The plan is in {plan_file}. Do not show it to the people who label.\n"
            "Label from the top. Stopping early is fine, skipping hard items is not.\n")
