"""Reading items and labels, and deciding what kind of labels they are."""

from __future__ import annotations

import csv
import io
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

NUMBER = re.compile(r"[-+]?(\d+(\.\d*)?|\.\d+|\d{1,3}(,\d{3})+(\.\d+)?)([eE][-+]?\d+)?", re.ASCII)
LIKE_NUMBER = re.compile(r"[-+]?[^\w\s]?\s?[-+]?\d")
AI = ["ai", "ai_label", "ai_score", "judge", "judge_label", "judge_score", "llm", "llm_label", "llm_score"]
HUMAN = ["human", "human_label", "human_score", "gold", "final"]
ITEM = ["item", "item_id", "id"]
POSITIVE = {"1", "yes", "true", "pass", "passed", "correct", "positive", "good", "include"}
KEY = "jeoul_key"
csv.field_size_limit(2**31 - 1)  # the standard limit is 131,072 characters, and answers can be longer


class JeoulError(ValueError):
    """Something the person can put right. The message is shown as it is."""


@dataclass
class Row:
    n: int  # place in the file
    item: str
    system: str
    group: str
    ai: str
    human: str | None
    stratum: str = ""


def read_table(path) -> list[dict[str, str]]:
    """Rows of a CSV, TSV or JSONL file as text. The nested parts of a ttaro export get the names its CSV uses."""
    path = Path(path)
    kind = path.suffix.lower()
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as e:
        raise JeoulError(f"{path.name} is not UTF-8 text. Save it as UTF-8 first.") from e
    if kind in (".csv", ".tsv"):
        got = csv.reader(io.StringIO(text, newline=""), delimiter="\t" if kind == ".tsv" else ",")
        try:
            lines = [r for r in got if any(c.strip() for c in r)]
        except csv.Error as e:
            raise JeoulError(f"{path.name} cannot be read as a table: {e}.") from e
        if not lines:
            raise JeoulError(f"{path.name} is empty.")
        head = [h.strip() for h in lines[0]]
        if len(set(head)) < len(head):
            raise JeoulError(f"{path.name} has two columns with the same name.")
        for r in lines[1:]:
            if len(r) != len(head):
                raise JeoulError(f"{path.name}: the row starting with '{r[0][:40]}' has {len(r)} cells, the header has {len(head)}.")
        rows = [dict(zip(head, r, strict=True)) for r in lines[1:]]
    elif kind == ".jsonl":
        rows = []
        for i, line in enumerate(text.split("\n"), 1):
            if not line.strip():
                continue
            try:
                got = json.loads(line)
            except json.JSONDecodeError as e:
                raise JeoulError(f"{path.name}, line {i} is not JSON.") from e
            if not isinstance(got, dict):
                raise JeoulError(f"{path.name}, line {i} is not an object with named fields.")
            rows.append(_flat(got))
    else:
        raise JeoulError(f"{path.name}: files can be .csv, .tsv or .jsonl.")
    if not rows:
        raise JeoulError(f"{path.name} has no rows.")
    return rows


def _flat(row: dict) -> dict[str, str]:
    out = {}
    for k, v in row.items():
        if isinstance(v, dict) and k in ("ratings", "notes", "content"):
            out |= {f"{k.rstrip('s')}: {a}": _text(b) for a, b in v.items()}
        else:
            out[k] = _text(v)
    return out


def _text(v) -> str:
    if v is None:
        return ""
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def is_ttaro(rows: list[dict]) -> bool:
    return {"item", "final", "decided_by"} <= rows[0].keys()


def columns(rows: list[dict]) -> list[str]:
    return list(dict.fromkeys(k for r in rows for k in r))


def pick(rows: list[dict], given: str | None, names: list[str], option: str, needed: bool = True) -> str | None:
    """The column to use: the one given, or the single one with a usual name."""
    have = columns(rows)
    if given:
        if given not in have:
            raise JeoulError(f"There is no column '{given}'. The file has: {', '.join(have)}.")
        return given
    found = [h for h in have if h.lower() in names]
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        raise JeoulError(f"Columns {', '.join(found)} could all be meant. Choose one with {option}.")
    if needed:
        raise JeoulError(f"Say which column to use with {option}. The file has: {', '.join(have)}.")
    return None


def number(text: str) -> float | None:
    """A plain number, or None. 1,000 is read; 12%, $5 and words are not, because their unit would be lost."""
    t = text.strip()
    if not NUMBER.fullmatch(t):
        return None
    v = float(t.replace(",", ""))
    return v if math.isfinite(v) else None


def clean(text: str | None) -> str:
    """A label in one spelling: outer spaces and letter case do not matter, and 1.0 is 1. Korean typed on a Mac can be stored letter by letter, which looks the same."""
    t = unicodedata.normalize("NFC", " ".join((text or "").split()))
    if t in ("nan", "NaN"):  # how pandas writes an empty cell
        return ""
    v = number(t)
    if v is not None:
        return str(int(v)) if v == int(v) and abs(v) < 1e15 else repr(v)
    return t.casefold()


def kind_of(rows: list[Row], asked: str | None, positive: str | None) -> tuple[str, list[str], str | None]:
    """The kind of labels, the labels, and which one counts as yes."""
    seen = sorted({r.ai for r in rows} | {r.human for r in rows if r.human is not None})
    numbers = [x for x in seen if number(x) is not None]
    odd = [x for x in seen if number(x) is None]
    like = [x for x in odd if LIKE_NUMBER.match(x)]
    pos = clean(positive) if positive else None
    if asked is None:
        if len(seen) <= 2:
            asked = "binary"
        elif not odd:
            asked = "numeric"
        elif numbers or like:
            raise JeoulError(f"Some labels are numbers and some are not, such as '{(like or odd)[0]}'. Write scores as plain numbers without units, or say --kind categories.")
        else:
            asked = "categories"
        if pos and asked == "categories":
            raise JeoulError(f"--positive needs two labels, and there are {len(seen)}: {', '.join(seen[:8])}.")
    if asked == "numeric":
        if odd:
            raise JeoulError(f"'{odd[0]}' is not a plain number. Write scores without units, such as 12.5 and not 12.5%.")
        return "numeric", [], None
    if asked == "categories":
        if len(seen) > 30:
            raise JeoulError(f"There are {len(seen)} different labels. If they are scores, say --kind numeric.")
        return "categories", seen, None
    if len(seen) > 2:
        raise JeoulError(f"Yes-or-no labels were asked for, but there are {len(seen)}: {', '.join(seen[:8])}.")
    if pos is None:
        scores = any((number(x) or 0) > 1 for x in seen)  # 1 means yes next to 0, but not next to 2 or 5
        found = [x for x in seen if x in POSITIVE and not (x == "1" and scores)]
        if len(found) != 1:
            raise JeoulError(f"Say which label is counted with --positive. The labels are: {', '.join(seen)}. For scores, say --kind numeric.")
        pos = found[0]
    elif pos not in seen:
        raise JeoulError(f"No item has the label '{positive}'. The labels are: {', '.join(seen)}.")
    return "binary", seen, pos


def load(path, *, ai=None, human=None, item=None, system=None, group=None, labels=(), plan: dict | None = None, need_human: bool = True) -> tuple[list[Row], dict]:
    """Every item with its AI label and, where there is one, its human label. The dict says what was read from where."""
    table = read_table(path)
    notes: list[str] = []
    c_ai = pick(table, ai, AI, "--ai")
    c_item = pick(table, item, ITEM, "--item")
    c_system = pick(table, system, ["system"], "--system", needed=False)
    c_group = pick(table, group, [], "--group", needed=False)
    c_human = None if labels else pick(table, human, HUMAN, "--human", needed=need_human)
    if c_human == c_ai:
        raise JeoulError(f"The AI labels and the human labels are both read from '{c_ai}'.")
    if is_ttaro(table) and need_human and c_human == "final" and c_ai.startswith("rating: "):
        notes.append(f"'final' was settled with {c_ai.removeprefix('rating: ')} as one of the raters, so it is not independent of the judge and can make it look better. A person's own column, such as --human \"rating: kim\", is cleaner.")
    rows, seen = [], set()
    for n, r in enumerate(table):
        name, sys_ = r.get(c_item, "").strip(), r.get(c_system, "").strip() if c_system else ""
        if not name:
            raise JeoulError(f"Row {n + 1} has no {c_item}.")
        if c_system and not sys_:
            raise JeoulError(f"Item {name} has no {c_system}.")
        if (name, sys_) in seen:
            raise JeoulError(f"Item {name} appears twice" + (f" for {sys_}" if sys_ else "") + ". Each item can count once. If the rows belong to different systems, name that column with --system.")
        seen.add((name, sys_))
        rows.append(Row(n, name, sys_, (r.get(c_group, "").strip() or "(blank)") if c_group else "", clean(r.get(c_ai)), (clean(r.get(c_human)) or None) if c_human else None))
    empty = sum(not r.ai for r in rows)
    if empty:
        raise JeoulError(f"{empty} of {len(rows)} items have no AI label. The correction needs one for every item. Give them a label of their own, such as 'no answer', or take them out and report that you did.")
    for file in labels:
        _join(rows, table, file, human, item, c_item, c_system, plan, notes)
    return rows, {"ai": c_ai, "human": c_human or (", ".join(Path(f).name for f in labels) if labels else None), "item": c_item, "system": c_system, "group": c_group, "notes": notes}


def _join(rows: list[Row], main: list[dict], file, human, item, c_item, c_system, plan, notes) -> None:
    table = read_table(file)
    name = Path(file).name
    have = columns(table)
    c_human = pick(table, human, HUMAN, "--human")
    if is_ttaro(table) and c_human == "final":
        notes.append(f"{name} is a ttaro export and its settled labels are used. It does not say which raters were people. If an AI agent rated too, choose a person's column, such as --human \"rating: kim\".")
    key = next((k for k in (KEY, f"content: {KEY}") if k in have), None)
    if not key and plan and is_ttaro(table) and all(r["item"] in plan["keys"] for r in table):
        key = "item"  # the desk was made with --id jeoul_key
    if key:
        if plan is None:
            raise JeoulError(f"{name} was made by 'jeoul sample'. Give its plan file too, with --plan.")
        where = {k: tuple(v) for k, v in plan["keys"].items()}
        by = {(r.item, r.system): r for r in rows}
        find = lambda r: by.get(where.get(r[key].strip()))  # noqa: E731
    else:
        if is_ttaro(table):
            key = _ttaro_key(rows, main, table, name, c_item)
        else:
            key = pick(table, item if item in have else None, ITEM, "--item")
        two = next((c for c in (c_system, f"content: {c_system}") if c_system and c in have), None)
        if c_system and not two and len({r.item for r in rows}) < len(rows):
            raise JeoulError(f"{name} has no column '{c_system}', so it is unclear which system each label belongs to.")
        by = {(r.item, r.system if two else ""): r for r in rows}
        find = lambda r: by.get((r[key].strip(), r[two].strip() if two else ""))  # noqa: E731
    for r in table:
        label = clean(r.get(c_human))
        if not label:
            continue
        row = find(r)
        if row is None:
            raise JeoulError(f"{name} has a label for '{r[key]}', which is not among the items.")
        if row.human is not None and row.human != label:
            raise JeoulError(f"Item {row.item} has two different human labels. Settle it first.")
        row.human = label


def _ttaro_key(rows: list[Row], main: list[dict], table: list[dict], name: str, c_item: str) -> str:
    """The column of a ttaro export that names our items. A desk numbers its items itself unless told otherwise, so numbers alone are not trusted."""
    if f"content: {c_item}" in columns(table):
        return f"content: {c_item}"
    if not all(r["item"].isdigit() for r in table):
        return "item"
    shared = [c for c in columns(main) if f"content: {c}" in columns(table)]
    where = {r.item: main[r.n] for r in rows}
    if shared and all(r["item"] in where and all(where[r["item"]].get(c, "").strip() == r.get(f"content: {c}", "").strip() for c in shared) for r in table):
        return "item"
    raise JeoulError(f"{name} has numbers for items, and they may be the desk's own count and not your '{c_item}'. Labels could land on the wrong items. Keep a column '{c_item}' in the file you give to ttaro, and leave --id out.")
