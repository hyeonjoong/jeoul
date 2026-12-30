"""The same results as text and as a methods paragraph."""

from __future__ import annotations

from .analyse import REFUSE

LEE = "Lee et al. 2025, arXiv:2511.21140"
PPI = "Angelopoulos et al. 2023, arXiv:2301.09633"
PPIPP = "Angelopoulos et al. 2023, arXiv:2311.01453"


def _n(v: float, rate: bool, sign: bool = False) -> str:
    text = f"{100 * v:.1f}%" if rate and not sign else f"{100 * v:+.1f}" if rate else f"{v:+.3f}" if sign else f"{v:.3f}"
    return text.replace("-0.0%", "0.0%") if text in ("-0.0%",) else "0.0" if text in ("-0.0", "+0.0") else "0.000" if text in ("-0.000", "+0.000") else text


def _range(d: dict, rate: bool, sign: bool = False) -> str:
    if d["low"] is None:
        return "(no interval)"
    return f"({_n(d['low'], rate, sign).rstrip('%')} to {_n(d['high'], rate, sign).rstrip('%')})"


def _with(d: dict | None, rate: bool, sign: bool = False) -> str:
    return "not available" if d is None else f"{_n(d['value'], rate, sign)} {_range(d, rate, sign)}"


def _points(v: float, rate: bool) -> str:
    return f"{100 * v:.1f} points" if rate else f"{v:.3f}"


def _what(label: str | None) -> str:
    return "Mean score" if label is None else f"Share of '{label}'"


def _seeds(c: dict) -> str:
    """The seed of every draw, because items drawn later can have another one."""
    seeds = [str(s) for s in dict.fromkeys(c["seeds"])]
    return f"seed {seeds[0]}" if len(seeds) == 1 else f"seeds {', '.join(seeds[:-1])} and {seeds[-1]}"


def how_chosen(r: dict) -> str:
    c = r["chosen"]
    strata = f", separately within {' and '.join(c['strata'])}" if c["strata"] else ""
    if c["how"] == "other":
        return "not at random, as you said"
    if c.get("verified"):
        return f"at random{strata}, drawn by jeoul ({_seeds(c)}), plan checked"
    if "drawn" in c:
        return f"drawn at random{strata} by jeoul ({_seeds(c)}), but some drawn items were passed over"
    check = r.get("random_check", {})
    if check.get("tests") and check["worst"]["p_adjusted"] >= 0.01:
        return f"at random{strata}, as you said. {check['tests']} checks found nothing against it, which is not proof"
    return f"at random{strata}, as you said"


def bias_line(b: dict, rate: bool) -> str:
    if b["low"] is None:
        return f"scores {_n(b['value'], rate, True)}{' points' if rate else ''} against people, too few labels for an interval"
    s = (b["low"] > 0) - (b["high"] < 0)
    word = "higher than people by" if b["value"] > 0 else "lower than people by"
    text = f"{word} {_points(abs(b['value']), rate)} {_range(b, rate, True)}"
    return text if s else f"no clear lean, {_n(b['value'], rate, True)}{' points' if rate else ''} {_range(b, rate, True)}"


def _quality(q: dict, biases: list[tuple[str | None, dict]], kind: str) -> list[str]:
    if kind == "numeric":
        c = q["correlation"]
        return [f"  lean                {bias_line(biases[0][1], False)}", f"  average gap         {q['mean_absolute_error']:.3f}", f"  correlation         {'not available' if c is None else f'{c:.2f}'}"]
    out = [f"  agreement           {_with(q['agreement'], True)}", f"  Cohen's kappa       {'not available' if q['kappa'] is None else format(q['kappa'], '.2f')}"]
    for label, b in biases:
        s = q["labels"][label]
        rows = [("sensitivity", f"people said '{label}', the judge agreed"), ("specificity", f"people said something else than '{label}', the judge did too")]
        if kind == "categories":
            out.append(f"  '{label}'")
        for name, text in rows:
            out.append(f"  {name}         {_with(s[name], True)}" + (f"  {text}, {s[name]['of']} items" if s[name] else "  no such item"))
        out.append(f"  lean                {bias_line(b, True)}")
    return out


VERDICT = {
    "holds": "The difference in the AI scores holds after correction.",
    "reversed": "The correction turns the result around.",
    "lost": "The difference in the AI scores does not hold after correction: the corrected interval includes zero.",
    "gained": "The AI scores alone showed no clear difference. After correction there is one.",
    "undecided": "No clear difference, before or after correction.",
}


def comparison(c: dict) -> list[str]:
    rate = c["label"] is not None
    unit = " points" if rate else ""
    s = (c["favour"]["low"] or 0) > 0, (c["favour"]["high"] or 0) < 0
    if any(s):
        good = c["a"] if s[0] else c["b"]
        favour = f"the judge favours {good}, by {_points(abs(c['favour']['value']), rate)}"
    else:
        favour = "no clear favourite"
    return [
        f"{c['a']} minus {c['b']}" + (f", {_what(c['label']).lower()}" if rate else ""),
        f"  AI labels as they are  {_n(c['naive']['value'], rate, True)}{unit} {_range(c['naive'], rate, True)}",
        f"  corrected              {_n(c['corrected']['value'], rate, True)}{unit} {_range(c['corrected'], rate, True)}",
        f"  judge's extra credit   {_n(c['favour']['value'], rate, True)}{unit} {_range(c['favour'], rate, True)}  {favour}",
        f"  {VERDICT[c['verdict']]}",
    ]


def _estimates(e: dict, kind: str, suspect: bool) -> list[str]:
    rate = e["label"] is not None
    corrected = "corrected by AI label" if rate else "corrected, tuned PPI"
    rows = [("AI labels as they are", e["naive"], "leaves out the judge's errors"), ("human labels only", e["human_only"], ""), (corrected, e["corrected"], "not to be reported, see the warning" if suspect else "the one to report")]
    if kind != "categories":
        rows.append(("PPI, plain", e["ppi"], ""))
    if kind == "binary":
        rows.append(("Rogan-Gladen", e["rogan_gladen"], ""))
    return [f"{_what(e['label'])}, 95% intervals"] + [f"  {a:<23}{_with(b, rate)}" + (f"  {c}" if c else "") for a, b, c in rows]


def more(m: dict) -> str:
    rate = m["label"] is not None
    text = f"With {m['labels_now']:,} human labels the corrected interval is about plus or minus {_points(m['now'], rate)}. For {_points(m['wanted'], rate)}, "
    if m["labels_needed"] is None:
        return text + f"labelling every item would not be enough: that gives about {_points(m['best_possible'], rate)}. More AI-scored items are needed."
    if m["labels_needed"] <= m["labels_now"]:
        return text + "there are enough labels already."
    text += f"about {m['labels_needed']:,} in total are needed, {m['labels_needed'] - m['labels_now']:,} more, drawn the same way."
    if m["human_only_would_need"]:
        text += f" Without the AI labels it would take about {m['human_only_would_need']:,}."
    return text


def text(r: dict) -> str:
    kind = r["kind"]
    rate = kind != "numeric"
    worst = r.get("random_check", {}).get("worst")
    suspect = bool(worst and worst["p_adjusted"] < REFUSE)  # shown only because of --anyway
    out = [f"{r['items']:,} items with an AI label, {r['labelled']:,} of them also labelled by people", f"Chosen for people: {how_chosen(r)}"]
    if kind == "binary":
        out.append(f"Counted: '{r['positive']}'")
    out += ["", *(f"Warning: {w}" for w in r["warnings"])] if r["warnings"] else []
    for name, s in r["systems"].items():
        out.append("")
        if name:
            out += [f"# {name}: {s['items']:,} items, {s['labelled']:,} labelled by people"]
        if not r["corrected"]:
            out += ["The judge on the labelled items only", *_quality(s["quality"], list(zip([None] if kind == "numeric" else [r["positive"]] if kind == "binary" else r["labels"], s["bias"], strict=True)), kind)]
            continue
        for e in s["estimates"]:
            out += _estimates(e, kind, suspect) + [""]
        out += ["The judge against people", *_quality(s["quality"], [(e["label"], e["bias"]) for e in s["estimates"]], kind), ""]
        if s["groups"]:
            out.append("By group (corrected, then how far the judge leans)")
            for g, x in s["groups"].items():
                if "estimates" not in x:
                    out.append(f"  {g}: only {x['labelled']} of {x['items']:,} items labelled, too few for numbers")
                    continue
                for e in x["estimates"]:
                    head = f"  {g}, '{e['label']}'" if kind == "categories" else f"  {g}"
                    out.append(f"{head}: AI {_n(e['naive']['value'], rate)}, corrected {_with(e['corrected'], rate)}, {bias_line(e['bias'], rate)}, {x['labelled']} labels")
            out.append("")
        out += [(f"'{m['label']}': " if kind == "categories" else "") + more(m) for m in s["more_labels"]]
    for c in r["comparisons"]:
        out += ["", *comparison(c)]
    return "\n".join(out).strip() + "\n"


def methods(r: dict) -> str:
    """A paragraph for a paper or report, in Markdown."""
    c, kind = r["chosen"], r["kind"]
    if not r["corrected"]:
        return "No methods paragraph: the human labels were not a random sample, so there is no corrected estimate to describe.\n"
    draw = "simple random sample" if not c["strata"] else f"stratified random sample (strata: {', '.join(c['strata'])}; random within each)"
    worst = r.get("random_check", {}).get("worst")
    done, drawn = r["labelled"], c.get("drawn", r["labelled"])
    pairs = "simple random sample of items, with every system's answer to each"
    if done < drawn:
        people = (f"{done:,} of the {drawn:,} answers in a {pairs}" if c.get("pairs") else f"{done:,} of the {drawn:,} items in a {draw}") + (", in random order until they stopped" if c["verified"] else ", passing over some")
    elif c.get("pairs"):
        people = f"a {pairs}: {done:,} answers"
    elif worst and worst["p_adjusted"] < 0.01:
        people = f"{done:,} of them, described as a {draw} although a check speaks against it"
    else:
        people = f"a {draw} of {done:,} of them"
    out = [f"An AI judge labelled all {r['items']:,} items. People labelled {people}" + (f", drawn by jeoul{' ' + c['version'] if c['version'] else ''} with {_seeds(c)}." if "drawn" in c else ".")]
    if kind == "numeric":
        out.append(f"The mean human score was estimated by prediction-powered inference with a tuned weight ({PPIPP}): the mean of the human sample, plus the weight times the difference between the AI mean of all items and that of the sample. Intervals use Student's t and include the variation of the judge's errors and of the items.")
    else:
        out.append("The share of each label was estimated by weighting the human labels within each AI label by that AI label's share among all items (post-stratification). Intervals join the Wilson intervals of these cells by the square-and-add method and include the sampling of the items.")
    if any(x["how"] == "paired" for x in r["comparisons"]):
        out.append(f"Systems that answered the same items were compared on paired differences by prediction-powered inference with a tuned weight ({PPIPP}).")
    if any(x["how"] == "separate" for x in r["comparisons"]):
        out.append("Systems were compared as separate samples, joining their intervals by the square-and-add method.")
    for name, s in r["systems"].items():
        for e in s["estimates"]:
            rate = e["label"] is not None
            who = f"{name}, " if name else ""
            what = _what(e["label"]).lower()
            out.append(f"{who + what if name else what[0].upper() + what[1:]}: corrected {_with(e['corrected'], rate)}, uncorrected AI labels {_n(e['naive']['value'], rate)}, human sample alone {_with(e['human_only'], rate)} ({s['labelled']:,} human labels).")
        if kind == "binary":
            q = s["quality"]["labels"][r["positive"]]
            out.append(f"{'The judge' if not name else 'On ' + name + ' the judge'} had sensitivity {_with(q['sensitivity'], True)} and specificity {_with(q['specificity'], True)}.")
    for x in r["comparisons"]:
        rate = x["label"] is not None
        out.append(f"{x['a']} minus {x['b']}" + (f" for '{x['label']}'" if rate else "") + f": corrected {_n(x['corrected']['value'], rate, True)}{' points' if rate else ''} {_range(x['corrected'], rate, True)}, uncorrected {_n(x['naive']['value'], rate, True)}.")
    out.append("All intervals are 95%." + (" Human labels were taken as the truth." if r["labelled"] else ""))
    if r["warnings"]:
        out.append("Caveats: " + " ".join(r["warnings"]))
    return " ".join(out) + "\n"
