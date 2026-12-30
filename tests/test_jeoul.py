import csv
import json
import math
import random
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest

from jeoul import stats
from jeoul.analyse import analyse, bias, compare, drawn_at_random, estimates, more_labels
from jeoul.cli import main
from jeoul.data import JeoulError, Row, clean, kind_of, number
from jeoul.report import text
from jeoul.sample import share_out

ROOT = Path(__file__).parents[1]
RANDOM = {"how": "random", "strata": []}


def near(value, *wanted, by=5e-4):
    got = value if isinstance(value, (tuple, list)) else [value]
    assert all(abs(g - w) <= by for g, w in zip(got, wanted, strict=True)), f"{got} is not {wanted}"


def table(cells, system="", start=0):
    """Rows from (AI label, human label or None, how many)."""
    out = []
    for ai, human, count in cells:
        for _ in range(count):
            n = start + len(out)
            out.append(Row(n, str(len(out)), system, "", ai, human))
    return out


def save(path, rows, head=("item", "ai", "human")):
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([head, *rows])
    return str(path)


def run(capsys, *args):
    code = main([str(a) for a in args])
    out = capsys.readouterr()
    return code, out.out, out.err


# Arithmetic against tables and worked examples


@pytest.mark.parametrize("df, wanted", [(1, 12.706), (2, 4.303), (3, 3.182), (4, 2.776), (5, 2.571), (10, 2.228), (29, 2.045), (30, 2.042), (120, 1.980), (5000, 1.960)])
def test_t_multiplier_matches_printed_tables(df, wanted):
    near(stats.t95(df), wanted, by=6e-4)


def test_wilson_by_hand():
    # 8 of 10: middle (8 + 1.9207) / 13.8415 = 0.7167, half 1.96 / 13.8415 * sqrt(1.6 + 0.9604) = 0.2266
    near(stats.wilson(8, 10), 0.4902, 0.9433)
    near(stats.wilson(0, 10), 0.0, 0.2775)
    assert stats.wilson(0, 0) == (0.0, 1.0)


@pytest.mark.parametrize("pos, tested, se, sp, percent", [(45, 150, 0.96, 0.89, 22), (80, 210, 0.60, 0.90, 56), (100, 189, 0.65, 0.95, 80), (50, 124, 0.70, 0.99, 57)])
def test_rogan_gladen_matches_the_examples_in_the_epir_manual(pos, tested, se, sp, percent):
    # Sensitivity and specificity are given as known there, so they are passed as shares of 100.
    got = stats.rogan_gladen(pos, tested, round(se * 100), 100, round(sp * 100), 100)
    assert round(100 * got["value"]) == percent


def test_rogan_gladen_interval_by_hand():
    # Lee et al., equations 5 to 8, with p = 0.4, n = 1000, specificity 0.7 and sensitivity 0.9 on 200 each.
    # Adjusted: p 0.400383, q0 141/202, q1 181/202, so the middle is 0.098403 / 0.594060 = 0.165645.
    # Shift 7.6829 * (-0.834355 * 0.0010435 + 0.165645 * 0.00046115) = -0.006102.
    # Half 1.96 * sqrt(0.00023916 + 0.00072643 + 0.00001265) / 0.594060 = 0.103191.
    got = stats.rogan_gladen(400, 1000, 180, 200, 140, 200)
    near(got["value"], 1 / 6)
    near((got["low"], got["high"]), 0.056352, 0.262734, by=1e-5)
    assert stats.rogan_gladen(5, 10, 5, 10, 5, 10) is None  # a coin toss cannot be corrected


def test_plain_ppi_by_hand():
    # AI mean of the unlabelled 2.5, errors 1, 0, 2, 1 with mean 1: 3.5. Variances 5/3 and 2/3, each over 4: 0.58333.
    got = stats.ppi([1, 2, 3, 4], [1, 2, 3, 4], [2, 2, 5, 5])
    near((got["value"], got["low"], got["high"]), 3.5, 3.5 - 1.95996 * math.sqrt(7 / 12), 3.5 + 1.95996 * math.sqrt(7 / 12), by=1e-4)


def test_tuned_ppi_by_hand():
    # Human = AI + 1 exactly, so the weight is 1 and nothing is left over: 2 + (3.5 - 2) + 1.
    got = stats.two_phase([([1, 2, 3, 4, 5, 6], [1, 2, 3], [2, 3, 4])])
    near((got["value"], got["weight"]), 4.5, 1.0)
    # A judge with no relation to the truth gets weight 0, which leaves the human mean.
    got = stats.two_phase([([5, 6, 5, 6, 9, 9], [5, 6, 5, 6], [1, 1, 3, 3])])
    near((got["value"], got["weight"]), 2.0, 0.0)


def test_kappa_by_hand():
    # 45 + 25 agree of 100, 'a' has a share of 0.6 on both sides: chance 0.36 + 0.16
    near(stats.kappa([("a", "a", 45), ("a", "b", 15), ("b", "a", 15), ("b", "b", 25)]), (0.7 - 0.52) / 0.48)
    assert stats.kappa([("a", "a", 3)]) is None


def test_drawn_z_by_hand():
    # Places 0 to 9, the first 5 picked: total 10 against 22.5, variance 5 * 5 / 10 * 9.1667
    near(stats.drawn_z([(list(range(10)), list(range(5)))]), -12.5 / math.sqrt(22.9167))


# Estimates on a table worked by hand: 1000 items, 600 judged yes. Of 60 checked yes 45 are right, of 40 checked no 4 are wrong.

HAND = [("yes", "yes", 45), ("yes", "no", 15), ("no", "yes", 4), ("no", "no", 36), ("yes", None, 540), ("no", None, 360)]


def test_share_by_hand():
    e = estimates(table(HAND), "yes", True)
    near(e["naive"]["value"], 0.6)
    near(e["human_only"]["value"], 0.49)
    near(e["corrected"]["value"], 0.6 * 0.75 + 0.4 * 0.1)
    near(e["ppi"]["value"], 0.6 - 0.11)
    near(e["rogan_gladen"]["value"], (0.6 + 36 / 51 - 1) / (36 / 51 + 45 / 49 - 1))
    # Wilson 45/60: 0.6277 to 0.8422, 4/40: 0.0396 to 0.2305. Spread of the shares: 0.6 * 0.26^2 + 0.4 * 0.39^2 = 0.1014.
    extra = 1.95996**2 * 0.1014 / 1000
    near((e["corrected"]["low"], e["corrected"]["high"]), 0.49 - math.sqrt((0.6 * 0.1223) ** 2 + (0.4 * 0.0604) ** 2 + extra), 0.49 + math.sqrt((0.6 * 0.0922) ** 2 + (0.4 * 0.1305) ** 2 + extra))


def test_quality_by_hand():
    r = analyse(table(HAND), "binary", ["no", "yes"], "yes", RANDOM, anyway=True)
    q = r["systems"][""]["quality"]
    near((q["agreement"]["value"], q["kappa"]), 0.81, (0.81 - (0.6 * 0.49 + 0.4 * 0.51)) / (1 - (0.6 * 0.49 + 0.4 * 0.51)))
    near((q["labels"]["yes"]["sensitivity"]["value"], q["labels"]["yes"]["specificity"]["value"], q["labels"]["yes"]["precision"]["value"]), 45 / 49, 36 / 51, 0.75)
    near(r["systems"][""]["estimates"][0]["bias"]["value"], 0.11)


def test_strata_are_weighted_back():
    # All 50 AI-positives checked (30 true), and 50 of 950 AI-negatives (1 true). The sample alone would say 31%.
    rows = table([("1", "1", 30), ("1", "0", 20), ("0", "1", 1), ("0", "0", 49), ("0", None, 900)])
    for r in rows:
        r.stratum = r.ai
    e = estimates(rows, "1", True)
    near(e["corrected"]["value"], 0.05 * 0.6 + 0.95 * 0.02)
    near(e["human_only"]["value"], 0.049)
    assert e["ppi"] is None and e["rogan_gladen"] is None
    q = analyse(rows, "binary", ["0", "1"], "1", {"how": "strata", "strata": ["the AI label"]}, anyway=True)["systems"][""]["quality"]["labels"]["1"]
    near((q["sensitivity"]["value"], q["specificity"]["value"]), 30 / (30 + 19), 931 / (931 + 20))


def test_perfect_small_sample_still_has_an_interval():
    e = estimates(table([("1", "1", 10), ("0", "0", 10), ("1", None, 90), ("0", None, 90)]), "1", True)
    near(e["corrected"]["value"], 0.5)
    assert e["corrected"]["high"] - e["corrected"]["low"] > 0.2
    assert bias(table([("1", "1", 10), ("0", "0", 10)]), "1")["high"] > 0.05


def test_an_unchecked_ai_label_counts_as_unknown():
    r = analyse(table([("yes", "yes", 20), ("yes", "no", 20), ("yes", None, 50), ("no", None, 10)]), "binary", ["no", "yes"], "yes", RANDOM, anyway=True)
    e = r["systems"][""]["estimates"][0]["corrected"]
    assert e["value"] == 0.5 and e["high"] - e["low"] > 0.25
    assert any("nobody has checked any of the 10 items the AI labelled 'no'" in w for w in r["warnings"])


def test_categories_add_up():
    rows = table([("a", "a", 20), ("a", "b", 5), ("b", "b", 20), ("c", "c", 15), ("c", "a", 5), ("a", None, 100), ("b", None, 50), ("c", None, 35)])
    r = analyse(rows, "categories", ["a", "b", "c"], None, RANDOM, anyway=True)
    got = {e["label"]: e["corrected"]["value"] for e in r["systems"][""]["estimates"]}
    near(got["a"], 125 / 250 * 0.8 + 55 / 250 * 0.25)
    near(sum(got.values()), 1.0)


def test_scores():
    rng = random.Random(3)
    rows = []
    for i in range(400):
        y = rng.gauss(3, 1)
        rows.append(Row(i, str(i), "", "", repr(y + 0.5), repr(y) if i in set(rng.sample(range(400), 40)) else None))
    r = analyse(rows, "numeric", [], None, RANDOM, anyway=True)
    e = r["systems"][""]["estimates"][0]
    near(e["naive"]["value"] - e["corrected"]["value"], 0.5, by=1e-9)
    near(e["bias"]["value"], 0.5, by=1e-9)
    assert "higher than people by 0.500" in text(r)


# Comparing systems


def test_paired_comparison_by_hand():
    a = table([("1", "1", 40), ("1", "0", 20), ("0", "0", 40), ("1", None, 60), ("0", None, 40)], "A")
    b = table([("1", "1", 40), ("0", "0", 60), ("1", None, 40), ("0", None, 60)], "B")
    c = compare(a, b, "1", *(estimates(x, "1", True) for x in (a, b)))
    assert c["how"] == "paired"
    near(c["naive"]["value"], 0.2)
    near(c["favour"]["value"], 0.2)  # all of it is the judge's kindness
    near(c["corrected"]["value"], 0.0)
    assert c["verdict"] == "lost" and c["favour"]["low"] > 0


def test_shares_and_differences_stay_in_range():
    e = estimates(table([("0", "1", 9), ("1", "1", 1), ("1", None, 8), ("0", None, 2)]), "1", True)
    assert e["ppi"]["value"] == 1.0 and e["ppi"]["high"] == 1.0  # 0.8 + 0.9 before
    a, b = table([("1", "1", 4), ("1", None, 1)], "A"), table([("0", "0", 4), ("0", None, 1)], "B")
    c = compare(a, b, "1", estimates(a, "1", True), estimates(b, "1", True))
    assert c["corrected"]["high"] == 1.0 and c["naive"]["high"] == 1.0


def test_separate_samples():
    a = table([("1", "1", 50), ("0", "0", 50), ("1", None, 450), ("0", None, 450)], "A")
    b = table([("1", "1", 20), ("0", "0", 90), ("1", None, 200), ("0", None, 690)], "B")
    c = compare(a, b, "1", *(estimates(x, "1", True) for x in (a, b)))
    assert c["how"] == "separate" and c["verdict"] == "holds"
    near(c["corrected"]["value"], 0.5 - 0.22)


@pytest.mark.parametrize("naive, fixed, word", [((1, 2), (1, 2), "holds"), ((1, 2), (-2, -1), "reversed"), ((1, 2), (-1, 1), "lost"), ((-1, 1), (1, 2), "gained"), ((-1, 1), (-1, 2), "undecided")])
def test_verdicts(naive, fixed, word):
    from jeoul.analyse import verdict

    assert verdict(*({"low": x[0], "high": x[1]} for x in (naive, fixed))) == word


# How many more


def test_more_labels_is_right_when_tried():
    # 4 times the labels, same mix: the prediction for its width has to come out near that number.
    small = estimates(table(HAND + [("yes", None, 5400), ("no", None, 3600)]), "yes", True)
    big = estimates(table([(a, h, c * 4) for a, h, c in HAND[:4]] + [("yes", None, 5760), ("no", None, 3840)]), "yes", True)
    width = (big["corrected"]["high"] - big["corrected"]["low"]) / 2
    got = more_labels(small, 100, 10000, "yes", width)
    assert 370 <= got["labels_needed"] <= 430
    assert got["human_only_would_need"] == math.ceil(0.49 * 0.51 * 1.95996**2 / width**2)
    assert more_labels(small, 100, 10000, "yes", 0.001)["labels_needed"] is None


def test_more_labels_for_scores_counts_down_to_the_items_that_are_left():
    # 10 items, 5 labelled. The judge is a constant, so the corrected mean is the human one and the arithmetic is short.
    human = ["1", "2", "3", "4", "5"]
    e = estimates([Row(i, str(i), "", "", "3", human[i] if i < 5 else None) for i in range(10)], None, False)
    # variance 2.5, t(4) = 2.7764: labels bring 2.5 * (1/5 - 1/10), the items 2.5 / 10
    near(more_labels(e, 5, 10, None, None)["best_possible"], 2.7764 * math.sqrt(2.5 / 10))
    # 2.5 * (1/m - 1/10) + 2.5/10 = 2.5/m, so 8 labels give 2.7764 * sqrt(2.5/8)
    assert more_labels(e, 5, 10, None, 2.7764 * math.sqrt(2.5 / 8) + 1e-4)["labels_needed"] == 8
    done = estimates([Row(i, str(i), "", "", "3", str(i)) for i in range(10)], None, False)
    got = more_labels(done, 10, 10, None, None)
    near(got["best_possible"], got["now"])
    assert got["labels_needed"] is None


# Not a random sample


def test_first_rows_are_refused():
    rows = table([("1", "1", 30), ("0", "0", 30), ("1", None, 150), ("0", None, 150)])
    with pytest.raises(JeoulError, match="differ from the rest by place in the file"):
        analyse(rows, "binary", ["0", "1"], "1", RANDOM)
    r = analyse(rows, "binary", ["0", "1"], "1", RANDOM, anyway=True)
    assert "Do not report these corrected numbers as unbiased" in r["warnings"][0]


def test_oversampled_ai_label_is_refused_unless_named_as_strata():
    rows = table([("1", "1", 40), ("1", "0", 10), ("1", None, 50), ("0", "0", 45), ("0", "1", 5), ("0", None, 850)])
    random.Random(1).shuffle(rows)
    for n, r in enumerate(rows):
        r.n = n
    with pytest.raises(JeoulError, match="AI label"):
        analyse(rows, "binary", ["0", "1"], "1", RANDOM)
    for r in rows:
        r.stratum = r.ai
    r = analyse(rows, "binary", ["0", "1"], "1", {"how": "strata", "strata": ["the AI label"]})
    near(r["systems"][""]["estimates"][0]["corrected"]["value"], 0.1 * 0.8 + 0.9 * 0.1)


def test_a_random_sample_passes():
    rng = random.Random(5)
    alarms = 0
    for _ in range(100):
        rows = [Row(i, str(i), "", "", rng.choice("01"), None) for i in range(300)]
        for r in rng.sample(rows, 60):
            r.human = r.ai
        alarms += drawn_at_random({"": rows}, "binary", ["1"])["worst"]["p_adjusted"] < 0.01
    assert alarms <= 5


# Reading


@pytest.mark.parametrize("raw, wanted", [("1,000", 1000), ("-2.5", -2.5), (" 7 ", 7), ("1e3", 1000), ("12%", None), ("$5", None), ("-$1,200", None), ("3\ub9cc", None), ("1,00", None), ("nan", None), ("1_000", None), ("", None)])
def test_number(raw, wanted):
    assert number(raw) == wanted


def test_labels_in_other_spellings_are_the_same():
    assert clean(" Yes ") == clean("yes") and clean("1.0") == clean("1") and clean("nan") == ""


@pytest.mark.parametrize("labels, message", [(["1", "2", "12%"], "without units"), (["$1", "$2", "$3"], "without units"), (["good", "bad", "3"], "Some labels are numbers"), (["cat", "dog"], "--positive")])
def test_unclear_labels_are_refused(labels, message):
    with pytest.raises(JeoulError, match=message):
        kind_of([Row(i, str(i), "", "", x, None) for i, x in enumerate(labels)], None, None)


def test_kinds():
    def kind(*labels, **k):
        return kind_of([Row(i, str(i), "", "", x, None) for i, x in enumerate(labels)], k.get("asked"), k.get("positive"))

    assert kind("1", "0") == ("binary", ["0", "1"], "1")
    assert kind("1", "2", "3")[0] == "numeric"
    assert kind("1", "2", "3", asked="categories")[0] == "categories"
    assert kind("cat", "dog", positive="Dog")[2] == "dog"


# The command line


def make_random(tmp_path, seed=2, size=400, n=80):
    rng = random.Random(seed)
    picks = set(rng.sample(range(size), n))
    rows = []
    for i in range(size):
        good = rng.random() < 0.5
        ai = good if rng.random() < 0.85 else not good
        rows.append([f"i{i}", "pass" if ai else "fail", ("pass" if good else "fail") if i in picks else ""])
    return save(tmp_path / "all.csv", rows)


def test_the_way_of_choosing_has_to_be_said(tmp_path, capsys):
    f = make_random(tmp_path)
    code, out, err = run(capsys, "report", f)
    assert code == 1 and not out and "Say how the human-labelled items were chosen" in err
    code, out, _ = run(capsys, "report", f, "--chosen", "random")
    assert code == 0 and "Counted: 'pass'" in out and "corrected by AI label" in out and "which is not proof" in out


def test_numbers_shown_anyway_are_not_called_the_ones_to_report(tmp_path, capsys):
    f = save(tmp_path / "top.csv", [[f"x{i}", 300 - i, 299 - i if i < 60 else ""] for i in range(300)])
    code, _, err = run(capsys, "report", f, "--chosen", "random")
    assert code == 1 and "none is given" in err
    out = run(capsys, "report", f, "--chosen", "random", "--anyway")[1]
    assert "not to be reported, see the warning" in out and "the one to report" not in out


def test_other_ways_get_no_correction(tmp_path, capsys):
    f = make_random(tmp_path)
    code, out, _ = run(capsys, "report", f, "--chosen", "other")
    assert code == 0 and "The judge on the labelled items only" in out and "corrected by" not in out and "no corrected estimate" in out
    assert "No methods paragraph" in run(capsys, "report", f, "--chosen", "other", "--methods")[1]


def test_text_json_and_methods_agree(tmp_path, capsys):
    f = make_random(tmp_path)
    data = json.loads(run(capsys, "report", f, "--chosen", "random", "--json")[1])
    e = data["systems"][""]["estimates"][0]["corrected"]
    shown = f"{100 * e['value']:.1f}% ({100 * e['low']:.1f} to {100 * e['high']:.1f})"
    assert f"corrected by AI label  {shown}  the one to report" in run(capsys, "report", f, "--chosen", "random")[1]
    assert f"corrected {shown}" in run(capsys, "report", f, "--chosen", "random", "--methods")[1]


def answers(tmp_path, size=200):
    rng = random.Random(4)
    truth, rows = {}, []
    for i in range(size):
        for s in "AB":
            truth[f"q{i}", s] = "pass" if rng.random() < 0.6 else "fail"
            rows.append([f"q{i}", s, f"text {i}", truth[f"q{i}", s] if rng.random() < 0.9 else "pass", "because it is fine"])
    return save(tmp_path / "answers.csv", rows, ("item", "system", "answer", "ai", "ai_reason")), truth


def fill(sheet, plan, truth, skip=()):
    keys = json.loads(Path(plan).read_text(encoding="utf-8"))["keys"]
    with open(sheet, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    done = [r[:-1] + ["" if i in skip else truth[tuple(keys[r[0]])]] for i, r in enumerate(rows[1:])]
    return save(Path(sheet).with_name(Path(sheet).stem + "-done.csv"), done, rows[0])


@pytest.mark.parametrize("how", [["--pairs"], ["--strata-ai"], []])
def test_sample_label_report_and_again(tmp_path, capsys, how):
    f, truth = answers(tmp_path)
    code, out, _ = run(capsys, "sample", f, "--n", 40, "--out", tmp_path / "one.csv", "--hide", "ai_reason", *how)
    assert code == 0 and "Left out of the sheet, so that nobody is led by it: system, ai, ai_reason." in out
    head = (tmp_path / "one.csv").read_text(encoding="utf-8-sig").splitlines()[0]
    assert head == "jeoul_key,item,answer,human"
    one = fill(tmp_path / "one.csv", tmp_path / "one.plan.json", truth)
    code, out, err = run(capsys, "report", f, "--labels", one, "--plan", tmp_path / "one.plan.json")
    assert code == 0, err
    assert "plan checked" in out and "A minus B, share of 'pass'" in out
    assert f"{80 if '--pairs' in how else 40} of them also labelled by people" in out
    code, _, err = run(capsys, "sample", f, "--n", 30, "--out", tmp_path / "two.csv", "--after", tmp_path / "one.plan.json")
    assert code == 0, err
    two = fill(tmp_path / "two.csv", tmp_path / "two.plan.json", truth)
    code, out, err = run(capsys, "report", f, "--labels", one, "--labels", two, "--plan", tmp_path / "two.plan.json")
    assert code == 0, err
    assert f"{140 if '--pairs' in how else 70} of them also labelled by people" in out


def test_seeds_and_version_of_the_draws_are_the_ones_used(tmp_path, capsys):
    f, truth = answers(tmp_path)
    one, two = tmp_path / "one.plan.json", tmp_path / "two.plan.json"
    run(capsys, "sample", f, "--n", 40, "--seed", 4, "--out", tmp_path / "one.csv")
    run(capsys, "sample", f, "--n", 40, "--seed", 9, "--out", tmp_path / "two.csv", "--after", one)
    plan = json.loads(two.read_text(encoding="utf-8")) | {"version": "0.0.9"}
    two.write_text(json.dumps(plan), encoding="utf-8")
    args = ["report", f, "--labels", fill(tmp_path / "one.csv", one, truth), "--labels", fill(tmp_path / "two.csv", two, truth), "--plan", two]
    assert "drawn by jeoul (seeds 4 and 9), plan checked" in run(capsys, *args)[1]
    assert "drawn by jeoul 0.0.9 with seeds 4 and 9." in run(capsys, *args, "--methods")[1]


def test_the_sheet_has_one_human_column(tmp_path, capsys):
    f = save(tmp_path / "a.csv", [[f"x{i}", "pass", "", ""] for i in range(6)], ("item", "ai", "gold", "human"))
    code, _, err = run(capsys, "sample", f, "--human", "gold", "--n", 3, "--out", tmp_path / "s.csv")
    assert code == 0, err
    assert (tmp_path / "s.csv").read_text(encoding="utf-8-sig").splitlines()[0] == "jeoul_key,item,human"


def test_one_is_not_taken_for_yes_next_to_two():
    with pytest.raises(JeoulError, match="Say which label is counted"):
        kind_of(table([("1", "2", 3), ("2", "1", 3)]), None, None)
    assert kind_of(table([("1", "0", 3)]), None, None)[2] == "1"


def test_skipped_items_are_noticed(tmp_path, capsys):
    f, truth = answers(tmp_path)
    run(capsys, "sample", f, "--n", 100, "--out", tmp_path / "s.csv")
    done = fill(tmp_path / "s.csv", tmp_path / "s.plan.json", truth, skip=range(80, 100))
    assert "in the order of the sheet, so they are still a random sample" in run(capsys, "report", f, "--labels", done, "--plan", tmp_path / "s.plan.json")[1]
    done = fill(tmp_path / "s.csv", tmp_path / "s.plan.json", truth, skip=(3, 9))
    assert "2 of the 100 drawn items have no human label" in run(capsys, "report", f, "--labels", done, "--plan", tmp_path / "s.plan.json")[1]


def test_changed_items_and_extra_labels_are_refused(tmp_path, capsys):
    f, truth = answers(tmp_path)
    run(capsys, "sample", f, "--n", 40, "--strata-ai", "--out", tmp_path / "s.csv")
    done = fill(tmp_path / "s.csv", tmp_path / "s.plan.json", truth)
    lines = Path(f).read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1].replace(",pass,", ",fail,") if ",pass," in lines[1] else lines[1].replace(",fail,", ",pass,")
    (tmp_path / "changed.csv").write_text("\n".join(lines), encoding="utf-8")
    assert "have changed since the sample was drawn" in run(capsys, "report", tmp_path / "changed.csv", "--labels", done, "--plan", tmp_path / "s.plan.json")[2]
    drawn = {tuple(v) for v in json.loads((tmp_path / "s.plan.json").read_text(encoding="utf-8"))["keys"].values()}
    item, system = next(k for k in truth if k not in drawn)
    extra = save(tmp_path / "extra.csv", [[item, system, "pass"]], ("item", "system", "human"))
    assert "were not drawn" in run(capsys, "report", f, "--labels", done, "--labels", extra, "--plan", tmp_path / "s.plan.json")[2]


def test_nothing_is_overwritten(tmp_path, capsys):
    f, _ = answers(tmp_path)
    (tmp_path / "s.plan.json").write_text("mine", encoding="utf-8")
    code, _, err = run(capsys, "sample", f, "--n", 10, "--out", tmp_path / "s.csv")
    assert code == 1 and "already exists" in err and not (tmp_path / "s.csv").exists()
    assert (tmp_path / "s.plan.json").read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize("kind", ["csv", "jsonl"])
def test_ttaro_export(tmp_path, capsys, kind):
    """The two layouts ttaro 0.1.0 writes, here with a judge called scout and a person called kim."""
    rng = random.Random(6)
    f = tmp_path / f"final.{kind}"
    lines = []
    for i in range(120):
        kim, scout = rng.choice(["include", "exclude"]), rng.choice(["include", "exclude"])
        lines.append({"item": str(i), "final": kim, "decided_by": "agreement" if kim == scout else "lee", "reason": "", "ratings": {"kim": kim, "scout": scout}, "notes": {}, "content": {"id": f"p{i}"}})
    if kind == "jsonl":
        f.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    else:
        save(f, [[x["item"], x["final"], x["decided_by"], "", x["ratings"]["kim"], x["ratings"]["scout"], x["content"]["id"]] for x in lines], ("item", "final", "decided_by", "reason", "rating: kim", "rating: scout", "content: id"))
    code, out, err = run(capsys, "report", f, "--ai", "rating: scout", "--human", "rating: kim", "--chosen", "random")
    assert code == 0, err
    same = sum(x["ratings"]["kim"] == x["ratings"]["scout"] for x in lines)
    assert f"agreement           {100 * same / 120:.1f}%" in out and "Counted: 'include'" in out and "not independent" not in out
    assert "not independent of the judge" in run(capsys, "report", f, "--ai", "rating: scout", "--chosen", "random")[1]
    # The same export as the human side of a larger file.
    items = save(tmp_path / "items.csv", [[f"p{i}", rng.choice(["include", "exclude"])] for i in rng.sample(range(500), 500)], ("id", "ai"))
    code, out, err = run(capsys, "report", items, "--labels", f, "--chosen", "random", "--anyway")
    assert code == 0, err
    assert "500 items with an AI label, 120 of them" in out and "does not say which raters were people" in out


def test_a_desk_that_numbered_its_items_is_not_matched_by_number(tmp_path, capsys):
    """ttaro calls the first item 1, whatever its id was. Matching that to an item called 1 would put labels on the wrong items."""
    items = save(tmp_path / "items.csv", [[str(100 - i), f"text {i}", "yes" if i % 2 else "no"] for i in range(100)], ("id", "text", "ai"))
    head = ("item", "final", "decided_by", "reason", "content: text")
    wrong = save(tmp_path / "wrong.csv", [[str(i + 1), "yes", "kim", "", f"text {i}"] for i in range(50)], head)
    code, _, err = run(capsys, "report", items, "--labels", wrong, "--chosen", "random", "--anyway", "--positive", "yes")
    assert code == 1 and "wrong items" in err
    right = save(tmp_path / "right.csv", [[str(100 - i), "yes", "kim", "", f"text {i}"] for i in range(0, 100, 2)], head)
    code, out, err = run(capsys, "report", items, "--labels", right, "--chosen", "random", "--anyway")
    assert code == 0, err
    assert "50 of them also labelled by people" in out


@pytest.mark.parametrize("rows, head, message", [
    ([["1", "yes", "yes"], ["1", "no", ""]], ("item", "ai", "human"), "appears twice"),
    ([["1", "", "yes"], ["2", "no", ""]], ("item", "ai", "human"), "1 of 2 items have no AI label"),
    ([["1", "yes", ""], ["2", "no", ""]], ("item", "ai", "human"), "No item has a human label"),
    ([["1", "yes", "yes"], ["2", "no"]], ("item", "ai", "human"), "2 cells"),
    ([["1", "yes", "yes", "no"]], ("item", "ai", "llm", "human"), "Choose one with --ai"),
    ([["1", "yes", "yes"]], ("item", "guess", "human"), "--ai"),
])
def test_bad_files_get_a_plain_answer(tmp_path, capsys, rows, head, message):
    code, out, err = run(capsys, "report", save(tmp_path / "x.csv", rows, head), "--chosen", "random")
    assert code == 1 and not out and message in err


def test_methods_say_when_only_part_of_the_drawn_pairs_was_labelled(tmp_path, capsys):
    f, truth = answers(tmp_path)
    run(capsys, "sample", f, "--n", 40, "--pairs", "--out", tmp_path / "s.csv")
    plan = tmp_path / "s.plan.json"
    done = fill(tmp_path / "s.csv", plan, truth, skip=range(51, 80))
    out = run(capsys, "report", f, "--labels", done, "--plan", plan, "--methods")[1]
    assert "People labelled 51 of the 80 answers in a simple random sample of items, with every system's answer to each, in random order until they stopped, drawn by jeoul" in out
    done = fill(tmp_path / "s.csv", plan, truth, skip=(3, 9))
    out = run(capsys, "report", f, "--labels", done, "--plan", plan, "--methods")[1]
    assert "People labelled 78 of the 80 answers in a simple random sample of items, with every system's answer to each, passing over some, drawn by jeoul" in out
    assert "but some drawn items were passed over" in run(capsys, "report", f, "--labels", done, "--plan", plan)[1]


def test_methods_do_not_call_a_refused_sample_random(tmp_path, capsys):
    rows = [[str(i), "yes" if i % 3 else "no", ("yes" if i % 2 else "no") if i < 40 else ""] for i in range(400)]
    out = run(capsys, "report", save(tmp_path / "x.csv", rows), "--chosen", "random", "--anyway", "--methods")[1]
    assert "People labelled 40 of them, described as a simple random sample although a check speaks against it." in out


def test_methods_keep_the_spelling_of_system_names(tmp_path, capsys):
    rows = [[str(i), s, "yes" if i % 3 else "no", ("yes" if i % 2 else "no") if i % 5 == 0 else ""] for i in range(200) for s in ("gpt-x", "own-y")]
    out = run(capsys, "report", save(tmp_path / "x.csv", rows, ("item", "system", "ai", "human")), "--chosen", "random", "--methods")[1]
    assert " gpt-x, share of 'yes': corrected" in out and "Gpt-x" not in out


def test_korean_file_from_excel_and_from_a_mac(tmp_path, capsys):
    yes, no = "\ud569\uaca9", "\ubd88\ud569\uaca9"
    names = ("\ubb38\ud56d", "\ud310\uc815", "\uc0ac\ub78c")
    rows = [[f"q{i}", yes if i % 3 else no, (yes if i % 4 else no) if i % 5 == 0 else ""] for i in range(200)]
    text_ = "\r\n".join(",".join(r) for r in [names, *rows]) + "\r\n"
    shown = []
    for k, body in enumerate((text_, "\r\n".join(",".join([*r[:2], unicodedata.normalize("NFD", r[2])]) for r in [names, *rows]).replace(unicodedata.normalize("NFD", names[2]), names[2]))):
        f = tmp_path / f"{k}.csv"
        f.write_bytes(body.encode("utf-8-sig"))
        code, out, err = run(capsys, "report", f, "--item", names[0], "--ai", names[1], "--human", names[2], "--chosen", "random", "--positive", yes)
        assert code == 0, err
        shown.append(out)
    assert shown[0] == shown[1] and "200 items with an AI label, 40 of them" in shown[0]
    assert "human labels only      75.0%" in shown[0]


def test_a_very_long_answer_is_read(tmp_path, capsys):
    rows = [[str(i), "yes" if i % 3 else "no", "yes" if i % 5 == 0 else "", "x" * (200_000 if i == 0 else 1)] for i in range(100)]
    code, out, err = run(capsys, "report", save(tmp_path / "x.csv", rows, ("item", "ai", "human", "answer")), "--chosen", "random")
    assert code == 0 and "100 items with an AI label" in out, err


def test_a_damaged_plan_gets_a_plain_answer(tmp_path, capsys):
    f, _ = answers(tmp_path)
    (tmp_path / "bad.plan.json").write_text('{"made_by": "jeoul sample"}', encoding="utf-8")
    code, _, err = run(capsys, "report", f, "--plan", tmp_path / "bad.plan.json")
    assert code == 1 and "is not complete" in err


@pytest.mark.parametrize("given, shown", [("3%", "For 3.0 points"), ("0.03", "For 3.0 points"), ("3", None), ("0", None), ("-1%", None)])
def test_within(tmp_path, capsys, given, shown):
    code, out, err = run(capsys, "report", make_random(tmp_path), "--chosen", "random", f"--within={given}")
    assert (shown in out) if shown else (code == 1 and "not a precision" in err)


def test_groups_with_few_labels_get_no_numbers(tmp_path, capsys):
    rng = random.Random(8)
    picks = set(rng.sample(range(300), 60))
    f = save(tmp_path / "g.csv", [[i, "small" if i % 50 == 0 else "big", rng.choice("01"), rng.choice("01") if i in picks else ""] for i in range(300)], ("item", "topic", "ai", "human"))
    out = run(capsys, "report", f, "--chosen", "random", "--group", "topic")[1]
    assert "too few for numbers" in out and "  big: AI " in out


def test_share_out():
    assert share_out({"a": 900, "b": 100}, {"a": 900, "b": 100}, 100) == {"a": 70, "b": 30}
    assert share_out({"a": 900, "b": 10}, {"a": 900, "b": 10}, 100) == {"a": 90, "b": 10}


def test_coverage_is_near_95_percent():
    sys.path.insert(0, str(ROOT / "docs"))
    try:
        import simulate as sim
    finally:
        sys.path.pop(0)
    got = sim.shares("share", 300, 600, 100, 0.6, 0.9, 0.7)
    assert got["naive"] < 0.2 and 0.91 <= got["corrected"] <= 0.99


def test_runs_as_a_module():
    out = subprocess.run([sys.executable, "-P", "-m", "jeoul", "report", str(ROOT / "examples" / "answers.csv"), "--labels", str(ROOT / "examples" / "truth.csv"), "--chosen", "random"], capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0, out.stderr
    assert "1,200 of them also labelled by people" in out.stdout


def test_a_planted_module_in_the_working_folder_is_not_run(tmp_path):
    (tmp_path / "json.py").write_text("raise SystemExit('planted')", encoding="utf-8")
    out = subprocess.run([sys.executable, "-P", "-m", "jeoul", "--version"], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0 and out.stdout.strip() == "0.1.1"


def test_the_example_in_the_readme(capsys):
    ex = ROOT / "examples"
    _, out, _ = run(capsys, "report", ex / "answers.csv", "--labels", ex / "people.csv", "--plan", ex / "people.plan.json")
    body = out[out.index("# A:"):]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    shown = readme[readme.index("# A: 600"):readme.index("(the same for B)")]
    assert shown.strip() in body
    assert body[body.index("A minus B"):].strip() in readme
    method = run(capsys, "report", ex / "answers.csv", "--labels", ex / "people.csv", "--plan", ex / "people.plan.json", "--methods")[1]
    assert "People labelled a simple random sample of items, with every system's answer to each: 300 answers, drawn by jeoul with seed 1." in method
    # The invented truth is 60% for both systems. The judge calls A better, the corrected interval does not.
    data = json.loads(run(capsys, "report", ex / "answers.csv", "--labels", ex / "people.csv", "--plan", ex / "people.plan.json", "--json")[1])
    a, c = data["systems"]["A"]["estimates"][0], data["comparisons"][0]
    assert a["naive"]["low"] > 0.6 and a["corrected"]["low"] < 0.6 < a["corrected"]["high"]
    assert c["how"] == "paired" and c["verdict"] == "lost"
