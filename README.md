# jeoul

Corrects the scores of an AI judge with a small random sample of human labels, and says how good the judge is.

People let an AI judge label thousands of items and report its average as if it were the truth. The judge makes mistakes, and they do not cancel out: a judge that passes some bad answers inflates the pass rate, and one that is kinder to one system invents a winner. Correcting this needs human labels for some items, and an interval that includes the uncertainty of both the AI-scored items and the human-labelled ones ([Lee et al. 2025](https://arxiv.org/abs/2511.21140)). jeoul asks for items picked at random.

jeoul (저울) is Korean for a weighing scale. A scale has to be calibrated before its readings mean anything.

[한국어 안내](https://github.com/hyeonjoong/jeoul/blob/main/README.ko.md) | [Design notes (Korean)](https://github.com/hyeonjoong/jeoul/blob/main/docs/planning.ko.md)

## What it shows

From the invented data in [examples](https://github.com/hyeonjoong/jeoul/tree/main/examples). Both systems are right 60% of the time, but the judge passes more of A's bad answers. People labelled 150 of 600 questions.

```text
# A: 600 items, 150 labelled by people
Share of 'pass', 95% intervals
  AI labels as they are  74.3% (70.7 to 77.7)  leaves out the judge's errors
  human labels only      58.0% (50.0 to 65.6)
  corrected by AI label  61.9% (54.8 to 68.2)  the one to report
  PPI, plain             65.6% (58.0 to 73.1)
  Rogan-Gladen           70.4% (59.9 to 81.2)

The judge against people
  agreement           82.7% (75.8 to 87.9)
  Cohen's kappa       0.63
  sensitivity         94.3% (87.2 to 97.5)  people said 'pass', the judge agreed, 87 items
  specificity         66.7% (54.4 to 77.1)  people said something else than 'pass', the judge did too, 63 items
  lean                higher than people by 10.7 points (+4.0 to +17.3)

With 150 human labels the corrected interval is about plus or minus 6.7 points. For 3.4 points, labelling every item would not be enough: that gives about 4.0 points. More AI-scored items are needed.

(the same for B)

A minus B, share of 'pass'
  AI labels as they are  +13.8 points (+8.5 to +19.2)
  corrected              +5.8 points (-3.3 to +14.8)
  judge's extra credit   +6.7 points (-1.7 to +15.1)  no clear favourite
  The difference in the AI scores does not hold after correction: the corrected interval includes zero.
```

Reported from the AI labels alone, A wins by 14 points. That difference is the judge's.

## Start

```bash
pip install git+https://github.com/hyeonjoong/jeoul
```

You need a CSV, TSV or JSONL file with one row per item and the AI's label in it. Columns called `item`, `ai`, `human` and `system` are found by themselves, others are named with options such as `--ai verdict`.

1. Draw the items people should label. The sheet leaves out the AI's label and the system's name, so that nobody is led by them.

```bash
jeoul sample answers.csv --n 150 --pairs --out people.csv
```

`--pairs` takes every system's answer to the drawn questions. Leave it out if there is one system.

2. Have people fill in the `human` column, from the top.

3. Read the result.

```bash
jeoul report answers.csv --labels people.csv --plan people.plan.json
```

Add `--group topic` for a table by group, `--within 3%` for the number of labels a precision needs, `--methods` for a methods paragraph in Markdown, and `--json` for everything.

If you already have a file with human labels, there is no plan, and you have to say how the items were chosen: `--chosen random`, `--strata COLUMN` (at random within each value) or `--chosen other`.

## How it works

- Shares of yes-or-no labels and categories: the human labels within each AI label are weighted by how common that AI label is among all items. The interval joins the Wilson intervals of these cells and stays honest when a small sample happens to contain no error.
- Scores: [prediction-powered inference](https://arxiv.org/abs/2301.09633) with a [tuned weight](https://arxiv.org/abs/2311.01453). A useless judge gets weight 0, and the result is the human sample alone.
- The method marked as the one to report is fixed by the kind of labels, not picked by its result. The uncorrected labels, the human labels alone, plain prediction-powered inference and, for yes-or-no labels, the estimate of [Rogan and Gladen (1978)](https://doi.org/10.1093/oxfordjournals.aje.a112510) with the interval given by Lee et al. stand next to it. The last one is missing when the judge does no better than chance. Under sampling within strata the last two are left out, because they assume a simple random sample.
- Two systems that answered the same items are compared on paired differences if people labelled both answers, and as separate samples otherwise. The paired difference is estimated by tuned prediction-powered inference, so it can differ a little from one corrected share minus the other. "Judge's extra credit" is how much more the judge adds to one system than to the other.
- Which items next: `jeoul sample --after people.plan.json` draws more at random. To look harder at rare labels, use `--strata-ai` or `--strata COLUMN`: the draw is random within each stratum and weighted back. There is no option for "the most doubtful items first", because without such weights that sample is biased however large it gets. To look harder at doubtful items, put a column with a few levels of doubt in the file and use it as strata.

## When it refuses

- With `--chosen other` you get the judge's agreement on the labelled items and no corrected estimate.
- With `--chosen random` it checks whether the labelled items differ from the rest in AI label, group or place in the file. A difference that random picking would produce less than once in 1,000 times stops the report, unless you add `--anyway`. Passing the checks proves nothing: a sample picked by how hard the items looked can pass.
- Lee et al. can also correct from labelled items that have another share of good answers, if the judge errs at the same rates in both sets. jeoul does not, because it cannot check that.
- With a plan, labels for items that were not drawn are refused, and items skipped in the middle of the sheet are pointed out.
- Labels such as `12%` or `$5` are refused instead of guessed.

## With ttaro

[ttaro](https://github.com/hyeonjoong/ttaro) has two people label separately and settles their disagreements. The sheet goes in and the export comes back:

```bash
ttaro init people.csv --labels pass,fail
```

```bash
jeoul report answers.csv --labels final.csv --plan people.plan.json
```

## What was tested

Coverage of the 95% intervals in 3,000 simulated studies per row, from [docs/simulate.py](https://github.com/hyeonjoong/jeoul/blob/main/docs/simulate.py). The simulation error is about 0.4 points either way at 95%.

| Case | AI labels as they are | Human labels only | Corrected | Plain PPI | Rogan-Gladen |
|---|---|---|---|---|---|
| Share 60%, judge right on 90% of good and 70% of bad, 200 of 2,000 labelled | 0.0% | 94.9% | 94.8% | 95.0% | 95.4% |
| The same with 40 labelled | 0.1% | 97.2% | 95.7% | 94.3% | 97.3% |
| Share 5%, judge 80% and 95%, 200 labelled | 0.0% | 96.1% | 95.3% | 94.3% | 95.0% |
| The same, drawn within each AI label | 0.0% | 95.0% | 95.0% | | |
| Share 90%, judge 99% and 97%, 100 labelled | 85.1% | 93.8% | 99.7% | 94.7% | 99.3% |
| Share 95%, judge right on 50% of each, 30 of 600 labelled | 0.0% | 93.4% | 93.9% | 94.1% | mostly none |
| Share 5%, judge 30% and 40%, worse than chance, 60 of 600 labelled | 0.0% | 97.2% | 94.3% | 95.2% | mostly none |
| Scores, bell-shaped, 50 of 1,000 labelled | 0.0% | 95.2% | 95.2% | 94.6% | |
| Scores, skewed, 50 of 1,000 labelled | 0.0% | 92.8% | 93.9% | 94.3% | |

In the first row the corrected interval was 11.0 points wide on average, against 13.4 for the human labels alone and 19.6 for Rogan-Gladen.

For two equally good systems and a judge kinder to one of them, the uncorrected comparison declared that one better in 99.6% of studies with the same items and 94.8% with separate samples. The corrected interval contained the true difference in 95.0% and 95.4%.

The random check gave a warning on 1.4% of truly random samples. It stopped all samples taken from the top of the file and 84.5% of those in which items the AI called positive were 2.5 times as likely to be picked.

The Rogan-Gladen estimate is also checked against the examples in the [epiR manual](https://rdrr.io/cran/epiR/man/epi.prev.html), the other formulas against tables worked by hand.

One trial used a real judge. Claude Haiku was asked to say by first impression, without calculating, whether 240 five-digit numbers were prime. Program A gave each number with a sentence claiming it had been checked, program B gave the bare number. The true shares of primes were 63.3% and 64.2%. The judge passed 80.8% of A's and 20.8% of B's, a lead of 60 points for A. With the truth given for 50 numbers of each, jeoul reported 61.9% (48.2 to 73.6) and 74.1% (60.3 to 83.4), a difference of -12.2 points (-30.3 to +5.9), and that the judge favours A. It also said that the judge did no better than chance on A. The setup was made to be hard. One batch of 40 came back as a refusal and was asked again, because jeoul does not accept items without an AI label. An earlier attempt that let Haiku think ran out of time. In three earlier rounds with arithmetic that Haiku was allowed to work out, it made no mistake in 320 answers each time, and there was nothing to correct.

## Limits

- Human labels are taken as the truth. If two people disagree often, measure that first.
- The estimate is for items like these, of which yours are a sample. That is why labelling every item still leaves an interval. If you only care about this fixed set, the interval is wider than it has to be.
- With a nearly perfect judge and few labels, the interval for shares is wider than needed (99.7% above).
- With a judge no better than chance, the corrected interval for shares can be wider than the one from the human labels alone (19.3 against 17.3 points on average in the 30-label row above).
- With skewed scores and few labels it covers a little less than 95%.
- Fewer than 30 labels per system give a warning. Groups need 10 to get numbers.
- Intervals are not adjusted for many comparisons or categories. The report says so when there are several comparisons.
- Items are assumed to be separate. Many turns of one conversation, or repeated runs on one question, are not.
- The sheet shows text from your file as it is. In a spreadsheet program, a cell that starts with `=` can act as a formula.

## Other tools

[evalstats](https://github.com/ianarawjo/evalstats) covers more: significance tests, many models and prompts, a command that draws random items for labelling, and corrections by prediction-powered inference in Python and on the command line. [ppi_py](https://github.com/aangelopoulos/ppi_py) is the reference library for prediction-powered inference, and [LLM-judge-reporting](https://github.com/UW-Madison-Lee-Lab/LLM-judge-reporting) is the code of Lee et al. jeoul is smaller. It has no dependencies, puts the estimates side by side, keeps a record of the draw and refuses to correct a sample that was not random.

## Development

```bash
pip install -e ".[test]"
```

```bash
pytest -n auto
```

MIT license.
