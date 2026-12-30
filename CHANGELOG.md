# Changelog

## 0.1.1 (2026-12-30)

- For scores, `report` asked for too many more human labels, and could say that labelling every item would not be enough when it would. It left out that the uncertainty from labelling shrinks to nothing as the labelled items approach all items. The estimates and intervals were right, and shares were not affected.
- After a second draw with another seed, the report and the methods paragraph named only the last seed. They name all of them now, and the version that made the draw instead of the version that wrote the report.
- Labels 1 and 2 were read as yes or no with 1 as yes. jeoul asks now.
- `sample` wrote two `human` columns if the file had a `human` column and another one was named with `--human`, and the filled-in sheet could not be read.
- With `--anyway`, the corrected value of a sample that failed the random check was still marked as the one to report, next to a warning not to report it.
- Files with tens of thousands of different scores or many human labels are read faster.

## 0.1.0 (2026-12-30)

- `jeoul sample` draws items at random, or at random within strata, and writes a sheet without the AI's answer and a plan of the draw.
- `jeoul report` shows how good an AI judge is and the uncorrected, human-only and corrected results side by side, for yes-or-no labels, categories and scores.
- Comparison of systems before and after correction, and whether the judge is kinder to one of them.
- Checks for human labels that were not picked at random.
- Human labels from ttaro exports.
