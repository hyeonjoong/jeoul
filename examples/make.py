"""Makes the example: 2 invented systems answer the same 600 questions, and an invented judge is kinder to system A.

True shares of good answers: 60% for both. The judge passes a bad answer of A 35% of the time and one of B 10%.
answers.csv has the judge's labels, truth.csv the labels a careful person would give.
"""

import csv
import random
from pathlib import Path

here = Path(__file__).parent
rng = random.Random(7)
answers, truth = [], []
for i in range(1, 601):
    topic = rng.choice(["billing", "shipping", "returns"])
    for system, passes_bad in (("A", 0.35), ("B", 0.10)):
        good = rng.random() < 0.6
        judged = rng.random() < (0.93 if good else passes_bad)
        answers.append([f"q{i:03d}", system, topic, f"invented answer {2 * i - (system == 'A')}", "pass" if judged else "fail"])
        truth.append([f"q{i:03d}", system, "pass" if good else "fail"])
for name, head, rows in (("answers.csv", ["item", "system", "topic", "answer", "ai"], answers), ("truth.csv", ["item", "system", "human"], truth)):
    with (here / name).open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([head, *rows])
